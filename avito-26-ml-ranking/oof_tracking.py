"""Experiment tracking for OOF training (torch-free except the optional TensorBoard writer).

* tee_stdout(path)        : everything printed is also appended to a log file, every line time-stamped
* Tracker                 : TensorBoard scalars + metrics.jsonl (steps and epochs) + epoch_metrics.csv for one fold
* Best                    : best value / epoch of several metrics, persisted in best.json
* prune_epoch_files       : keep only the newest N per-epoch checkpoints
"""
from __future__ import annotations

import csv
import json
import math
import re
import shutil
import sys
import time
from contextlib import contextmanager
from datetime import datetime
from pathlib import Path
from typing import Any


# ------------------------------------------------------------------------------------------------------------------
class _Tee:
    def __init__(self, stream, path: Path):
        self.stream = stream
        self.fh = open(path, "a", encoding="utf-8", buffering=1)
        self.buf = ""

    def write(self, s: str) -> int:
        self.stream.write(s)
        self.buf += s
        while "\n" in self.buf:
            line, self.buf = self.buf.split("\n", 1)
            self.fh.write(f"{datetime.now():%Y-%m-%d %H:%M:%S} {line}\n")
        return len(s)

    def flush(self) -> None:
        self.stream.flush()
        self.fh.flush()

    def close(self) -> None:
        if self.buf:
            self.fh.write(f"{datetime.now():%Y-%m-%d %H:%M:%S} {self.buf}\n")
            self.buf = ""
        self.fh.close()

    def __getattr__(self, name: str):          # isatty(), encoding, ... come from the real stream
        return getattr(self.stream, name)


@contextmanager
def tee_stdout(path: Path):
    """Duplicate stdout into `path` (append mode, time-stamped lines). Nestable. tqdm writes to stderr and is NOT logged."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tee = _Tee(sys.stdout, path)
    old = sys.stdout
    sys.stdout = tee
    try:
        yield tee
    finally:
        sys.stdout = old
        tee.close()


# ------------------------------------------------------------------------------------------------------------------
def make_summary_writer(log_dir: Path, purge_step: int | None = None):
    """TensorBoard SummaryWriter from torch.utils.tensorboard, else tensorboardX; None (with a warning) if neither exists."""
    log_dir = Path(log_dir)
    log_dir.mkdir(parents=True, exist_ok=True)
    kw = {} if purge_step is None else {"purge_step": int(purge_step)}
    try:
        from torch.utils.tensorboard import SummaryWriter
        return SummaryWriter(str(log_dir), **kw)
    except Exception as exc_torch:       # ImportError (no tensorboard) or torch missing
        try:
            from tensorboardX import SummaryWriter
            return SummaryWriter(str(log_dir), **kw)
        except Exception:
            print(f"WARNING: TensorBoard is unavailable ({type(exc_torch).__name__}: {exc_torch}); "
                  f"`pip install tensorboard`. Metrics are still written to metrics.jsonl / epoch_metrics.csv", flush=True)
            return None


def _finite(v: Any) -> bool:
    try:
        return math.isfinite(float(v))
    except (TypeError, ValueError):
        return False


def _tb_tag(key: str) -> str:
    for prefix, group in (("val_", "val_holdout"), ("oof_", "oof_train_sample")):
        if key.startswith(prefix):
            return f"{group}/{key[len(prefix):]}"
    return f"epoch/{key}"


BASE_COLUMNS = ["fold", "epoch", "global_step", "train_loss", "lr", "feeds_per_s", "elapsed_s",
                "val_last_ndcg", "val_last_feeds", "val_all_ndcg", "val_all_feeds", "val_random",
                "oof_ndcg", "oof_feeds", "oof_random", "oof_gain"]


class Tracker:
    """Per-fold tracking: TensorBoard + metrics.jsonl + epoch_metrics.csv. `rows` = already finished epochs (resume)."""
    def __init__(self, fold_dir: Path, tb_root: Path | None, fold: int, rows: list[dict] | None = None,
                 resume_step: int | None = None):
        self.fold_dir, self.fold = Path(fold_dir), fold
        self.fold_dir.mkdir(parents=True, exist_ok=True)
        self.jsonl_path = self.fold_dir / "metrics.jsonl"
        if resume_step is not None:
            self._truncate(resume_step)
        self.jsonl = open(self.jsonl_path, "a", encoding="utf-8", buffering=1)
        self.rows = list(rows or [])
        self.tb = make_summary_writer(Path(tb_root) / f"fold{fold}", purge_step=None if resume_step is None else resume_step + 1) if tb_root else None

    def _truncate(self, step: int) -> None:
        """Resume: drop jsonl records written after the checkpoint we continue from (the crashed part of an epoch)."""
        if not self.jsonl_path.is_file():
            return
        keep = []
        for line in self.jsonl_path.read_text(encoding="utf-8").splitlines():
            try:
                if int(json.loads(line).get("step", 0)) <= step:
                    keep.append(line)
            except ValueError:
                continue
        self.jsonl_path.write_text("".join(x + "\n" for x in keep), encoding="utf-8")

    def scalars(self, values: dict[str, float], step: int, kind: str = "step") -> None:
        clean = {k: float(v) for k, v in values.items() if _finite(v)}
        for k, v in clean.items():
            if self.tb is not None:
                self.tb.add_scalar(k, v, step)
        self.jsonl.write(json.dumps({"type": kind, "step": int(step), "time": time.time(), **clean}) + "\n")

    def text(self, tag: str, text: str, step: int = 0) -> None:
        if self.tb is not None:
            self.tb.add_text(tag, text, step)

    def epoch(self, row: dict[str, Any]) -> None:
        self.rows.append(row)
        step = int(row["global_step"])
        numeric = {k: v for k, v in row.items() if k not in ("fold", "epoch", "global_step") and _finite(v)}
        for k, v in numeric.items():
            if self.tb is not None:
                self.tb.add_scalar(_tb_tag(k), float(v), int(row["epoch"]) if k.startswith(("val_", "oof_")) else step)
        self.jsonl.write(json.dumps({"type": "epoch", "step": step, "time": time.time(),
                                     **{k: (float(v) if _finite(v) and not isinstance(v, bool) else v) for k, v in row.items()}}) + "\n")
        self.write_csv()
        self.flush()

    def write_csv(self) -> None:
        cols = [c for c in BASE_COLUMNS if any(c in r for r in self.rows)]
        cols += sorted({k for r in self.rows for k in r} - set(cols))
        tmp = self.fold_dir / "epoch_metrics.csv.tmp"
        with open(tmp, "w", newline="", encoding="utf-8") as fh:
            w = csv.DictWriter(fh, fieldnames=cols)
            w.writeheader()
            for r in self.rows:
                w.writerow({k: ("" if (isinstance(r.get(k), float) and not math.isfinite(r[k])) else r.get(k, "")) for k in cols})
        tmp.replace(self.fold_dir / "epoch_metrics.csv")

    def flush(self) -> None:
        self.jsonl.flush()
        if self.tb is not None:
            self.tb.flush()

    def close(self) -> None:
        self.flush()
        self.jsonl.close()
        if self.tb is not None:
            self.tb.close()


# ------------------------------------------------------------------------------------------------------------------
class Best:
    """Best value (maximised) and epoch per named metric; persisted in best.json."""
    def __init__(self, path: Path, state: dict | None = None):
        self.path = Path(path)
        if state is None and self.path.is_file():
            state = json.loads(self.path.read_text(encoding="utf-8"))
        self.state: dict[str, dict] = dict(state or {})

    def update(self, name: str, value: Any, epoch: int, step: int = 0) -> bool:
        if not _finite(value):
            return False
        cur = self.state.get(name)
        if cur is None or float(value) > float(cur["value"]) + 1e-9:
            self.state[name] = {"value": float(value), "epoch": int(epoch), "step": int(step)}
            self.path.write_text(json.dumps(self.state, indent=2), encoding="utf-8")
            return True
        return False


def copy_atomic(src: Path, dst: Path) -> None:
    tmp = Path(str(dst) + ".tmp")
    shutil.copyfile(src, tmp)
    tmp.replace(dst)


def prune_epoch_files(ckpt_dir: Path, keep_last: int) -> list[str]:
    """Delete epoch{N}.pt files except the newest `keep_last` (0 = keep everything). Returns the removed names."""
    if keep_last <= 0:
        return []
    files = sorted((p for p in Path(ckpt_dir).glob("epoch*.pt") if re.fullmatch(r"epoch\d+\.pt", p.name)),
                   key=lambda p: int(p.stem[5:]))
    removed = []
    for p in files[:-keep_last]:
        p.unlink()
        removed.append(p.name)
    return removed
