"""Control-flow test of the OOF trainer WITHOUT torch / real data.

The functions _run_oof / run_oof / _summarize_eval / _oof_signature are extracted from train_transformer.py (via ast) and run
with fake model / optimiser / loaders. This checks: per-epoch checkpoints (epoch*.pt, last.pt, best_val.pt, best_oof.pt,
model_final.pt), resume.pt + crash/resume, pruning, best tracking, logs (train.log / oof_run.log), metrics.jsonl,
epoch_metrics.csv, TensorBoard events, DONE.json, --oof-final best_val.   Run: python test_oof_flow.py
"""
from __future__ import annotations

import argparse
import ast
import csv
import os
import json
import pickle
import platform
import random
import shutil
import tempfile
import time
import traceback
import types
from pathlib import Path
from typing import Any

os.environ.setdefault("TQDM_DISABLE", "1")      # keep the test output readable

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
from tqdm import tqdm

from oof_utils import ScoreWriter

SRC = Path(__file__).with_name("train_transformer.py").read_text(encoding="utf-8")
STATE: dict[str, Any] = {}
CURVE_VAL = [0.30, 0.34, 0.33, 0.32]        # best held-out-val epoch = 2
CURVE_OOF = [0.25, 0.26, 0.28, 0.27]        # best OOF-sample epoch = 3


# ------------------------------------------------------------------------------------------------ fakes
class FakeTensor:
    def cpu(self): return self


class FakeTorch:
    __version__ = "fake"

    class amp:
        class GradScaler:
            def __init__(self, device, enabled=False): self.n = 0
            def state_dict(self): return {"n": self.n}
            def load_state_dict(self, d): self.n = d["n"]

    class optim:
        class AdamW:
            def __init__(self, params, lr, weight_decay, betas): self.param_groups = [{"lr": lr}]; self.t = 0
            def state_dict(self): return {"t": self.t, "lr": self.param_groups[0]["lr"]}
            def load_state_dict(self, d): self.t = d["t"]; self.param_groups[0]["lr"] = d["lr"]

    cuda = types.SimpleNamespace(get_rng_state_all=lambda: [])

    @staticmethod
    def load(path, map_location=None, weights_only=False):
        with open(path, "rb") as f:
            return pickle.load(f)

    get_rng_state = staticmethod(lambda: FakeTensor())
    set_rng_state = staticmethod(lambda x: None)


class FakeModel:
    def __init__(self, **cfg): self.steps = 0; self.epoch = -1
    def to(self, d): return self
    def parameters(self): return [types.SimpleNamespace(numel=lambda: 10)]
    def state_dict(self): return {"steps": self.steps, "epoch": self.epoch}
    def load_state_dict(self, sd): self.steps, self.epoch = sd["steps"], sd["epoch"]
    def train(self): return self
    def eval(self): return self
    def load_history_event_checkpoint(self, p): pass


class FakeEMA:
    def __init__(self, model, decay): self.model = FakeModel(); self.updates = 0
    def update(self, model): self.updates += 1; self.model.steps, self.model.epoch = model.steps, model.epoch


class FakeScheduler:
    def __init__(self): self.n = 0
    def state_dict(self): return {"n": self.n}
    def load_state_dict(self, d): self.n = d["n"]


def fake_make_loader(args, data_root, split, *, shuffle, seed, with_pos, batch_size, category_stats, device, feed_keep_ids=None,
                     max_feeds=0, with_target=True, **kw):
    ids = np.asarray(feed_keep_ids if feed_keep_ids is not None else [], dtype=np.int64)
    epoch = (seed - args.seed - 17 * STATE["k"]) // 1009 if split == "train" and shuffle else None
    for i in range(0, len(ids), batch_size):
        yield {"epoch": epoch}, [{"feed_id": int(f)} for f in ids[i:i + batch_size]]


def fake_train_step(model, raw, optimizer, scaler, scheduler, args, device, amp_enabled, amp_dtype, use_pos):
    crash = STATE.get("crash")
    if crash and STATE["k"] == crash["fold"] and raw.get("epoch") == crash["epoch"]:
        STATE.pop("crash"); raise RuntimeError("simulated crash")
    model.steps += 1; optimizer.t += 1; scheduler.n += 1; scaler.n += 1
    if raw.get("epoch") is not None:
        model.epoch = raw["epoch"]
    STATE.setdefault("val_batches_pos", []).append(use_pos)
    return 1.0 / model.steps, {"main": 0.4, "aux": {"a": 0.1}, "name": "x"}, np.array([0.3, 0.7])


def fake_evaluate(model, args, data_root, device, amp_enabled, amp_dtype, category_stats, *, desc="", split="val", feed_keep_ids=None, **kw):
    ids = np.asarray(feed_keep_ids)
    v = (CURVE_VAL if split == "val" else CURVE_OOF)[model.epoch]
    return {"ndcg": v, "random": 0.2, "feeds": len(ids), "feed_ids": ids, "per_feed": np.full(len(ids), v), "lengths": np.full(len(ids), 40),
            "by_length": [{"bin": "5-29", "ndcg": v, "random": 0.2, "gain": v - 0.2, "feeds": len(ids)}]}


def fake_score_to_parquet(model, args, data_root, split, keep_ids, path, device, amp_enabled, amp_dtype, category_stats, last_ids=None):
    n = 0 if keep_ids is None else len(keep_ids)
    w = ScoreWriter(path, split != "test", last_ids is not None)
    ids = np.asarray(keep_ids if keep_ids is not None else [999999], dtype=np.int64)
    w.write(ids, np.zeros(len(ids)), np.full(len(ids), float(model.epoch)), np.zeros(len(ids)) if split != "test" else None,
            np.zeros(len(ids), bool) if last_ids is not None else None)
    w.close()
    STATE.setdefault("scored_with_epoch", []).append((split, model.epoch))
    return {"feeds": n, "rows": len(ids), "ndcg": 0.3, "ndcg_sum": 0.3 * n, "ndcg_last": 0.3, "feeds_last": 1, "ndcg_last_sum": 0.3}


def atomic_save(obj, path):
    tmp = Path(str(path) + ".tmp")
    with open(tmp, "wb") as f:
        pickle.dump(obj, f)
    tmp.replace(path)


def build_namespace():
    tree = ast.parse(SRC)
    want = {"_np_default", "_summarize_eval", "_oof_signature", "run_oof", "_run_oof"}
    ns: dict[str, Any] = dict(
        np=np, json=json, time=time, random=random, shutil=shutil, platform=platform, traceback=traceback, Path=Path, Any=Any, tqdm=tqdm,
        torch=FakeTorch, AdaptiveSignalRanker=FakeModel, EMA=FakeEMA, make_loader=fake_make_loader, train_step=fake_train_step,
        evaluate=fake_evaluate, score_to_parquet=fake_score_to_parquet, atomic_torch_save=atomic_save,
        count_feeds=lambda root, split, feed_keep_ids=None, **kw: len(feed_keep_ids), load_embedding_memmap=lambda p: None,
        compute_last_feed_ids=lambda root, split: (np.arange(0, 10 ** 7, 2, dtype=np.int64), None),
        json_write=lambda p, o: Path(p).write_text(json.dumps(o, indent=1)),
        make_scheduler=lambda opt, total, warm: FakeScheduler(), set_seed=lambda s: STATE.__setitem__("k", (s - 2026) // 101),
        EXPERT_NAMES=("rel", "ui"), describe=lambda r: "")
    for node in tree.body:
        if isinstance(node, ast.FunctionDef) and node.name in want:
            exec(compile(ast.Module([node], []), "train_transformer.py", "exec"), ns)
    assert want <= set(ns), want - set(ns)
    return ns


def make_data(root: Path, n_train=400, n_val=60, users=150):
    rng = np.random.default_rng(0)
    for split, first, n in (("train", 100000, n_train), ("val", 200000, n_val), ("test", 300000, 30)):
        d = root / split / "impressions"; d.mkdir(parents=True)
        pq.write_table(pa.table({"feed_id": pa.array(np.arange(first, first + n), pa.int32()),
                                 "user_id": pa.array(rng.integers(1, users, n), pa.int32())}), d / "part-00000.parquet")


def make_args(**over) -> argparse.Namespace:
    a = dict(oof_folds=2, oof_fold="all", oof_group="user", oof_val_repeat=2, oof_score_splits=["train", "val"], oof_eval_every_epochs=1,
             oof_no_test=False, oof_final="last", oof_train_monitor_feeds=50, oof_log_every=3, oof_keep_epochs=0, oof_tensorboard=True,
             oof_resume=True, oof_restart=False, oof_keep_resume=False, seed=2026, epochs=4, lr=1e-3, weight_decay=0.01, warmup_steps=10,
             batch_size=16, ema_decay=0.999, max_train_feeds=0, max_steps_per_epoch=0, val_last_only=True, _val_ft_ids=None,
             history_event_cache=None, history_source_cache=None, feed_cache=None, d_model=32, nhead=4)
    a.update(over)
    return argparse.Namespace(**a)


def run(ns, root: Path, out: Path, args):
    ns["run_oof"](args, root, types.SimpleNamespace(type="cpu"), False, None, False, {}, {"d_model": 32}, None,
                  lambda state, ndcg, tag: {"model_state": state, "ndcg_at_30": ndcg, "tag": tag}, out, True)


def load(p): return pickle.load(open(p, "rb"))


# ------------------------------------------------------------------------------------------------ tests
def test_full_run():
    ns = build_namespace()
    with tempfile.TemporaryDirectory() as t:
        root, out = Path(t) / "data", Path(t) / "out"; out.mkdir(); make_data(root)
        STATE.clear(); run(ns, root, out, make_args())
        for k in (0, 1):
            f = out / f"fold{k}"
            assert (f / "DONE.json").is_file() and not (f / "resume.pt").exists()
            assert sorted(p.name for p in (f / "epochs").glob("*.pt")) == [f"epoch00{e}.pt" for e in (1, 2, 3, 4)]
            assert load(f / "last.pt")["epoch"] == 4 and load(f / "last.pt")["model_state"]["epoch"] == 3
            assert load(f / "best_val.pt")["epoch"] == 2 and load(f / "best_oof.pt")["epoch"] == 3     # curves above
            best = json.loads((f / "best.json").read_text())
            assert best["val"]["epoch"] == 2 and abs(best["val"]["value"] - 0.34) < 1e-9 and best["oof"]["epoch"] == 3
            rows = list(csv.DictReader(open(f / "epoch_metrics.csv")))
            assert [r["epoch"] for r in rows] == ["1", "2", "3", "4"] and abs(float(rows[1]["val_last_ndcg"]) - 0.34) < 1e-9
            assert "val_len_5-29" in rows[0] and "oof_ndcg" in rows[0] and abs(float(rows[0]["best_val_so_far"]) - 0.3) < 1e-9
            recs = [json.loads(l) for l in open(f / "metrics.jsonl")]
            kinds = [r["type"] for r in recs]
            assert kinds.count("epoch") == 4 and kinds.count("final") == 1 and kinds.count("step") > 4, kinds
            step = next(r for r in recs if r["type"] == "step")
            assert {"train/loss", "train/lr", "train/gate/rel", "train/parts/main", "train/parts/aux/a", "perf/feeds_per_s"} <= set(step), set(step)
            logt = (f / "train.log").read_text()
            assert "[fold %d epoch 4/4]" % k in logt and "held-out val NDCG@30" in logt and "OOF train-sample" in logt and logt.count("saved epoch") == 4
            d = json.loads((f / "DONE.json").read_text())
            assert d["final_checkpoint"] == "last" and d["oof_val"]["feeds"] > 0 and d["test"]["rows"] == 1 and len(d["history"]) == 4
            assert (f / "config.json").is_file() and json.loads((f / "env.json").read_text())["parameters"] == 10
            assert load(f / "model_final.pt")["model_state"]["epoch"] == 3
            assert list((out / "tb" / f"fold{k}").glob("events.out.*")), "no TensorBoard events"
        assert "[oof] done." in (out / "oof_run.log").read_text()
        assert all(x for x in STATE["val_batches_pos"][:1]) and False in STATE["val_batches_pos"], "val batches must run without pos"
        assert ("val", 3) in STATE["scored_with_epoch"] and ("test", 3) in STATE["scored_with_epoch"]
        from tensorboard.backend.event_processing.event_accumulator import EventAccumulator
        ea = EventAccumulator(str(out / "tb" / "fold0")); ea.Reload()
        tags = set(ea.Tags()["scalars"])
        assert {"val_holdout/last_ndcg", "oof_train_sample/ndcg", "train/loss", "epoch/train_loss", "oof_final/val_ndcg"} <= tags, tags
        assert [e.step for e in ea.Scalars("val_holdout/last_ndcg")] == [1, 2, 3, 4]
        # rerun: finished folds are skipped
        STATE.clear(); run(ns, root, out, make_args()); assert "scored_with_epoch" not in STATE
    print("full run ok")


def test_resume_and_options():
    ns = build_namespace()
    with tempfile.TemporaryDirectory() as t:
        root, out = Path(t) / "data", Path(t) / "out"; out.mkdir(); make_data(root)
        STATE.clear(); STATE["crash"] = {"fold": 0, "epoch": 2}         # dies at the first step of epoch 3
        try:
            run(ns, root, out, make_args(oof_keep_epochs=2)); raise AssertionError("no crash")
        except RuntimeError as e:
            assert "simulated" in str(e)
        f0 = out / "fold0"
        assert (f0 / "resume.pt").is_file() and not (f0 / "DONE.json").exists()
        assert load(f0 / "resume.pt")["epoch"] == 2 and "FAILED" in (f0 / "train.log").read_text() and "FAILED" in (out / "oof_run.log").read_text()
        steps_before_crash = [json.loads(l)["step"] for l in open(f0 / "metrics.jsonl")]
        # a changed hyper-parameter must be refused instead of silently mixing runs
        try:
            run(ns, root, out, make_args(lr=5e-4)); raise AssertionError("signature not checked")
        except SystemExit as e:
            assert "--oof-restart" in str(e)
        run(ns, root, out, make_args(oof_keep_epochs=2))                 # continues from epoch 2
        log0 = (f0 / "train.log").read_text()
        assert "RESUMED after epoch 2/4" in log0
        rows = list(csv.DictReader(open(f0 / "epoch_metrics.csv")))
        assert [r["epoch"] for r in rows] == ["1", "2", "3", "4"], rows       # no duplicated epochs
        assert sorted(p.name for p in (f0 / "epochs").glob("*.pt")) == ["epoch003.pt", "epoch004.pt"]   # --oof-keep-epochs 2
        assert (f0 / "best_val.pt").is_file() and load(f0 / "best_val.pt")["epoch"] == 2          # survives pruning
        recs = [json.loads(l) for l in open(f0 / "metrics.jsonl")]
        assert [r["step"] for r in recs if r["type"] == "epoch"] == sorted(r["step"] for r in recs if r["type"] == "epoch")
        assert not any(r["type"] == "epoch" and r["step"] == steps_before_crash[-1] + 999 for r in recs)
        assert (f0 / "DONE.json").is_file() and not (f0 / "resume.pt").exists()
    print("resume ok")


def test_final_best_and_restart():
    ns = build_namespace()
    with tempfile.TemporaryDirectory() as t:
        root, out = Path(t) / "data", Path(t) / "out"; out.mkdir(); make_data(root)
        STATE.clear(); run(ns, root, out, make_args(oof_final="best_val", oof_fold="0"))
        d = json.loads((out / "fold0" / "DONE.json").read_text())
        assert d["final_checkpoint"] == "best_val" and ("val", 1) in STATE["scored_with_epoch"], STATE["scored_with_epoch"]   # epoch index 1 = epoch 2
        assert not (out / "fold1").exists() or not (out / "fold1" / "DONE.json").exists()      # only fold 0 was requested
        # --oof-restart on an unfinished fold wipes its artifacts
        (out / "fold0" / "DONE.json").unlink()
        run(ns, root, out, make_args(oof_final="last", oof_fold="0", oof_restart=True))
        assert "RESUMED" not in (out / "fold0" / "train.log").read_text().split("[oof] fold 0 finished")[-1]
        assert len(list(csv.DictReader(open(out / "fold0" / "epoch_metrics.csv")))) == 4
        # no tensorboard / no test split / no train monitor
        STATE.clear(); out2 = Path(t) / "out2"; out2.mkdir()
        run(ns, root, out2, make_args(oof_tensorboard=False, oof_no_test=True, oof_train_monitor_feeds=0, oof_fold="1"))
        assert not (out2 / "tb").exists() and "test" not in json.loads((out2 / "fold1" / "DONE.json").read_text())
        row = next(csv.DictReader(open(out2 / "fold1" / "epoch_metrics.csv")))
        assert "oof_ndcg" not in row or row["oof_ndcg"] == ""
        assert not (out2 / "fold1" / "best_oof.pt").exists() and (out2 / "fold1" / "best_val.pt").is_file()
    print("final/restart/options ok")


if __name__ == "__main__":
    test_full_run(); test_resume_and_options(); test_final_best_and_restart()
    print("ALL OK")
