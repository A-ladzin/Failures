"""Torch-free tests of oof_tracking.py. Run: python test_oof_tracking.py"""
from __future__ import annotations

import csv
import json
import sys
import tempfile
from pathlib import Path

from oof_tracking import Best, Tracker, copy_atomic, prune_epoch_files, tee_stdout


def test_tee():
    with tempfile.TemporaryDirectory() as t:
        log = Path(t) / "a" / "run.log"; inner = Path(t) / "inner.log"
        with tee_stdout(log):
            print("hello", flush=True)
            with tee_stdout(inner):                       # nesting: inner lines go to both files
                print("nested\nsecond line")
            print("partial", end="")
        assert sys.stdout is sys.__stdout__ or hasattr(sys.stdout, "write")
        lines = log.read_text().splitlines()
        assert [l[20:] for l in lines] == ["hello", "nested", "second line", "partial"], lines
        assert [l[20:] for l in inner.read_text().splitlines()] == ["nested", "second line"]
        assert lines[0][4] == "-" and lines[0][13] == ":"             # time stamp prefix
    print("tee ok")


def test_best_prune_copy():
    with tempfile.TemporaryDirectory() as t:
        t = Path(t); b = Best(t / "best.json")
        assert b.update("val", 0.30, 1) and not b.update("val", 0.30, 2) and b.update("val", 0.31, 3)
        assert not b.update("val", float("nan"), 4) and b.update("oof", 0.2, 1)
        assert Best(t / "best.json").state["val"]["epoch"] == 3          # persisted
        for e in range(1, 7):
            (t / f"epoch{e:03d}.pt").write_bytes(b"x" * e)
        (t / "last.pt").write_bytes(b"l"); (t / "best_val.pt").write_bytes(b"b")
        assert prune_epoch_files(t, 0) == []
        assert prune_epoch_files(t, 2) == ["epoch001.pt", "epoch002.pt", "epoch003.pt", "epoch004.pt"]
        assert sorted(p.name for p in t.glob("*.pt")) == ["best_val.pt", "epoch005.pt", "epoch006.pt", "last.pt"]
        copy_atomic(t / "epoch006.pt", t / "last.pt"); assert (t / "last.pt").read_bytes() == b"x" * 6
        assert not list(t.glob("*.tmp"))
    print("best/prune ok")


def test_tracker():
    with tempfile.TemporaryDirectory() as t:
        t = Path(t)
        tr = Tracker(t / "fold0", t / "tb", 0)
        assert tr.tb is not None, "TensorBoard writer missing (pip install tensorboard)"
        for s in (50, 100):
            tr.scalars({"train/loss": 1.0 / s, "train/lr": 1e-4, "bad": float("nan")}, s)
        tr.epoch({"fold": 0, "epoch": 1, "global_step": 100, "train_loss": 0.5, "lr": 1e-4, "val_last_ndcg": 0.31, "oof_ndcg": 0.29,
                  "val_len_5-29": 0.55, "oof_len_5-29": 0.5})
        tr.epoch({"fold": 0, "epoch": 2, "global_step": 200, "train_loss": 0.4, "lr": 5e-5, "val_last_ndcg": 0.33, "oof_ndcg": float("nan"),
                  "val_len_5-29": 0.56, "val_len_30-49": 0.4})
        tr.close()
        rows = list(csv.DictReader(open(t / "fold0" / "epoch_metrics.csv")))
        assert len(rows) == 2 and list(rows[0])[:4] == ["fold", "epoch", "global_step", "train_loss"], list(rows[0])
        assert rows[1]["oof_ndcg"] == "" and rows[0]["val_len_30-49"] == "" and rows[1]["val_len_30-49"] == "0.4"
        recs = [json.loads(l) for l in open(t / "fold0" / "metrics.jsonl")]
        assert [r["type"] for r in recs] == ["step", "step", "epoch", "epoch"] and "bad" not in recs[0]
        # TensorBoard events can be read back
        from tensorboard.backend.event_processing.event_accumulator import EventAccumulator
        ea = EventAccumulator(str(t / "tb" / "fold0")); ea.Reload()
        tags = set(ea.Tags()["scalars"])
        assert {"train/loss", "val_holdout/last_ndcg", "oof_train_sample/ndcg", "epoch/train_loss", "val_holdout/len_5-29"} <= tags, tags
        assert [e.step for e in ea.Scalars("val_holdout/last_ndcg")] == [1, 2]       # per-epoch metrics are indexed by epoch
        assert [e.step for e in ea.Scalars("train/loss")] == [50, 100]
        # resume from the checkpoint of epoch 1 (step 100): later records are dropped, rows continue
        tr2 = Tracker(t / "fold0", t / "tb", 0, rows=rows[:1], resume_step=100)
        tr2.scalars({"train/loss": 0.123}, 150)
        tr2.epoch({"fold": 0, "epoch": 2, "global_step": 200, "train_loss": 0.41, "val_last_ndcg": 0.34})
        tr2.close()
        recs = [json.loads(l) for l in open(t / "fold0" / "metrics.jsonl")]
        assert [(r["type"], r["step"]) for r in recs] == [("step", 50), ("step", 100), ("epoch", 100), ("step", 150), ("epoch", 200)], recs
        assert len(list(csv.DictReader(open(t / "fold0" / "epoch_metrics.csv")))) == 2
    print("tracker ok")


if __name__ == "__main__":
    test_tee(); test_best_prune_copy(); test_tracker()
    print("ALL OK")
