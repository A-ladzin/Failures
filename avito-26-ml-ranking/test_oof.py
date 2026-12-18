"""Torch-free tests of the OOF machinery (oof_utils.py, oof_merge.py). Run: python test_oof.py"""
from __future__ import annotations

import json
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from oof_merge import average_test, epoch_table, exact_ndcg, merge_split
from oof_utils import ScoreWriter, feed_fold_table, fold_of, interleave, split_ids, steps_for


def write_split(root: Path, split: str, feeds: np.ndarray, users: np.ndarray, parts: int = 3) -> None:
    d = root / split / "impressions"
    d.mkdir(parents=True)
    for i, idx in enumerate(np.array_split(np.arange(len(feeds)), parts)):
        pq.write_table(pa.table({"feed_id": pa.array(feeds[idx], pa.int32()), "user_id": pa.array(users[idx], pa.int32())}),
                       d / f"part-{i:05d}.parquet")


def test_folds():
    rng = np.random.default_rng(0)
    K = 5
    users_tr = rng.integers(1, 20000, 60000); feeds_tr = np.arange(100000, 160000)
    users_va = rng.integers(1, 20000, 8000);  feeds_va = np.arange(200000, 208000)
    users_tr[:50] = 0                                          # absent user ids must not form one group
    with tempfile.TemporaryDirectory() as t:
        root = Path(t)
        write_split(root, "train", feeds_tr, users_tr); write_split(root, "val", feeds_va, users_va)
        ftr, fold_tr = feed_fold_table(root, "train", K, "user", 7)
        fva, fold_va = feed_fold_table(root, "val", K, "user", 7)
        assert np.array_equal(ftr, feeds_tr) and np.array_equal(fva, feeds_va)
        # same user -> same fold, across feeds AND across splits
        u2f = {}
        for u, f in zip(np.concatenate([users_tr, users_va]), np.concatenate([fold_tr, fold_va])):
            if u != 0:
                assert u2f.setdefault(int(u), int(f)) == int(f), "a user is split over several folds"
        sizes = np.bincount(fold_tr, minlength=K)
        assert sizes.min() > 0.8 * sizes.mean() and sizes.max() < 1.2 * sizes.mean(), sizes
        # absent users spread over folds
        assert len(set(fold_tr[:50].tolist())) > 1
        # feed-level grouping reproduces feed_id % K
        _, fold_f = feed_fold_table(root, "train", K, "feed")
        assert np.array_equal(fold_f, feeds_tr % K)
        for held in range(K):
            tr, ho = split_ids(ftr, fold_tr, held)
            assert np.intersect1d(tr, ho).size == 0 and tr.size + ho.size == ftr.size
            assert np.all(np.diff(tr) > 0) and np.all(np.diff(ho) > 0)
        # every feed is held out exactly once
        assert sum(split_ids(ftr, fold_tr, h)[1].size for h in range(K)) == ftr.size
    # duplicate feed ids are rejected
    with tempfile.TemporaryDirectory() as t:
        write_split(Path(t), "train", np.array([1, 2, 2, 3]), np.array([5, 5, 6, 6]))
        try:
            feed_fold_table(Path(t), "train", 3); raise AssertionError("duplicates not detected")
        except ValueError:
            pass
    print("folds ok")


def test_interleave():
    out = list(interleave({"train": lambda: iter(range(900)), "val": lambda: iter(range(100))}, {"train": 900, "val": 100}, 1))
    assert sorted(k for k, _ in out).count("val") == 100 and len(out) == 1000
    first = [k for k, _ in out[:500]]
    assert 30 < first.count("val") < 70, first.count("val")     # val spread over the epoch, not appended at the end
    # wrong expectations / empty stream are fine
    assert len(list(interleave({"a": lambda: iter(()), "b": lambda: iter(range(5))}, {"a": 3, "b": 1}, 0))) == 5
    assert steps_for(1000, 128) == 8
    print("interleave ok")


def test_merge():
    K = 3
    rng = np.random.default_rng(1)
    with tempfile.TemporaryDirectory() as t:
        run = Path(t)
        done, tests = [], []
        for k in range(K):
            fd = run / f"fold{k}"; fd.mkdir()
            info = {}
            for split in ("train", "val"):
                w = ScoreWriter(fd / f"oof_{split}.parquet", True, split == "val")
                feeds = np.arange(k * 100, k * 100 + 20) + (1000 if split == "val" else 0)
                nds, lasts = [], []
                for f in feeds:
                    n = int(rng.integers(5, 12)); y = np.zeros(n, np.int8); y[rng.integers(n)] = 1
                    w.write(np.full(n, f), np.arange(n), rng.normal(size=n), y, np.full(n, f % 2 == 0))
                    nds.append(0.3 + 0.01 * k); lasts.append(f % 2 == 0)
                rows = w.close()
                lasts = np.asarray(lasts); nds = np.asarray(nds)
                info[f"oof_{split}"] = {"feeds": len(feeds), "ndcg_sum": float(nds.sum()), "ndcg": float(nds.mean()), "rows": rows}
                if split == "val":
                    info[f"oof_{split}"].update(feeds_last=int(lasts.sum()), ndcg_last_sum=float(nds[lasts].sum()))
            tf = np.arange(10); rows = []
            tw = ScoreWriter(fd / "test_scores.parquet", False)
            for f in range(5000, 5010):
                n = 6; tw.write(np.full(n, f), np.arange(n), rng.normal(size=n) * (k + 1) + 3 * k)
            tw.close()
            (fd / "DONE.json").write_text(json.dumps(info)); done.append(info)
        out = run / "merged"; out.mkdir()
        r = merge_split(run, list(range(K)), "val", out / "oof_val.parquet")
        assert r["feeds"] == 60 and r["rows"] == pq.ParquetFile(out / "oof_val.parquet").metadata.num_rows
        nd = exact_ndcg(done, "val")
        assert abs(nd["ndcg_at_30"] - np.mean([0.3, 0.31, 0.32])) < 1e-12 and nd["feeds_last"] == 30
        # per-feed z-average of folds with different scales/offsets
        avg = average_test(run, list(range(K)))
        manual = []
        for k in range(K):
            d = pd.read_parquet(run / f"fold{k}" / "test_scores.parquet").sort_values(["feed_id", "item_id"]).reset_index(drop=True)
            g = d.groupby("feed_id")["score"]; manual.append(((d.score - g.transform("mean")) / g.transform("std")).to_numpy())
        assert np.allclose(avg["score"].to_numpy(), np.mean(manual, 0), atol=1e-5)
        # a feed present in two folds is rejected
        w = ScoreWriter(run / "fold1" / "oof_train.parquet", True); w.write(np.full(3, 5), np.arange(3), np.zeros(3), np.zeros(3, np.int8)); w.close()
        w = ScoreWriter(run / "fold0" / "oof_train.parquet", True); w.write(np.full(3, 5), np.arange(3), np.zeros(3), np.zeros(3, np.int8)); w.close()
        try:
            merge_split(run, list(range(K)), "train", out / "oof_train.parquet"); raise AssertionError("overlap not detected")
        except RuntimeError:
            pass
    print("merge ok")


def test_epoch_table():
    with tempfile.TemporaryDirectory() as t:
        run = Path(t)
        for k, vals in enumerate([(0.30, 0.32), (0.31, 0.35), (0.29, 0.34)]):
            fd = run / f"fold{k}"; fd.mkdir()
            rows = [{"fold": k, "epoch": e + 1, "train_loss": 1.0 / (e + 1), "val_last_ndcg": v, "oof_ndcg": v - 0.02}
                    for e, v in enumerate(vals)]
            pd.DataFrame(rows).to_csv(fd / "epoch_metrics.csv", index=False)
        out = run / "merged"; out.mkdir()
        summ = epoch_table(run, [0, 1, 2], out)
        assert summ["best_epoch_by_val_last_ndcg"]["epoch"] == 2
        assert abs(summ["best_epoch_by_val_last_ndcg"]["mean"] - np.mean([0.32, 0.35, 0.34])) < 1e-12
        assert len(pd.read_csv(out / "epoch_metrics.csv")) == 6
        assert epoch_table(run / "nothing", [0], out) == {}
    print("epoch table ok")


if __name__ == "__main__":
    test_folds(); test_interleave(); test_merge(); test_epoch_table()
    print("ALL OK")
