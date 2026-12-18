"""Validation restricted to every user's newest feed (the test score is computed that way)."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

import ranking_data as rd


def _write(tmp: Path, rows):
    d = tmp / "val" / "impressions"
    d.mkdir(parents=True)
    half = len(rows) // 2
    pq.write_table(pa.Table.from_pylist(rows[:half]), d / "part-00000.parquet")      # users span several parts
    pq.write_table(pa.Table.from_pylist(rows[half:]), d / "part-00001.parquet")


def test_last_feed_per_user_by_timestamp_then_feed_id(tmp_path):
    rows = [
        {"user_id": 1, "feed_id": 10, "timestamp": 500}, {"user_id": 1, "feed_id": 11, "timestamp": 300},   # newest: 10
        {"user_id": 2, "feed_id": 20, "timestamp": 100},                                                     # single feed
        {"user_id": 3, "feed_id": 30, "timestamp": 700}, {"user_id": 3, "feed_id": 31, "timestamp": 700},   # tie -> 31
        {"user_id": 0, "feed_id": 40, "timestamp": 10}, {"user_id": 0, "feed_id": 41, "timestamp": 20},     # placeholder-like
        {"user_id": 0, "feed_id": 42, "timestamp": 30},
    ]
    _write(tmp_path, rows)
    ids, st = rd.compute_last_feed_ids(tmp_path, "val")
    assert ids.tolist() == [10, 20, 31, 42]
    assert st == {"feeds": 8, "users": 4, "dropped": 4, "max_feeds_per_user": 3}
    assert rd.count_feeds(tmp_path, "val") == 8
    assert rd.count_feeds(tmp_path, "val", feed_keep_ids=ids) == 4
    assert rd.count_feeds(tmp_path, "val", fold_mod=2, fold_keep=(0,), feed_keep_ids=ids) == 3   # 10, 20, 42 are even
    assert rd._in_sorted(ids, 31) and not rd._in_sorted(ids, 30) and not rd._in_sorted(ids, 99)


def test_iter_raw_rows_and_dataset_filter_feeds(tmp_path):
    import json
    from make_synthetic import build_split
    rng = np.random.default_rng(0)
    build_split(rng, tmp_path, "val", 60, 1000, True, False, n_items=300, n_users=20)   # ~3 feeds per user
    ids, st = rd.compute_last_feed_ids(tmp_path, "val")
    assert 0 < ids.size < st["feeds"]
    got = [int(r["feed_id"]) for r in rd.iter_raw_rows(tmp_path, "val", True, feed_keep_ids=ids)]
    assert sorted(got) == ids.tolist()
    ds = rd.StreamingFeedBatchDataset(tmp_path, "val", True, batch_size=8, shuffle=False, feed_keep_ids=ids[::-1])
    seen = sorted(int(fid) for _, meta in ds for m in meta for fid in [m["feed_id"]])
    assert seen == ids.tolist()
