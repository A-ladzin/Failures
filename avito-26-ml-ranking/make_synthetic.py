#!/usr/bin/env python3
"""Generate a tiny synthetic dataset in the competition format for smoke-testing the pipeline.

  python make_synthetic.py --out /tmp/syn --train 600 --val 250 --test 120
The signal is planted (user/item similarity, f1, category) and train clicks are additionally position-biased,
mimicking the real train/val shift. NOT a substitute for the real data - it only proves the code runs end to end.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq


def build_split(rng, out: Path, name: str, n_feeds: int, first_feed: int, with_target: bool, with_pos: bool,
                n_items: int = 3000, n_users: int = 800):
    d = out / name
    (d / "impressions").mkdir(parents=True, exist_ok=True)
    (d / "item_embeddings").mkdir(parents=True, exist_ok=True)
    emb = rng.integers(-60, 60, size=(n_items, 128)).astype(np.int8)
    np.asarray(emb).tofile(d / "item_embeddings" / "data.memmap")
    (d / "item_embeddings" / "data.meta").write_text(json.dumps({"dtype": "int8", "shape": [n_items, 128], "order": "C"}))
    item_cat = np.random.default_rng(123).integers(1, 20, size=n_items)  # shared across splits
    cols = {k: [] for k in ["feed_id", "timestamp", "user_id", "category_id", "f1", "f2", "f3", "f4", "f5", "pos", "target",
                            "item_id__embedding_idx", "item_id", "user_embedding", "history__item_id", "history__category_id",
                            "history__event_type", "history__event_source", "history__item_id__embedding_idx"]}
    sample_pairs = []
    for i in range(n_feeds):
        m = int(rng.integers(5, 120)); h = int(rng.integers(0, 90))
        feed_id = first_feed + i
        eidx = rng.choice(n_items, size=m, replace=False).astype(np.int32)
        user = rng.integers(-60, 60, size=128).astype(np.int8)
        hist_idx = rng.integers(0, n_items, size=h).astype(np.int32)
        if h and rng.random() < 0.1:
            hist_idx[:] = -1
        cos = (emb[eidx].astype(np.float32) @ user.astype(np.float32)) / (np.linalg.norm(emb[eidx], axis=1) * np.linalg.norm(user) + 1e-6)
        f = rng.normal(size=(m, 5)).astype(np.float32)
        cat = item_cat[eidx]
        hcat = item_cat[np.clip(hist_idx, 0, None)] if h else np.zeros(0, dtype=np.int64)
        affinity = np.array([(hcat == c).mean() if h else 0.0 for c in cat])
        logit = -4.5 + 6.0 * cos + 0.8 * f[:, 0] + 2.0 * affinity
        pos = rng.permutation(m) if not with_pos else np.argsort(np.argsort(-(f[:, 3] * -1.0 + rng.normal(scale=0.5, size=m))))
        if with_pos:  # production ranker order correlates with f4 (low f4 first) and drives clicks
            logit = logit + 2.5 * np.exp(-pos / 6.0)
        y = (rng.random(m) < 1 / (1 + np.exp(-logit))).astype(np.int8)
        if y.sum() == 0:
            y[int(rng.integers(0, m))] = 1
        cols["feed_id"].append(feed_id); cols["timestamp"].append(1790000000 + i * 5)
        cols["user_id"].append(int(rng.integers(1, n_users))); cols["category_id"].append(cat.astype(np.int8))
        for j in range(5):
            cols[f"f{j + 1}"].append(f[:, j])
        cols["pos"].append(pos.astype(np.int16)); cols["target"].append(y)
        cols["item_id__embedding_idx"].append(eidx); cols["item_id"].append((eidx + 1).astype(np.int32))
        cols["user_embedding"].append(user)
        cols["history__item_id"].append((hist_idx + 1).astype(np.int32))
        cols["history__category_id"].append(hcat.astype(np.int8))
        cols["history__event_type"].append(rng.integers(1, 11, size=h).astype(np.int8))
        cols["history__event_source"].append(rng.integers(0, 6, size=h).astype(np.int8))
        cols["history__item_id__embedding_idx"].append(hist_idx)
        sample_pairs += [(feed_id, int(x) + 1) for x in eidx]
    schema = {"feed_id": pa.int32(), "timestamp": pa.int32(), "user_id": pa.int32(),
              "category_id": pa.list_(pa.int8()), "pos": pa.list_(pa.int16()), "target": pa.list_(pa.int8()),
              "item_id__embedding_idx": pa.list_(pa.int32()), "item_id": pa.list_(pa.int32()),
              "user_embedding": pa.list_(pa.int8()), "history__item_id": pa.list_(pa.int32()),
              "history__category_id": pa.list_(pa.int8()), "history__event_type": pa.list_(pa.int8()),
              "history__event_source": pa.list_(pa.int8()), "history__item_id__embedding_idx": pa.list_(pa.int32())}
    for j in range(1, 6):
        schema[f"f{j}"] = pa.list_(pa.float32())
    keep = [k for k in cols if (with_target or k != "target") and (with_pos or k != "pos")]
    table = pa.table({k: pa.array(cols[k], type=schema[k]) for k in keep})
    half = n_feeds // 2
    pq.write_table(table.slice(0, half), d / "impressions" / "part-00000.parquet", row_group_size=64, compression="zstd")
    pq.write_table(table.slice(half), d / "impressions" / "part-00001.parquet", row_group_size=64, compression="zstd")
    (d / "impressions" / "_SUCCESS").write_text("")
    return sample_pairs


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--train", type=int, default=600); p.add_argument("--val", type=int, default=250)
    p.add_argument("--test", type=int, default=120); p.add_argument("--seed", type=int, default=0)
    a = p.parse_args()
    rng = np.random.default_rng(a.seed)
    build_split(rng, a.out, "train", a.train, 1, True, True)
    build_split(rng, a.out, "val", a.val, 1_000_000, True, False)
    pairs = build_split(rng, a.out, "test", a.test, 2_000_000, False, False)
    import pandas as pd
    df = pd.DataFrame(pairs, columns=["feed_id", "item_id"]).astype("int32"); df["score"] = np.float32(0)
    df.to_parquet(a.out / "sample_submission.parquet", index=False)
    print(f"Synthetic dataset written to {a.out}")


if __name__ == "__main__":
    main()
