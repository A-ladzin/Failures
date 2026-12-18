#!/usr/bin/env python3
"""Build item popularity statistics from the *histories* of all users (train + val + test).

  python build_hist_stats.py --data D --output runs/hist_stats --blocks 4 --nb-bits 25

Counts how often every item_id occurs in `history__item_id`, per event-type channel:
  0 all events | 1 event_type 1 | 2 event types 2-4 | 3 event types 5-10
Layout is (2**nb_bits, 4 channels * (blocks + 2)) uint16: one bucket's counters are contiguous (fast random reads).
Column blocks: 0..blocks-1 = train time blocks (by feed timestamp), blocks = val histories, blocks+1 = test histories.
With --user-folds K (default 4) a second table PREFIX.fold.npy is written: (2**nb_bits, 4 channels * K) uint16 with the
counts of ALL histories (train+val+test, every time) split by hash(user_id) % K. The reader (ItemHistStats.fold_features)
removes the feed user's own fold and rescales by K/(K-1): a cross-user popularity that also contains later feeds' histories
(the "future") and is defined identically for train, val and test feeds, without the user's own later clicks.
Reader rules (ItemHistStats): a train feed of block b uses train blocks < b; a val feed uses all train blocks + val;
a test feed uses all train blocks + test. Val/test thus see the same kind of information as in training.
This is information about item popularity/engagement that is NOT contained in train candidate labels, and it also covers
items that never appeared as train candidates.
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

from ranking_data import item_bucket, user_fold

N_CHANNELS = 4


def channel_masks(ev: np.ndarray):
    return [np.ones(len(ev), bool), ev == 1, (ev >= 2) & (ev <= 4), (ev >= 5) & (ev <= 10)]


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--data", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True, help="path prefix, writes PREFIX.npy and PREFIX.json")
    p.add_argument("--blocks", type=int, default=4)
    p.add_argument("--nb-bits", type=int, default=25)
    p.add_argument("--user-folds", type=int, default=4,
                   help="K user folds of the cross-user table PREFIX.fold.npy (0 = do not build it)")
    p.add_argument("--max-parts", type=int, default=0, help="debug: first N parts of each split")
    a = p.parse_args()
    root = a.data.expanduser().resolve()
    split_parts = {}
    for sp in ("train", "val", "test"):
        ps = sorted((root / sp / "impressions").glob("part-*.parquet"))
        split_parts[sp] = ps[:a.max_parts] if a.max_parts else ps
        if not split_parts[sp]:
            raise SystemExit(f"no parts for {sp}")
    t0 = time.time()
    ts_all = np.concatenate([np.asarray(pq.read_table(f, columns=["timestamp"]).column(0).to_numpy(), dtype=np.int64)
                             for f in split_parts["train"]])
    edges = np.quantile(ts_all, np.linspace(0, 1, a.blocks + 1)[1:-1]).astype(np.int64)
    del ts_all
    nb, width = 1 << a.nb_bits, N_CHANNELS * (a.blocks + 2)
    a.output.parent.mkdir(parents=True, exist_ok=True)
    arr = np.lib.format.open_memmap(str(a.output) + ".npy", mode="w+", dtype=np.uint16, shape=(nb, width))
    flat = arr.reshape(-1)
    k = int(a.user_folds)
    if k == 1 or k < 0:
        raise SystemExit("--user-folds must be 0 or >= 2")
    fold_flat = None
    if k:
        fold_arr = np.lib.format.open_memmap(str(a.output) + ".fold.npy", mode="w+", dtype=np.uint16, shape=(nb, N_CHANNELS * k))
        fold_flat = fold_arr.reshape(-1)
    tot_fold = np.zeros(N_CHANNELS)
    tot = np.zeros(N_CHANNELS)
    for sp in ("train", "val", "test"):
        for i, part in enumerate(split_parts[sp], 1):
            for rb in pq.ParquetFile(part).iter_batches(batch_size=2048, columns=["timestamp", "history__item_id", "history__event_type", "user_id"]):
                ts = np.asarray(rb.column(0).to_numpy(zero_copy_only=False), dtype=np.int64)
                lens = np.asarray(rb.column(1).value_lengths().to_numpy(zero_copy_only=False), dtype=np.int64)
                ids = np.asarray(rb.column(1).flatten().to_numpy(zero_copy_only=False), dtype=np.int64)
                ev = np.asarray(rb.column(2).flatten().to_numpy(zero_copy_only=False), dtype=np.int64)
                uid = np.asarray(rb.column(3).to_numpy(zero_copy_only=False), dtype=np.int64)
                if sp == "train":
                    block = np.repeat(np.searchsorted(edges, ts, side="right"), lens)
                else:
                    block = np.full(len(ids), a.blocks + (sp == "test"), dtype=np.int64)
                bucket = item_bucket(ids, a.nb_bits)
                if fold_flat is not None:
                    ev_fold = np.repeat(user_fold(uid, k), lens)
                    for ch, m in enumerate(channel_masks(ev)):
                        if not m.any():
                            continue
                        idx = bucket[m] * (N_CHANNELS * k) + ch * k + ev_fold[m]
                        u, c = np.unique(idx, return_counts=True)
                        fold_flat[u] = np.minimum(fold_flat[u].astype(np.uint32) + c.astype(np.uint32), 65535).astype(np.uint16)
                        tot_fold[ch] += m.sum()
                for ch, m in enumerate(channel_masks(ev)):
                    if not m.any():
                        continue
                    idx = bucket[m] * width + ch * (a.blocks + 2) + block[m]
                    u, c = np.unique(idx, return_counts=True)
                    flat[u] = np.minimum(flat[u].astype(np.uint32) + c.astype(np.uint32), 65535).astype(np.uint16)
                    if sp == "train":
                        tot[ch] += m.sum()
            print(f"{sp} part {i}/{len(split_parts[sp])} ({time.time() - t0:.0f}s)", flush=True)
    arr.flush()
    if fold_flat is not None:
        fold_arr.flush()
    meta = {"user_folds": k, "fold_base_engage": float((tot_fold[2] + tot_fold[3]) / max(tot_fold[0], 1)) if k else None,
            "nb_bits": a.nb_bits, "blocks": a.blocks, "channels": N_CHANNELS, "edges": edges.tolist(),
            "base_engage": float((tot[2] + tot[3]) / max(tot[0], 1)), "train_events": int(tot[0])}
    Path(str(a.output) + ".json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"Saved {a.output}.npy/.json; engagement base={meta['base_engage']:.4f}", flush=True)


if __name__ == "__main__":
    main()
