#!/usr/bin/env python3
"""Build time-blocked item-level label statistics from train (all positions + deep positions).

  python build_item_stats.py --data D --output runs/item_stats --blocks 6 --nb-bits 25 --deep-pos 30

Writes runs/item_stats.npy (uint16, shape (4, blocks, 2**nb_bits), ~1.6 GB for the defaults) and runs/item_stats.json.
Channels: 0 count(all positions), 1 positives(all), 2 count(pos >= deep_pos), 3 positives(pos >= deep_pos).
Why deep positions: original position strongly drives clicks in train (CTR 12% at pos 0 vs ~1% at pos 200+), so the CTR of
an item measured where it was rarely shown at the top is a much less position-biased popularity estimate.
Why time blocks: a train feed in block b may only use blocks < b (see ItemStats), exactly like val/test which come after train.
Takes one pass over train columns timestamp/item_id/target/pos (minutes, single process).
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pyarrow.compute as pc
import pyarrow.parquet as pq

from ranking_data import item_bucket


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--data", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True, help="path prefix, writes PREFIX.npy and PREFIX.json")
    p.add_argument("--blocks", type=int, default=6)
    p.add_argument("--nb-bits", type=int, default=25)
    p.add_argument("--deep-pos", type=int, default=30)
    p.add_argument("--max-parts", type=int, default=0, help="debug: use only the first N train parts")
    a = p.parse_args()
    root = a.data.expanduser().resolve()
    parts = sorted((root / "train" / "impressions").glob("part-*.parquet"))
    if a.max_parts:
        parts = parts[:a.max_parts]
    if not parts:
        raise SystemExit("no train parts found")

    t0 = time.time()
    ts_all = np.concatenate([np.asarray(pq.read_table(f, columns=["timestamp"]).column(0).to_numpy(), dtype=np.int64) for f in parts])
    edges = np.quantile(ts_all, np.linspace(0, 1, a.blocks + 1)[1:-1]).astype(np.int64)  # blocks-1 interior edges
    print(f"{len(ts_all):,} train feeds; block edges {edges.tolist()}", flush=True)
    del ts_all

    nb = 1 << a.nb_bits
    a.output.parent.mkdir(parents=True, exist_ok=True)
    arr = np.lib.format.open_memmap(str(a.output) + ".npy", mode="w+", dtype=np.uint16, shape=(4, a.blocks, nb))
    flat = arr.reshape(-1)
    tot = np.zeros(4)

    def add(channel: int, block: np.ndarray, bucket: np.ndarray) -> None:
        if bucket.size == 0:
            return
        idx = (channel * a.blocks + block) * nb + bucket
        u, c = np.unique(idx, return_counts=True)
        flat[u] = np.minimum(flat[u].astype(np.uint32) + c.astype(np.uint32), 65535).astype(np.uint16)

    for i, part in enumerate(parts, 1):
        pf = pq.ParquetFile(part)
        for rb in pf.iter_batches(batch_size=2048, columns=["timestamp", "item_id", "target", "pos"]):
            ts = np.asarray(rb.column(0).to_numpy(zero_copy_only=False), dtype=np.int64)
            lens = np.asarray(rb.column(1).value_lengths().to_numpy(zero_copy_only=False), dtype=np.int64)
            ids = np.asarray(rb.column(1).flatten().to_numpy(zero_copy_only=False), dtype=np.int64)
            y = np.asarray(pc.fill_null(rb.column(2).flatten(), 0).to_numpy(zero_copy_only=False), dtype=np.int64)
            pos = np.asarray(pc.fill_null(rb.column(3).flatten(), -1).to_numpy(zero_copy_only=False), dtype=np.int64)
            block = np.repeat(np.searchsorted(edges, ts, side="right"), lens)
            bucket = item_bucket(ids, a.nb_bits)
            deep = pos >= a.deep_pos
            posm = y > 0
            add(0, block, bucket); add(1, block[posm], bucket[posm])
            add(2, block[deep], bucket[deep]); add(3, block[deep & posm], bucket[deep & posm])
            tot += [len(ids), posm.sum(), deep.sum(), (deep & posm).sum()]
        print(f"part {i}/{len(parts)} done ({time.time() - t0:.0f}s)", flush=True)
    arr.flush()
    meta = {"nb_bits": a.nb_bits, "blocks": a.blocks, "edges": edges.tolist(), "deep_pos": a.deep_pos,
            "base_all": float(tot[1] / tot[0]), "base_deep": float(tot[3] / max(tot[2], 1)),
            "rows_all": int(tot[0]), "rows_deep": int(tot[2])}
    Path(str(a.output) + ".json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"Saved {a.output}.npy/.json; base CTR all={meta['base_all']:.4f}, deep={meta['base_deep']:.4f}", flush=True)


if __name__ == "__main__":
    main()
