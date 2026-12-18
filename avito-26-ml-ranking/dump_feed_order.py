#!/usr/bin/env python3
"""What determines the STORED ORDER of candidates inside a train feed?   python dump_feed_order.py --data D --feeds 4000

1) prints a few raw feeds (first 8 and last 14 rows: idx, pos, target, f1..f5, category) so the structure can be read by eye;
2) mean per-feed Spearman(index, X) for X in pos, f1..f5, item_id, item embedding idx, category_id  (|corr| ~ 1 => the list is sorted by X);
3) mean pos, CTR and f-rank profile as a function of the relative index decile and of the distance from the end (0..9).
"""
from __future__ import annotations
import argparse
from pathlib import Path
import numpy as np
import pyarrow.parquet as pq


def rk(v):
    return np.argsort(np.argsort(v, kind="mergesort"), kind="mergesort").astype(float)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--data", type=Path, required=True)
    ap.add_argument("--feeds", type=int, default=4000); ap.add_argument("--show", type=int, default=3)
    a = ap.parse_args()
    part = sorted((a.data.expanduser().resolve() / "train" / "impressions").glob("part-*.parquet"))[0]
    cols = ["feed_id", "category_id", "target", "pos", "item_id", "item_id__embedding_idx", "f1", "f2", "f3", "f4", "f5"]
    tab = pq.ParquetFile(part).read_row_group(0, columns=cols) if pq.ParquetFile(part).num_row_groups else pq.read_table(part, columns=cols)
    rows = tab.to_pylist()[:a.feeds]
    shown = 0
    names = ["pos", "f1", "f2", "f3", "f4", "f5", "item_id", "emb_idx", "category"]
    corr = {n: [] for n in names}
    ctr_end = np.zeros(10); n_end = np.zeros(10); pos_end = np.zeros(10); ctr_dec = np.zeros(10); n_dec = np.zeros(10)
    frank_end = np.zeros((10, 5))
    for r in rows:
        m = len(r["item_id"])
        if m < 40:
            continue
        pos = np.asarray([-1 if p is None else p for p in r["pos"]], float); y = np.asarray(r["target"], float)
        F = np.stack([np.asarray(r[f"f{k}"], float) for k in range(1, 6)], 1)
        idx = np.arange(m, dtype=float)
        series = {"pos": pos, "item_id": np.asarray(r["item_id"], float), "emb_idx": np.asarray(r["item_id__embedding_idx"], float),
                  "category": np.asarray(r["category_id"], float)}
        for k in range(5): series[f"f{k + 1}"] = F[:, k]
        for n in names:
            v = series[n]
            if v.std() > 0:
                corr[n].append(np.corrcoef(rk(v), idx)[0, 1])
        end = m - 1 - np.arange(m)
        for e in range(10):
            s = end == e; ctr_end[e] += y[s].sum(); n_end[e] += s.sum(); pos_end[e] += pos[s].sum()
            frank_end[e] += (rk(F[:, :]) if False else np.stack([rk(F[:, k]) / (m - 1) for k in range(5)], 1)[s]).sum(0)
        dec = np.minimum((np.arange(m) / m * 10).astype(int), 9)
        for d in range(10):
            s = dec == d; ctr_dec[d] += y[s].sum(); n_dec[d] += s.sum()
        if shown < a.show and 60 <= m <= 120:
            shown += 1
            print(f"\n--- feed {r['feed_id']}  m={m}  positives at idx {np.flatnonzero(y).tolist()}")
            print(" idx   pos y   f1        f2        f3        f4        f5     cat")
            for i in list(range(8)) + list(range(m - 14, m)):
                print(f" {i:3d} {int(pos[i]):5d} {int(y[i])} " + " ".join(f"{F[i, k]:9.3f}" for k in range(5)) + f" {r['category_id'][i]:5d}")
    print("\nmean per-feed Spearman(rank X, index):")
    for n in names:
        print(f"   {n:9s} {np.mean(corr[n]):+.3f}")
    print("\nby distance from the end (0 = last row):  rows   CTR    mean pos   mean f-rank (f1..f5)")
    for e in range(10):
        print(f"   {e}   {int(n_end[e]):7d}  {ctr_end[e] / max(n_end[e], 1):.4f}  {pos_end[e] / max(n_end[e], 1):7.1f}   " + " ".join(f"{v:.2f}" for v in frank_end[e] / max(n_end[e], 1)))
    print("\nCTR by relative index decile (0 = start of the list, 9 = end):  " + " ".join(f"{ctr_dec[d] / max(n_dec[d], 1):.4f}" for d in range(10)))


if __name__ == "__main__":
    main()
