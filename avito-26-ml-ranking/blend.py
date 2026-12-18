#!/usr/bin/env python3
"""Blend several models by per-feed z-scored scores; weights are chosen on the val holdout.

  python blend.py --val nn_val_holdout.parquet gbdt/val_holdout_scores.parquet \
                  --test nn_test.parquet gbdt/test_scores.parquet --data D --output submission.parquet

--val files need feed_id,item_id,score,target over the SAME holdout feeds (feed_id %% 5 == 0);
--test files are sample_submission-aligned (feed_id,item_id,score) in the same model order.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from predict import build_submission, ndcg_from_frame


def zscore_per_feed(df: pd.DataFrame, col: str = "score") -> np.ndarray:
    g = df.groupby("feed_id", sort=False)[col]
    return ((df[col] - g.transform("mean")) / g.transform("std").replace(0, 1.0).fillna(1.0)).to_numpy(np.float64)


def align(frames: list[pd.DataFrame]) -> list[pd.DataFrame]:
    base = frames[0][["feed_id", "item_id"]].reset_index(drop=True)
    out = []
    for f in frames:
        m = base.merge(f, on=["feed_id", "item_id"], how="left", validate="one_to_one")
        if m["score"].isna().any():
            raise ValueError("score files do not cover the same (feed_id,item_id) pairs")
        out.append(m)
    return out


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--val", type=Path, nargs="+", required=True)
    p.add_argument("--test", type=Path, nargs="+")
    p.add_argument("--data", type=Path)
    p.add_argument("--output", type=Path, default=Path("submission_blend.parquet"))
    a = p.parse_args()
    val = align([pd.read_parquet(f) for f in a.val])
    target = val[0]["target"].to_numpy()
    Z = np.stack([zscore_per_feed(v) for v in val], axis=1)
    n = Z.shape[1]
    rng = np.random.default_rng(0)
    cands = [np.eye(n)[i] for i in range(n)]
    if n == 2:
        cands += [np.array([w, 1 - w]) for w in np.linspace(0.05, 0.95, 19)]
    else:
        cands += list(rng.dirichlet(np.ones(n), size=200))
        # cands = [[0.024,0.049,0.095,0.009,0.113,0.275,0.082,0.353]]
    # cands = [[0.474,0.279,0.247]]
    base = val[0][["feed_id", "item_id"]].copy(); base["target"] = target
    best_w, best = None, -1.0
    for w in cands:
        base["score"] = (Z @ w).astype(np.float32)
        nd, _ = ndcg_from_frame(base)
        print(f"weights={np.round(w, 3)} holdout NDCG@30={nd:.6f}")
        if nd > best:
            best, best_w = nd, w
    print(f"\nBest weights {np.round(best_w, 3)} -> holdout NDCG@30 {best:.6f}")
    if a.test:
        if not a.data:
            raise SystemExit("--data is required with --test")
        if len(a.test) != n:
            raise SystemExit("--test needs one file per --val file, same order")
        tst = align([pd.read_parquet(f) for f in a.test])
        Zt = np.stack([zscore_per_feed(t) for t in tst], axis=1)
        df = tst[0][["feed_id", "item_id"]].copy(); df["score"] = (Zt @ best_w).astype(np.float32)
        sub = build_submission(df, a.data.expanduser().resolve())
        a.output.parent.mkdir(parents=True, exist_ok=True)
        sub.to_parquet(a.output, index=False, compression="zstd")
        print(f"Saved {a.output}")


if __name__ == "__main__":
    main()
