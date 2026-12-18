#!/usr/bin/env python3
"""Second-stage ranker trained ONLY on val, cross-fitted, using the phase-1 neural score as a feature.

Why: the neural model is trained on 3.1M position-biased train feeds and never sees val labels, so its val scores
are honest out-of-sample scores. val (14k feeds, same random-order distribution as test) is too small to retrain a
big network, but it is plenty for a small, strongly regularised GBDT that learns *how to correct* the network on the
test distribution (e.g. features whose sign flips between train and val, like f4).

Pipeline (K-fold over val feeds by feed_id % K, nothing is ever scored by a model that saw its labels):
  for each fold k: train on K-2 folds, early-stop on 1 inner fold, predict fold k (OOF) and test.
  OOF NDCG over ALL val feeds (SE ~0.0025 instead of ~0.0055 for a single 20% holdout) is the honest estimate;
  the test prediction is the mean of the K fold models.

  python predict.py --data D --checkpoint runs/v6/model_best.pt --split val  --output runs/v6/val_full.parquet
  python predict.py --data D --checkpoint runs/v6/model_best.pt --split test --output runs/v6/test_nn.parquet
  python stack_gbdt.py --data D --output runs/stack --nn-val runs/v6/val_full.parquet --nn-test runs/v6/test_nn.parquet
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from predict import build_submission, ndcg_from_frame
from ranking_data import NUMERIC_FEATURE_NAMES, load_or_compute_category_stats
from train_gbdt import collect

NN_FEATURES = ["nn_score", "nn_score_z", "nn_score_rank", "nn_score_gap_to_max"]


def add_nn_features(X: np.ndarray, fid: np.ndarray, iid: np.ndarray, nn_path: Path) -> np.ndarray:
    keys = pd.DataFrame({"feed_id": fid, "item_id": iid})
    nn = pd.read_parquet(nn_path)[["feed_id", "item_id", "score"]]
    m = keys.merge(nn, on=["feed_id", "item_id"], how="left", validate="one_to_one")
    if m["score"].isna().any():
        raise ValueError(f"{nn_path}: {int(m['score'].isna().sum()):,} (feed_id,item_id) pairs have no NN score")
    g = m.groupby("feed_id", sort=False)["score"]
    z = ((m["score"] - g.transform("mean")) / g.transform("std").replace(0, 1.0).fillna(1.0)).to_numpy(np.float32)
    rank = g.rank(pct=True).to_numpy(np.float32)
    gap = (m["score"] - g.transform("max")).to_numpy(np.float32)
    return np.concatenate([X, np.stack([m["score"].to_numpy(np.float32), z, rank, gap], axis=1)], axis=1)


def main() -> None:
    import lightgbm as lgb
    p = argparse.ArgumentParser()
    p.add_argument("--data", type=Path, required=True)
    p.add_argument("--output", type=Path, default=Path("runs/stack"))
    p.add_argument("--nn-val", type=Path, required=True, help="phase-1 NN scores on the FULL val (predict.py --split val)")
    p.add_argument("--nn-test", type=Path, required=True, help="same NN's scores on test (predict.py --split test)")
    p.add_argument("--category-stats", type=Path, default=None, help="category_target_stats.json of the NN run (recommended)")
    p.add_argument("--item-stats", type=str, default=None, help="PREFIX of build_item_stats.py output (must match the NN run)")
    p.add_argument("--hist-stats", type=str, default=None, help="PREFIX of build_hist_stats.py output (must match the NN run)")
    p.add_argument("--feature-cache", type=Path, default=None, help="DIR of the exact numeric-feature cache (see feature_cache.py)")
    p.add_argument("--cache-workers", type=int, default=8)
    p.add_argument("--folds", type=int, default=5)
    p.add_argument("--rounds", type=int, default=1500)
    p.add_argument("--lr", type=float, default=0.03)
    p.add_argument("--leaves", type=int, default=15)
    p.add_argument("--min-data-in-leaf", type=int, default=300)
    p.add_argument("--l2", type=float, default=50.0)
    p.add_argument("--no-raw-features", action="store_true", help="use only the NN score features (strongest regularisation)")
    p.add_argument("--num-threads", type=int, default=8)
    p.add_argument("--num-workers", type=int, default=4)
    a = p.parse_args()
    data_root = a.data.expanduser().resolve()
    a.output.mkdir(parents=True, exist_ok=True)
    stats = load_or_compute_category_stats(data_root, a.category_stats or (a.output / "category_target_stats.json"))
    K = a.folds

    Xv, yv, gv, fv, iv = collect(data_root, "val", True, stats, max_feeds=0, fold_mod=0, fold_keep=None,
                                 num_workers=a.num_workers, shuffle=False, item_stats=a.item_stats, hist_stats=a.hist_stats,
                                 feature_cache=a.feature_cache, cache_workers=a.cache_workers)
    Xt, _, gt, ft, it = collect(data_root, "test", False, stats, max_feeds=0, fold_mod=0, fold_keep=None,
                                num_workers=a.num_workers, shuffle=False, item_stats=a.item_stats, hist_stats=a.hist_stats,
                                 feature_cache=a.feature_cache, cache_workers=a.cache_workers)
    Xv = add_nn_features(Xv, fv, iv, a.nn_val)
    Xt = add_nn_features(Xt, ft, it, a.nn_test)
    names = list(NUMERIC_FEATURE_NAMES) + NN_FEATURES
    if a.no_raw_features:
        cols = [names.index(n) for n in NN_FEATURES]
        Xv, Xt, names = Xv[:, cols], Xt[:, cols], NN_FEATURES
    print(f"val rows={len(yv):,} feeds={len(gv):,} features={Xv.shape[1]}", flush=True)

    # row ranges of each feed and its fold
    starts = np.concatenate([[0], np.cumsum(gv)[:-1]])
    feed_of_row = np.repeat(np.arange(len(gv)), gv)
    feed_ids = fv[starts]
    fold_of_feed = (feed_ids % K).astype(int)
    row_fold = fold_of_feed[feed_of_row]

    def subset(feed_mask: np.ndarray):
        rows = feed_mask[feed_of_row]
        return Xv[rows], yv[rows], gv[feed_mask]

    params = dict(objective="lambdarank", metric="ndcg", ndcg_eval_at=[30], lambdarank_truncation_level=30,
                  learning_rate=a.lr, num_leaves=a.leaves, min_data_in_leaf=a.min_data_in_leaf, feature_fraction=0.7,
                  bagging_fraction=0.8, bagging_freq=1, lambda_l2=a.l2, num_threads=a.num_threads, verbose=-1, seed=2026)
    oof = np.zeros(len(yv), dtype=np.float32)
    test_scores = np.zeros(len(Xt), dtype=np.float64)
    test_starts = np.concatenate([[0], np.cumsum(gt)[:-1]])
    importance = np.zeros(len(names))
    best_its = []
    for k in range(K):
        inner = (k + 1) % K
        tr_mask = (fold_of_feed != k) & (fold_of_feed != inner)
        Xtr, ytr, gtr = subset(tr_mask)
        Xin, yin, gin = subset(fold_of_feed == inner)
        dtr = lgb.Dataset(Xtr, ytr, group=gtr, feature_name=names)
        din = lgb.Dataset(Xin, yin, group=gin, reference=dtr)
        booster = lgb.train(params, dtr, num_boost_round=a.rounds, valid_sets=[din],
                            callbacks=[lgb.early_stopping(100, verbose=False)])
        bi = booster.best_iteration or a.rounds
        best_its.append(int(bi))
        te_rows = row_fold == k
        oof[te_rows] = booster.predict(Xv[te_rows], num_iteration=bi)
        ts = booster.predict(Xt, num_iteration=bi)
        # per-feed z-score of each fold model's test scores before averaging
        for s_, n_ in zip(test_starts, gt):
            seg = ts[s_:s_ + n_]
            test_scores[s_:s_ + n_] += (seg - seg.mean()) / max(float(seg.std()), 1e-6)
        importance += booster.feature_importance("gain")
        print(f"fold {k}: best_iteration={bi}", flush=True)
    test_scores /= K

    oof_df = pd.DataFrame({"feed_id": fv, "item_id": iv, "score": oof, "target": yv.astype(np.int8)})
    nn_val = pd.read_parquet(a.nn_val)[["feed_id", "item_id", "score"]].rename(columns={"score": "nn"})
    nn_df = oof_df[["feed_id", "item_id", "target"]].merge(nn_val, on=["feed_id", "item_id"]).rename(columns={"nn": "score"})
    nd_nn, rep_nn = ndcg_from_frame(nn_df)
    nd_st, rep_st = ndcg_from_frame(oof_df)
    # paired per-feed difference gives a proper standard error
    def per_feed(df):
        from ranking_metrics import ndcg_one
        return np.asarray([ndcg_one(g_["target"].to_numpy(), g_["score"].to_numpy()) for _, g_ in df.groupby("feed_id", sort=True)])
    diff = per_feed(oof_df) - per_feed(nn_df)
    se = float(diff.std(ddof=1) / np.sqrt(len(diff)))
    print(f"\nNN only (phase 1) val NDCG@30 : {nd_nn:.5f}")
    print(f"Stack OOF val NDCG@30         : {nd_st:.5f}   (uplift {nd_st - nd_nn:+.5f} +- {se:.5f} paired SE)")
    for r_nn, r_st in zip(rep_nn, rep_st):
        print(f"  len {r_nn['bin']:>8}: feeds={r_nn['feeds']:5d} nn={r_nn['ndcg']:.4f} stack={r_st['ndcg']:.4f} random={r_nn['random']:.4f}")
    imp = pd.Series(importance, index=names).sort_values(ascending=False)
    imp.to_csv(a.output / "feature_importance_gain.csv")
    print("Top features:\n" + imp.head(12).round(0).to_string())
    oof_df.to_parquet(a.output / "val_oof_scores.parquet", index=False)
    sub = build_submission(pd.DataFrame({"feed_id": ft, "item_id": it, "score": test_scores.astype(np.float32)}), data_root)
    sub.to_parquet(a.output / "test_scores.parquet", index=False, compression="zstd")
    (a.output / "report.json").write_text(json.dumps({"nn_only": nd_nn, "stack_oof": nd_st, "paired_se": se,
                                                      "best_iterations": best_its}, indent=2))
    print(f"Saved {a.output / 'test_scores.parquet'}")


if __name__ == "__main__":
    main()
