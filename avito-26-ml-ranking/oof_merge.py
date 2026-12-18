#!/usr/bin/env python3
"""Merge the folds written by `train_transformer.py --oof-folds K`.

  python oof_merge.py --run runs/oof1 --folds 5 --data D --out runs/oof1/merged

Writes OUT/oof_train.parquet and OUT/oof_val.parquet (every labelled feed exactly once, scored by a model that never saw
its user), OUT/test_scores.parquet (per-feed z-scores averaged over the fold models), OUT/submission.parquet (if --data has
sample_submission.parquet) and OUT/report.json. No torch needed.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

KEYS = ["feed_id", "item_id"]


def merge_split(run: Path, folds: list[int], split: str, out_path: Path) -> dict:
    """Concatenate fold files of one split (streaming), verify that no feed appears in two folds."""
    files = [run / f"fold{k}" / f"oof_{split}.parquet" for k in folds]
    missing = [str(f) for f in files if not f.is_file()]
    if missing:
        return {"skipped": f"missing in {len(missing)} fold(s)"}
    writer, rows, seen, per_fold = None, 0, [], []
    for f in files:
        pf = pq.ParquetFile(f)
        feeds_here = []
        for batch in pf.iter_batches(batch_size=1 << 20):
            tbl = batch
            if writer is None:
                writer = pq.ParquetWriter(out_path, pf.schema_arrow, compression="zstd")
            writer.write_batch(tbl)
            feeds_here.append(np.unique(np.asarray(tbl.column("feed_id").to_numpy())))
            rows += tbl.num_rows
        u = np.unique(np.concatenate(feeds_here)) if feeds_here else np.zeros(0, np.int64)
        seen.append(u); per_fold.append(int(u.size))
    if writer is not None:
        writer.close()
    allf = np.concatenate(seen) if seen else np.zeros(0)
    if np.unique(allf).size != allf.size:
        raise RuntimeError(f"{split}: some feeds are present in more than one fold")
    return {"rows": rows, "feeds": int(allf.size), "feeds_per_fold": per_fold, "path": str(out_path)}


def exact_ndcg(done: list[dict], split: str) -> dict:
    parts = [d.get(f"oof_{split}") for d in done]
    parts = [p for p in parts if p and p.get("feeds")]
    if not parts:
        return {}
    feeds = sum(p["feeds"] for p in parts)
    out = {"feeds": feeds, "ndcg_at_30": sum(p["ndcg_sum"] for p in parts) / feeds,
           "per_fold": [round(p["ndcg"], 5) for p in parts]}
    if all("ndcg_last_sum" in p for p in parts):
        fl = sum(p["feeds_last"] for p in parts)
        if fl:
            out.update(feeds_last=fl, ndcg_at_30_newest_feed_per_user=sum(p["ndcg_last_sum"] for p in parts) / fl)
    return out


def average_test(run: Path, folds: list[int]) -> pd.DataFrame | None:
    files = [run / f"fold{k}" / "test_scores.parquet" for k in folds]
    if not all(f.is_file() for f in files):
        return None
    acc, ref = None, None
    for f in files:
        d = pd.read_parquet(f).sort_values(KEYS, kind="stable").reset_index(drop=True)
        g = d.groupby("feed_id", sort=False)["score"]
        z = ((d["score"] - g.transform("mean")) / g.transform("std").fillna(1.0).clip(lower=1e-6)).to_numpy(np.float64)
        if acc is None:
            acc, ref = z, d[KEYS]
        else:
            if not ref.equals(d[KEYS]):
                raise RuntimeError(f"{f}: candidate set differs from fold 0")
            acc += z
    out = ref.copy()
    out["score"] = (acc / len(files)).astype(np.float32)
    return out


def epoch_table(run: Path, folds: list[int], out: Path) -> dict:
    """Concatenate the per-fold epoch_metrics.csv and print mean/std across folds per epoch (to choose --epochs)."""
    frames = []
    for k in folds:
        f = run / f"fold{k}" / "epoch_metrics.csv"
        if f.is_file():
            frames.append(pd.read_csv(f))
    if not frames:
        return {}
    df = pd.concat(frames, ignore_index=True)
    df.to_csv(out / "epoch_metrics.csv", index=False)
    cols = [c for c in ("train_loss", "val_last_ndcg", "val_all_ndcg", "oof_ndcg") if c in df.columns]
    agg = df.groupby("epoch")[cols].agg(["mean", "std", "count"])
    print("\nper-epoch metrics across folds (mean +- std over folds; NaN = monitor did not run):")
    print("epoch " + " ".join(f"{c:>26}" for c in cols))
    summary: dict = {}
    for e, r in agg.iterrows():
        print(f"{int(e):>5} " + " ".join(
            (f"{r[(c, 'mean')]:>14.5f} +- {r[(c, 'std') if pd.notna(r[(c, 'std')]) else (c, 'mean')]:<7.5f}" if pd.notna(r[(c, "mean")]) else f"{'':>26}") for c in cols))
    for c in ("val_last_ndcg", "val_all_ndcg", "oof_ndcg"):
        if c in cols and agg[(c, "mean")].notna().any():
            e = int(agg[(c, "mean")].idxmax())
            summary[f"best_epoch_by_{c}"] = {"epoch": e, "mean": float(agg[(c, "mean")].max())}
            print(f"best epoch by mean {c}: {e} ({agg[(c, 'mean')].max():.5f})")
    w = None
    try:
        from oof_tracking import make_summary_writer
        w = make_summary_writer(out / "tb_summary")
    except Exception:
        pass
    if w is not None:
        for e, r in agg.iterrows():
            for c in cols:
                if pd.notna(r[(c, "mean")]):
                    w.add_scalar(f"cross_fold_mean/{c}", float(r[(c, "mean")]), int(e))
        w.close()
    return summary


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--run", type=Path, required=True, help="OUTPUT of train_transformer.py --oof-folds")
    p.add_argument("--folds", type=int, default=0, help="K (default: all fold*/ directories)")
    p.add_argument("--data", type=Path, default=None, help="competition root, for sample_submission.parquet")
    p.add_argument("--out", type=Path, default=None)
    a = p.parse_args()
    run = a.run.expanduser().resolve()
    out = (a.out or run / "merged").expanduser().resolve()
    out.mkdir(parents=True, exist_ok=True)
    folds = list(range(a.folds)) if a.folds else sorted(int(d.name[4:]) for d in run.glob("fold*") if d.is_dir() and d.name[4:].isdigit())
    done = []
    for k in folds:
        f = run / f"fold{k}" / "DONE.json"
        if not f.is_file():
            raise SystemExit(f"fold {k} is not finished ({f} missing)")
        done.append(json.loads(f.read_text(encoding="utf-8")))
    report: dict = {"folds": folds}
    for split in ("train", "val"):
        info = merge_split(run, folds, split, out / f"oof_{split}.parquet")
        nd = exact_ndcg(done, split)
        report[f"oof_{split}"] = {**info, **nd}
        if nd:
            line = f"OOF {split}: NDCG@30 = {nd['ndcg_at_30']:.5f} over {nd['feeds']:,} feeds (folds: {nd['per_fold']})"
            if "ndcg_at_30_newest_feed_per_user" in nd:
                line += f"; newest feed per user: {nd['ndcg_at_30_newest_feed_per_user']:.5f} over {nd['feeds_last']:,} feeds"
            print(line)
        elif "skipped" in info:
            print(f"OOF {split}: {info['skipped']}")
    report["epochs"] = epoch_table(run, folds, out)
    report["best_per_fold"] = {k: d.get("best") for k, d in zip(folds, done)}
    report["final_checkpoint"] = sorted({str(d.get("final_checkpoint", "last")) for d in done})
    test = average_test(run, folds)
    if test is None:
        print("test: no per-fold test scores (run was started with --oof-no-test or the test caches were missing)")
    else:
        test.to_parquet(out / "test_scores.parquet", index=False, compression="zstd")
        report["test"] = {"rows": int(len(test)), "feeds": int(test["feed_id"].nunique())}
        print(f"test: z-averaged {len(folds)} fold models -> {out / 'test_scores.parquet'}")
        if a.data is not None and (a.data / "sample_submission.parquet").is_file():
            sample = pd.read_parquet(a.data / "sample_submission.parquet")[KEYS]
            sub = sample.merge(test, on=KEYS, how="left", validate="one_to_one")
            if sub["score"].isna().any() or not np.isfinite(sub["score"]).all() or len(test) != len(sample):
                raise SystemExit("test scores do not match sample_submission (missing/extra pairs or non-finite scores)")
            sub.astype({"feed_id": "int32", "item_id": "int32", "score": "float32"}).to_parquet(
                out / "submission.parquet", index=False, compression="zstd")
            print(f"submission: {out / 'submission.parquet'}")
    (out / "report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"report: {out / 'report.json'}")


if __name__ == "__main__":
    main()
