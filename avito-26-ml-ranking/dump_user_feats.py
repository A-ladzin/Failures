#!/usr/bin/env python3
"""User-level history from TRAIN labels for val/test candidates (to measure the incremental value of user_id).

  python dump_user_feats.py --data D --output user_feats    # writes user_feats_val.parquet / user_feats_test.parquet

Per candidate (feed_id, item_id): counts over the user's feeds in train (train precedes val/test in time):
  u_n_feeds   number of the user's train feeds
  u_cat_cand  / u_cat_pos   times a candidate of this category was shown / was a positive in the user's train feeds
  u_item_cand / u_item_pos  the same for this exact item (shown before and not clicked = negative evidence)
Only train rows of users that occur in val/test are kept, so memory stays small. No val/test labels are used.
"""
from __future__ import annotations
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
import pyarrow.parquet as pq


def batches(parts, cols):
    for p in parts:
        for rb in pq.ParquetFile(p).iter_batches(batch_size=4096, columns=cols):
            yield rb


def flat_rows(rb, cols_list, users_keep=None):
    u = np.asarray(rb.column(0).to_numpy(zero_copy_only=False), dtype=np.int64)
    feed = None
    lens = np.asarray(rb.column(1).value_lengths().to_numpy(zero_copy_only=False), dtype=np.int64)
    d = {"user": np.repeat(u, lens)}
    for i, c in enumerate(cols_list, start=1):
        d[c] = np.asarray(rb.column(i).flatten().to_numpy(zero_copy_only=False))
    return d, u, lens


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=Path, required=True)
    ap.add_argument("--output", type=str, default="user_feats")
    ap.add_argument("--max-parts", type=int, default=0)
    a = ap.parse_args()
    root = a.data.expanduser().resolve()
    def parts(split):
        p = sorted((root / split / "impressions").glob("part-*.parquet"))
        return p[:a.max_parts] if a.max_parts else p
    # 1) val/test candidate rows
    cand = {}
    for split in ("val", "test"):
        rows = []
        for rb in batches(parts(split), ["user_id", "category_id", "item_id", "feed_id"]):
            d, u, lens = flat_rows(rb, ["category_id", "item_id"])
            d["feed_id"] = np.repeat(np.asarray(rb.column(3).to_numpy(zero_copy_only=False), dtype=np.int64), lens)
            rows.append(pd.DataFrame(d))
        cand[split] = pd.concat(rows, ignore_index=True).rename(columns={"category_id": "cat", "item_id": "item"})
    users = np.unique(np.concatenate([cand["val"].user.to_numpy(), cand["test"].user.to_numpy()]))
    print(f"val {len(cand['val']):,} rows, test {len(cand['test']):,} rows, {len(users):,} users", flush=True)
    # 2) train rows of those users only
    kept, nfeeds = [], []
    for rb in batches(parts("train"), ["user_id", "category_id", "item_id", "target"]):
        d, u, lens = flat_rows(rb, ["category_id", "item_id", "target"])
        m = np.isin(d["user"], users)
        if m.any():
            kept.append(pd.DataFrame({"user": d["user"][m], "cat": d["category_id"][m], "item": d["item_id"][m], "y": (d["target"][m] > 0).astype(np.int32)}))
        nfeeds.append(pd.Series(u[np.isin(u, users)]))
    tr = pd.concat(kept, ignore_index=True)
    nf = pd.concat(nfeeds).value_counts().rename("u_n_feeds")
    print(f"train rows of these users: {len(tr):,}", flush=True)
    gc = tr.groupby(["user", "cat"]).y.agg(u_cat_cand="size", u_cat_pos="sum").reset_index()
    gi = tr.groupby(["user", "item"]).y.agg(u_item_cand="size", u_item_pos="sum").reset_index()
    for split, df in cand.items():
        out = df.merge(gc, on=["user", "cat"], how="left").merge(gi, on=["user", "item"], how="left")
        out["u_n_feeds"] = out["user"].map(nf)
        for c in ("u_cat_cand", "u_cat_pos", "u_item_cand", "u_item_pos", "u_n_feeds"):
            out[c] = out[c].fillna(0).astype(np.int32)
        out = out.rename(columns={"item": "item_id"})[["feed_id", "item_id", "u_n_feeds", "u_cat_cand", "u_cat_pos", "u_item_cand", "u_item_pos"]]
        out.to_parquet(f"{a.output}_{split}.parquet", index=False, compression="zstd")
        print(f"saved {a.output}_{split}.parquet  rows {len(out):,}  with user history {(out.u_n_feeds > 0).mean():.3f}")


if __name__ == "__main__":
    main()
