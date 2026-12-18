#!/usr/bin/env python3
"""Replace the *oracle* by the trained stage models on val, on top of the reranker's own val scores.

  python eval_oracle_swap.py --data D --rerank runs/v10h/val_pred.parquet \
      --cat-val runs/cat/val.parquet --item-val runs/item/val.parquet

--rerank   parquet with feed_id,item_id,score,target (predict.py --split val, head score)
--cat-val  predict.py --head cat    --split val  (log P(category | feed,user) per candidate)
--item-val predict.py --head within --split val  (log P(item | category) per candidate)
Category ids are read from D/val/impressions (column category_id) unless the rerank file has `category_id`.

Reported (NDCG@30, mean over feeds), same definitions as the error analysis:
  base                         reranker alone
  oracle category (true)       s + 100*[candidate is in a positive category]          (reference upper bound, ~0.5375)
  oracle within (true)         category order by reranker mass, positives first inside their category (~0.6685)
  + trained category model     s + lam*cat_logp                         |  top-K categories by cat model get +big
  + trained within model       category mass(s) + mu*within_logp        |  s + mu*within_logp
  both                         s + lam*cat + mu*within
Every learned variant is shown for the whole grid and as a 2-fold cross-fit (parameters chosen on feeds with
feed_id%2==k, evaluated on the other half), with paired mean difference vs base and its standard error.
"""
from __future__ import annotations
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from ranking_metrics import ndcg_one


def read_cat(data: Path) -> pd.DataFrame:
    parts = sorted((data / "val" / "impressions").glob("part-*.parquet"))
    out = []
    for p in parts:
        t = pq.read_table(p, columns=["feed_id", "item_id", "category_id"]).to_pandas()
        t = t.explode(["item_id", "category_id"], ignore_index=True)       # one row per feed, list columns
        t["item_id"] = t["item_id"].astype("int64"); t["category_id"] = t["category_id"].astype("int64")
        out.append(t)
    return pd.concat(out, ignore_index=True)


def mass(s: np.ndarray, c: np.ndarray) -> np.ndarray:
    """per-candidate log-sum-exp of the reranker scores of its category"""
    u, inv = np.unique(c, return_inverse=True)
    mx = np.full(len(u), -np.inf); np.maximum.at(mx, inv, s)
    ex = np.zeros(len(u)); np.add.at(ex, inv, np.exp(s - mx[inv]))
    return (mx + np.log(ex))[inv]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=Path, required=True)
    ap.add_argument("--rerank", type=Path, required=True)
    ap.add_argument("--cat-val", type=Path, required=True)
    ap.add_argument("--item-val", type=Path, required=True)
    ap.add_argument("--lams", type=float, nargs="+", default=[0.25, 0.5, 1.0, 2.0, 4.0])
    ap.add_argument("--mus", type=float, nargs="+", default=[0.25, 0.5, 1.0, 2.0, 4.0])
    ap.add_argument("--topk", type=int, nargs="+", default=[1, 2, 3, 5])
    a = ap.parse_args()

    r = pd.read_parquet(a.rerank)
    tcol = "target" if "target" in r else "y"
    r["item_id"] = r["item_id"].astype("int64")
    d = r[["feed_id", "item_id", "score", tcol]].rename(columns={"score": "s", tcol: "y"})
    if "category_id" in r:
        d["c"] = r["category_id"].to_numpy()
    else:
        d = d.merge(read_cat(a.data.expanduser().resolve()).rename(columns={"category_id": "c"}), on=["feed_id", "item_id"], how="left", validate="many_to_one")
    cat = pd.read_parquet(a.cat_val)[["feed_id", "item_id", "score"]].rename(columns={"score": "cl"})
    cat["item_id"] = cat["item_id"].astype("int64")
    itm = pd.read_parquet(a.item_val)[["feed_id", "item_id", "score"]].rename(columns={"score": "wl"})
    itm["item_id"] = itm["item_id"].astype("int64")
    n0 = len(d)
    d = d.merge(cat, on=["feed_id", "item_id"], how="inner").merge(itm, on=["feed_id", "item_id"], how="inner")
    if len(d) != n0 or d["c"].isna().any():
        raise SystemExit(f"alignment problem: {n0} rerank rows, {len(d)} after merge, {int(d['c'].isna().sum())} without category")
    d = d.sort_values(["feed_id"], kind="stable").reset_index(drop=True)

    feeds = []
    for fid, g in d.groupby("feed_id", sort=True):
        feeds.append((fid, g["y"].to_numpy(float), g["s"].to_numpy(float), g["c"].to_numpy(), g["cl"].to_numpy(float), g["wl"].to_numpy(float)))
    F = len(feeds)
    fid_arr = np.asarray([f[0] for f in feeds])
    print(f"{F} feeds, {n0} rows")

    def run(fn):
        return np.asarray([ndcg_one(y, fn(s, c, cl, wl)) if y.any() else 0.0 for _, y, s, c, cl, wl in feeds])
    # NOTE: ndcg_one convention for feeds without positives is whatever the metric gives; the same call is used for all variants.
    def run_all(fn):
        return np.asarray([ndcg_one(y, fn(y, s, c, cl, wl)) for _, y, s, c, cl, wl in feeds])

    base = run_all(lambda y, s, c, cl, wl: s)

    def o_cat(y, s, c, cl, wl):
        return s + 100 * np.isin(c, np.unique(c[y > 0]))

    def o_within(y, s, c, cl, wl):
        s2 = s.copy()
        for k in np.unique(c[y > 0]):
            idx = np.flatnonzero(c == k)
            s2[idx[y[idx] > 0]] = s[idx].max() + 1e-3
        return s2
    res = {"base (reranker)": base,
           "ORACLE category (reference)": run_all(o_cat),
           "ORACLE within-category (reference)": run_all(o_within)}
    cfg = {}   # name -> per-feed array

    def add(name, fn):
        cfg[name] = run_all(fn)

    for l in a.lams:
        add(f"cat model: s + {l}*cat", lambda y, s, c, cl, wl, l=l: s + l * cl)
    for k in a.topk:
        def f(y, s, c, cl, wl, k=k):
            u, inv = np.unique(c, return_inverse=True)
            cv = np.zeros(len(u)); cv[inv] = cl      # cl is constant within a category
            top = np.argsort(-cv)[:k]
            return s + 100 * np.isin(np.arange(len(u)), top)[inv]
        add(f"cat model: top-{k} categories first", f)
    for m_ in a.mus:
        add(f"within model: mass(s) + {m_}*within", lambda y, s, c, cl, wl, m_=m_: mass(s, c) + m_ * wl)
        add(f"within model: s + {m_}*within", lambda y, s, c, cl, wl, m_=m_: s + m_ * wl)
    for l in a.lams:
        for m_ in a.mus:
            add(f"both: s + {l}*cat + {m_}*within", lambda y, s, c, cl, wl, l=l, m_=m_: s + l * cl + m_ * wl)

    def line(name, v):
        dd = v - base
        se = dd.std(ddof=1) / np.sqrt(len(dd))
        print(f"{name:46s} {v.mean():.4f}   vs base {dd.mean():+.4f} +- {se:.4f}")
    print("\n== references ==")
    for k, v in res.items():
        line(k, v)
    print("\n== trained stage models (whole val, grid - optimistic because parameters are picked on the same feeds) ==")
    for k, v in cfg.items():
        line(k, v)
    # 2-fold cross-fit of the model selection per family
    fams = {"cat model (lam / top-k)": [k for k in cfg if k.startswith("cat model")],
            "within model (mu / mass)": [k for k in cfg if k.startswith("within model")],
            "both (lam, mu)": [k for k in cfg if k.startswith("both")],
            "ALL configurations": list(cfg)}
    fold = fid_arr % 2
    print("\n== honest numbers: configuration chosen on one half of the feeds, evaluated on the other half ==")
    for fam, names in fams.items():
        out = np.zeros(F)
        chosen = []
        for k in (0, 1):
            tr, te = fold != k, fold == k
            best = max(names, key=lambda n: cfg[n][tr].mean())
            out[te] = cfg[best][te]; chosen.append(best)
        line(f"{fam}", out)
        print(f"      chosen: {chosen[0]}  |  {chosen[1]}")


if __name__ == "__main__":
    main()
