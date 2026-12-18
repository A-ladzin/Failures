"""Plug trained stage heads (category / within-category) into validation.

A *head* is a per-candidate score table for val: parquet (feed_id,item_id,score) written by
`predict.py --head cat|within --split val`, or a checkpoint (.pt) that is scored once at start-up.
HeadStore aligns it to the candidates of each validation feed; `variants()` builds the score vectors that
replace the oracle by the trained head (see eval_oracle_swap.py for the offline version of the same thing).
"""
from __future__ import annotations
from pathlib import Path
import numpy as np
import pandas as pd


class HeadStore:
    def __init__(self, df: pd.DataFrame, name: str):
        df = df[["feed_id", "item_id", "score"]].copy()
        df["item_id"] = df["item_id"].astype("int64"); df["feed_id"] = df["feed_id"].astype("int64")
        df = df.sort_values("feed_id", kind="stable")
        f = df["feed_id"].to_numpy()
        u, idx = np.unique(f, return_index=True)
        bounds = np.append(idx, len(f))
        it, sc = df["item_id"].to_numpy(), df["score"].to_numpy(np.float64)
        self.name = name
        self.d = {int(k): (it[bounds[j]:bounds[j + 1]], sc[bounds[j]:bounds[j + 1]]) for j, k in enumerate(u)}

    @classmethod
    def from_parquet(cls, path: Path, name: str):
        return cls(pd.read_parquet(path), name)

    def get(self, feed_id: int, item_ids: np.ndarray) -> np.ndarray:
        if int(feed_id) not in self.d:
            raise KeyError(f"head '{self.name}' has no predictions for val feed {feed_id} (was it scored on the same val set?)")
        it, sc = self.d[int(feed_id)]
        q = np.asarray(item_ids, dtype=np.int64)
        if len(it) == len(q) and np.array_equal(it, q):
            return sc
        pos = {int(i): k for k, i in enumerate(it)}          # duplicated item ids inside one feed are not expected
        try:
            return sc[[pos[int(i)] for i in q]]
        except KeyError as e:
            raise KeyError(f"head '{self.name}': item {e} of feed {feed_id} is missing") from None


def mass(s: np.ndarray, c: np.ndarray) -> np.ndarray:
    """per-candidate log-sum-exp of the scores of its category (category-level probability mass)"""
    u, inv = np.unique(c, return_inverse=True)
    mx = np.full(len(u), -np.inf); np.maximum.at(mx, inv, s)
    ex = np.zeros(len(u)); np.add.at(ex, inv, np.exp(s - mx[inv]))
    return (mx + np.log(ex))[inv]


def oracle_category(y, s, c):
    return s + 100 * np.isin(c, np.unique(c[y > 0]))


def oracle_within(y, s, c):
    s2 = s.copy()
    for k in np.unique(c[y > 0]):
        idx = np.flatnonzero(c == k)
        s2[idx[y[idx] > 0]] = s[idx].max() + 1e-3
    return s2


def oracle_within_blocks(y, s, c):
    """COMPARABLE to a category head: whole categories are ordered as blocks (by the reranker's category mass), positives first inside the block.
    oracle_within() above interleaves items by their own scores, which no category-level head can reproduce, so it is NOT the right yardstick for a category head."""
    return mass(s, c) + 1e-3 * y


def variants(mode: str, y, s, c, cl, wl, lams, mus, topk, rr=None) -> dict[str, np.ndarray]:
    """mode joint: s = reranker score; cl / wl = trained heads (None if not plugged)
       mode cat  : the model under training IS the category head (cl); wl = trained within head plugged in
       mode item : the model under training IS the within head (wl); cl = trained category head plugged in"""
    out: dict[str, np.ndarray] = {}
    if mode == "joint":
        out["ref: oracle category"] = oracle_category(y, s, c)
        out["ref: oracle within"] = oracle_within(y, s, c)
        out["ref: oracle within (blocks)"] = oracle_within_blocks(y, s, c)
        if cl is not None:
            for l in lams:
                out[f"s+{l}*cat"] = s + l * cl
            u, inv = np.unique(c, return_inverse=True)
            cv = np.zeros(len(u)); cv[inv] = cl
            for k in topk:
                out[f"top{k}cats first"] = s + 100 * np.isin(np.arange(len(u)), np.argsort(-cv)[:k])[inv]
        if wl is not None:
            for m in mus:
                out[f"mass(s)+{m}*within"] = mass(s, c) + m * wl
        if cl is not None and wl is not None:
            for l in lams:
                for m in mus:
                    out[f"s+{l}*cat+{m}*within"] = s + l * cl + m * wl
    elif mode in ("cat", "item") and rr is not None:
        # the head under training (s) is added on top of the RERANKER scores rr (the real use case)
        out["rerank alone"] = rr
        out["ref: rerank + oracle category"] = oracle_category(y, rr, c)
        out["ref: rerank + oracle within"] = oracle_within(y, rr, c)
        out["ref: rerank + oracle within (blocks) <- compare the cat head with THIS"] = oracle_within_blocks(y, rr, c)
        if mode == "cat":
            for l in lams:
                out[f"rerank+{l}*cat(model)"] = rr + l * s
            u, inv = np.unique(c, return_inverse=True)
            cv = np.zeros(len(u)); cv[inv] = s
            for k in topk:
                out[f"rerank, top{k} cats(model) first"] = rr + 100 * np.isin(np.arange(len(u)), np.argsort(-cv)[:k])[inv]
        else:
            for m in mus:
                out[f"mass(rerank)+{m}*within(model)"] = mass(rr, c) + m * s
                out[f"rerank+{m}*within(model)"] = rr + m * s
    elif mode == "cat" and wl is not None:
        out["own head alone (no oracle)"] = s
        for m in mus:
            out[f"cat(model)+{m}*within(head)"] = s + m * wl      # s = the model's own log P(category)
    elif mode == "item" and cl is not None:
        out["own head alone (no oracle)"] = s
        for l in lams:
            out[f"{l}*cat(head)+within(model)"] = l * cl + s      # s = the model's own log P(item | category)
    return out
