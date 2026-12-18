#!/usr/bin/env python3
"""Which numeric features of the reranker WORK and which only OVERFIT.

  python diagnose_features.py --data D --checkpoint runs/v6/model_best.pt --output-dir runs/v6/diag \
      --feature-cache fc --sample-mod 10

One pass over a feed sample of train, val and test (test: features only). For every FEATURE FAMILY (a raw feature together
with its `_feed_z` / `_feed_rank` companions, permuted jointly) and for every drop group / expert group it measures

  1. permutation importance WITHIN each feed (values shuffled among the feed's candidates, same permutation for all columns
     of the family): drop of NDCG@30 of the trained model, on TRAIN feeds (in-sample) and on VAL feeds (out-of-sample),
     paired over feeds with standard errors and per time block;
  2. univariate within-feed effect size d = (mean positives - mean negatives) / feed std, on train and val, per time block,
     plus the NDCG@30 of ranking by the raw feature alone (sign chosen on train, judged on val);
  3. covariate shift of the raw feature between train and val / test (PSI and a one-feature adversarial AUC).

Verdicts per family (thresholds: --z, --keep-ratio, --min-drop):
  WORKS     val drop > z*SE and val drop >= keep_ratio * train drop        (the model uses it and it generalises)
  OVERFIT   train drop > z*SE but val drop < keep_ratio * train drop       (used in-sample, not out-of-sample)
  HARMFUL   val drop < -z*SE                                               (removing / shuffling it IMPROVES val)
  MARGINAL  val drop in (1, z)*SE, positive
  UNUSED    nothing measurable on either split
plus flags: SHIFT (raw feature drifts train->test / val), SIGNFLIP (univariate sign differs train vs val),
UNSTABLE (permutation drop changes sign between time blocks).

Outputs (in --output-dir): families.csv, features.csv, groups.csv, report.md, raw_<split>.npz. Cost is one model forward per
family and batch: use --sample-mod / --max-feeds / --families to bound it.
"""
from __future__ import annotations

import argparse
import fnmatch
import math
import re
import time
from pathlib import Path
from typing import Callable, Sequence

import numpy as np
import pandas as pd
import torch

from ranking_metrics import random_expected_ndcg

K_NDCG = 30
_COMPANION = re.compile(r"_feed_(?:z|rank)$")


# --------------------------------------------------------------------------------------------------------------------
# helpers (pure, unit tested)
# --------------------------------------------------------------------------------------------------------------------
def family_of(name: str) -> str:
    return _COMPANION.sub("", name)


def build_families(names: Sequence[str], dropped: Sequence[int] = ()) -> dict[str, list[int]]:
    """family -> column indices (raw feature + its feed_z/feed_rank companions); fully neutralised families are skipped."""
    drop = set(int(i) for i in dropped)
    fam: dict[str, list[int]] = {}
    for i, n in enumerate(names):
        fam.setdefault(family_of(n), []).append(i)
    return {f: c for f, c in fam.items() if any(i not in drop for i in c)}


def ndcg_batch(scores: torch.Tensor, targets: torch.Tensor, mask: torch.Tensor, k: int = K_NDCG) -> torch.Tensor:
    """NDCG@k per row, identical to ranking_metrics.ndcg_one (ties: negatives first; feeds without positives -> 1.0).
    scores/targets/mask: (N, M)."""
    s = scores.float().masked_fill(~mask, float("-inf"))
    y = (targets > 0.5) & mask
    o1 = torch.argsort(y.to(torch.int8), dim=1, stable=True)            # negatives before positives
    o2 = torch.argsort(-s.gather(1, o1), dim=1, stable=True)            # score descending, ties keep that order
    order = o1.gather(1, o2)
    kk = min(k, scores.shape[1])
    disc = 1.0 / torch.log2(torch.arange(2, 2 + kk, device=scores.device, dtype=torch.float64))
    hit = y.gather(1, order[:, :kk]).to(torch.float64)
    dcg = (hit * disc).sum(1)
    pos = y.sum(1).clamp(max=k)
    cum = torch.cat([torch.zeros(1, dtype=torch.float64, device=scores.device), torch.cumsum(disc, 0)])
    idcg = cum[pos.clamp(max=kk)]
    return torch.where(y.any(1), dcg / idcg.clamp_min(1e-12), torch.ones_like(dcg)).float()


def within_feed_permutation(mask: torch.Tensor, gen: torch.Generator | None = None) -> torch.Tensor:
    """(B, M) index tensor: a random permutation of every feed's valid positions among themselves, padding fixed."""
    b, m = mask.shape
    dev = mask.device
    r = torch.rand(b, m, generator=gen, device=dev)
    ar = torch.arange(m, device=dev)
    rand_order = torch.argsort(torch.where(mask, r, 2.0 + ar.float() / m), dim=1)   # valid candidates first, random order
    pos_sorted = torch.argsort((~mask).to(torch.int8), dim=1, stable=True)         # valid positions first, index order
    n = mask.sum(1, keepdim=True)
    src = torch.where(ar.unsqueeze(0) < n, rand_order, pos_sorted)
    perm = ar.unsqueeze(0).repeat(b, 1)
    perm.scatter_(1, pos_sorted, src)
    return perm


def permute_columns(numeric: torch.Tensor, cols: Sequence[int], perm: torch.Tensor) -> torch.Tensor:
    out = numeric.clone()
    rows = torch.arange(numeric.shape[0], device=numeric.device).unsqueeze(1)
    out[..., list(cols)] = numeric[rows, perm][..., list(cols)]
    return out


def within_feed_effect(x: torch.Tensor, y: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """(B, F) standardised mean difference positives - negatives inside every feed; NaN for feeds without both classes
    and for constant columns."""
    pos = ((y > 0.5) & mask).unsqueeze(-1)
    neg = (mask.unsqueeze(-1) & ~pos)
    m3 = mask.unsqueeze(-1)
    n_all = m3.sum(1).clamp_min(1)
    mean_all = (x * m3).sum(1) / n_all
    var = (((x - mean_all.unsqueeze(1)) ** 2) * m3).sum(1) / n_all
    n_pos, n_neg = pos.sum(1), neg.sum(1)
    mp = (x * pos).sum(1) / n_pos.clamp_min(1)
    mn = (x * neg).sum(1) / n_neg.clamp_min(1)
    d = (mp - mn) / var.clamp_min(1e-12).sqrt()
    bad = (n_pos == 0) | (n_neg == 0) | (var < 1e-10)
    return d.masked_fill(bad, float("nan"))


def feature_ndcg(x: torch.Tensor, y: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """(B, F, 2): NDCG@30 of ranking a feed by +feature / -feature."""
    b, m, f = x.shape
    xs = x.permute(0, 2, 1).reshape(b * f, m)
    yy = y.repeat_interleave(f, 0)
    mm = mask.repeat_interleave(f, 0)
    plus = ndcg_batch(xs, yy, mm).view(b, f)
    minus = ndcg_batch(-xs, yy, mm).view(b, f)
    return torch.stack([plus, minus], dim=-1)


def psi(ref: np.ndarray, other: np.ndarray, bins: int = 10) -> float:
    ref, other = ref[np.isfinite(ref)], other[np.isfinite(other)]
    if ref.size < 20 or other.size < 20:
        return float("nan")
    edges = np.unique(np.quantile(ref, np.linspace(0, 1, bins + 1)[1:-1]))
    p = np.bincount(np.searchsorted(edges, ref, side="right"), minlength=len(edges) + 1) / ref.size
    q = np.bincount(np.searchsorted(edges, other, side="right"), minlength=len(edges) + 1) / other.size
    p, q = np.clip(p, 1e-4, None), np.clip(q, 1e-4, None)
    return float(((q - p) * np.log(q / p)).sum())


def shift_auc(a: np.ndarray, b: np.ndarray) -> float:
    """|2*AUC-1| of the single feature separating sample a from sample b (0 = identical, 1 = fully separable)."""
    a, b = a[np.isfinite(a)], b[np.isfinite(b)]
    if a.size < 20 or b.size < 20:
        return float("nan")
    ranks = pd.Series(np.concatenate([a, b])).rank(method="average").to_numpy()
    u = ranks[:a.size].sum() - a.size * (a.size + 1) / 2.0
    return float(abs(2.0 * u / (a.size * b.size) - 1.0))


def paired_stats(delta: np.ndarray) -> tuple[float, float]:
    """mean and standard error of per-feed paired differences."""
    delta = np.asarray(delta, dtype=np.float64)
    delta = delta[np.isfinite(delta)]
    if delta.size < 2:
        return float("nan"), float("nan")
    return float(delta.mean()), float(delta.std(ddof=1) / math.sqrt(delta.size))


def verdict(tr_drop: float, tr_se: float, va_drop: float, va_se: float, *, z: float = 2.0, keep_ratio: float = 0.35,
            min_drop: float = 1e-4) -> str:
    if not np.isfinite(va_drop) or not np.isfinite(va_se):
        return "NO_VAL"
    if va_drop < -z * va_se and va_drop < -min_drop:
        return "HARMFUL"
    tr_sig = np.isfinite(tr_drop) and tr_drop > z * tr_se and tr_drop > min_drop
    va_sig = va_drop > z * va_se and va_drop > min_drop
    if va_sig and (not tr_sig or va_drop >= keep_ratio * tr_drop):
        return "WORKS"
    if tr_sig and va_drop < keep_ratio * tr_drop:
        return "OVERFIT"
    if va_drop > va_se and va_drop > 0:
        return "MARGINAL"
    return "UNUSED"


def time_blocks(ts: np.ndarray, n_blocks: int) -> np.ndarray:
    """block index 0..n_blocks-1 by timestamp quantile (equal feed counts)."""
    if ts.size == 0:
        return ts.astype(np.int64)
    edges = np.quantile(ts, np.linspace(0, 1, n_blocks + 1)[1:-1])
    return np.searchsorted(edges, ts, side="right")


# --------------------------------------------------------------------------------------------------------------------
# accumulation over batches
# --------------------------------------------------------------------------------------------------------------------
class SplitAcc:
    """Per-split collector used as predict_frame's score_fn: scores normally, accumulates diagnostics on the side."""

    def __init__(self, split: str, n_features: int, groups: dict[str, list[int]], *, with_target: bool, permute: bool,
                 repeats: int = 1, seed: int = 0, sample_rows_per_feed: int = 8, max_sample_rows: int = 250_000,
                 numeric_key: str = "numeric", forward: Callable | None = None):
        self.split, self.f, self.groups = split, n_features, groups
        self.with_target, self.permute, self.repeats = with_target, permute, repeats
        self.rows_per_feed, self.max_rows = sample_rows_per_feed, max_sample_rows
        self.numeric_key = numeric_key
        self.forward = forward or (lambda model, batch: model(**batch))
        self.gen = torch.Generator()
        self.gen.manual_seed(seed)
        self.np_rng = np.random.default_rng(seed)
        self.feed_ids: list[np.ndarray] = []
        self.ts: list[np.ndarray] = []
        self.n_cand: list[np.ndarray] = []
        self.base: list[np.ndarray] = []
        self.rand: list[np.ndarray] = []
        self.perm: dict[str, list[np.ndarray]] = {g: [] for g in groups}
        self.d: list[np.ndarray] = []
        self.uni: list[np.ndarray] = []
        self.rows: list[np.ndarray] = []
        self._rows_n = 0

    @torch.no_grad()
    def __call__(self, model, batch, meta):
        base = self.forward(model, batch).float()
        mask = batch["candidate_mask"].bool()
        numeric = batch[self.numeric_key]
        b = base.shape[0]
        self.feed_ids.append(np.asarray([m["feed_id"] for m in meta], dtype=np.int64))
        self.ts.append(np.asarray([m.get("timestamp", 0) for m in meta], dtype=np.int64))
        self.n_cand.append(mask.sum(1).cpu().numpy())
        if self.with_target:
            y = batch["targets"].float()
            self.base.append(ndcg_batch(base, y, mask).cpu().numpy())
            self.rand.append(np.asarray([random_expected_ndcg(int(m), int(p)) for m, p in
                                         zip(mask.sum(1).tolist(), ((y > 0.5) & mask).sum(1).tolist())], dtype=np.float32))
            x = numeric.float()
            self.d.append(within_feed_effect(x, y, mask).cpu().numpy().astype(np.float32))
            self.uni.append(feature_ndcg(x, y, mask).cpu().numpy().astype(np.float32))
            if self.permute:
                for g, cols in self.groups.items():
                    acc = torch.zeros(b, device=base.device)
                    for _ in range(self.repeats):
                        perm = within_feed_permutation(mask, self.gen if base.device.type == "cpu" else None)
                        b2 = dict(batch)
                        b2[self.numeric_key] = permute_columns(numeric, cols, perm)
                        acc += ndcg_batch(self.forward(model, b2).float(), y, mask)
                    self.perm[g].append((acc / self.repeats).cpu().numpy())
        # candidate rows for the covariate-shift statistics
        if self._rows_n < self.max_rows:
            xn = numeric.float().cpu().numpy()
            mk = mask.cpu().numpy()
            for i in range(b):
                idx = np.flatnonzero(mk[i])
                if idx.size:
                    take = self.np_rng.choice(idx, size=min(self.rows_per_feed, idx.size), replace=False)
                    self.rows.append(xn[i, take])
                    self._rows_n += take.size
        return base

    # ---- finalised arrays --------------------------------------------------------------------------------------
    def arrays(self) -> dict[str, np.ndarray]:
        cat = lambda l, shape=(0,): np.concatenate(l) if l else np.zeros(shape)
        out = {"feed_ids": cat(self.feed_ids), "ts": cat(self.ts), "n_cand": cat(self.n_cand),
               "rows": cat(self.rows, (0, self.f))}
        if self.with_target:
            out.update(base=cat(self.base), rand=cat(self.rand), d=cat(self.d, (0, self.f)), uni=cat(self.uni, (0, self.f, 2)))
            for g, l in self.perm.items():
                if l:
                    out[f"perm::{g}"] = cat(l)
        return out


# --------------------------------------------------------------------------------------------------------------------
# report
# --------------------------------------------------------------------------------------------------------------------
def analyse(tr: dict, va: dict, te: dict | None, names: Sequence[str], families: dict[str, list[int]],
            groups_extra: dict[str, list[int]], *, z: float = 2.0, keep_ratio: float = 0.35, min_drop: float = 1e-4,
            n_blocks: int = 3, shift_psi: float = 0.25, shift_auc_thr: float = 0.2) -> dict[str, pd.DataFrame]:
    """Combine the arrays of the splits (see SplitAcc.arrays) into per-family / per-feature / per-group tables."""
    names = list(names)
    f = len(names)

    def drops(a: dict, g: str):
        key = f"perm::{g}"
        if key not in a:
            return None
        return a["base"] - a[key]

    def block_drops(a: dict, g: str) -> list[float]:
        dl = drops(a, g)
        if dl is None:
            return []
        bl = time_blocks(a["ts"], n_blocks)
        return [float(dl[bl == k].mean()) if (bl == k).any() else float("nan") for k in range(n_blocks)]

    def row_for(g: str, cols: list[int]) -> dict:
        r: dict = {"name": g, "n_cols": len(cols)}
        dt, dv = drops(tr, g), drops(va, g)
        r["train_drop"], r["train_se"] = paired_stats(dt) if dt is not None else (float("nan"),) * 2
        r["val_drop"], r["val_se"] = paired_stats(dv) if dv is not None else (float("nan"),) * 2
        bv = block_drops(va, g)
        r["val_blocks"] = " ".join(f"{v:+.4f}" for v in bv)
        bt = block_drops(tr, g)
        r["train_blocks"] = " ".join(f"{v:+.4f}" for v in bt)
        signs = [np.sign(v) for v in bv if np.isfinite(v) and abs(v) > min_drop]
        r["unstable"] = bool(len(set(signs)) > 1)
        r["verdict"] = verdict(r["train_drop"], r["train_se"], r["val_drop"], r["val_se"], z=z, keep_ratio=keep_ratio,
                               min_drop=min_drop)
        r["train_over_val"] = (r["train_drop"] / r["val_drop"]) if (np.isfinite(r["val_drop"]) and abs(r["val_drop"]) > 1e-9) else float("nan")
        return r

    # ---- feature level (univariate + shift) -------------------------------------------------------------------
    d_tr, d_va = np.nanmean(tr["d"], 0), np.nanmean(va["d"], 0)
    n_tr, n_va = np.sum(np.isfinite(tr["d"]), 0), np.sum(np.isfinite(va["d"]), 0)
    se_tr = np.nanstd(tr["d"], 0, ddof=1) / np.sqrt(np.maximum(n_tr, 1))
    se_va = np.nanstd(va["d"], 0, ddof=1) / np.sqrt(np.maximum(n_va, 1))
    uni_tr, uni_va = tr["uni"].mean(0), va["uni"].mean(0)                 # (F, 2)
    sign_idx = (uni_tr[:, 1] > uni_tr[:, 0]).astype(int)                  # 0: +feature, 1: -feature, chosen on TRAIN
    cols_f = np.arange(f)
    rand_tr, rand_va = float(tr["rand"].mean()), float(va["rand"].mean())
    blocks_va = time_blocks(va["ts"], n_blocks)
    feat_rows = []
    for j, n in enumerate(names):
        r = {"feature": n, "family": family_of(n), "d_train": d_tr[j], "d_val": d_va[j],
             "t_train": d_tr[j] / se_tr[j] if se_tr[j] > 0 else float("nan"),
             "t_val": d_va[j] / se_va[j] if se_va[j] > 0 else float("nan"),
             "uni_ndcg_gain_train": uni_tr[j, sign_idx[j]] - rand_tr, "uni_ndcg_gain_val": uni_va[j, sign_idx[j]] - rand_va}
        dv = va["d"][:, j]
        if n_tr[j] == 0 or n_va[j] == 0:                       # constant column: tie order, not a signal
            r["uni_ndcg_gain_train"] = r["uni_ndcg_gain_val"] = float("nan")
        r["d_val_blocks"] = " ".join(f"{np.nanmean(dv[blocks_va == k]) if np.isfinite(dv[blocks_va == k]).any() else float('nan'):+.3f}"
                                     for k in range(n_blocks))
        r["signflip"] = bool(np.isfinite(r["t_train"]) and np.isfinite(r["t_val"]) and abs(r["t_train"]) > z and abs(r["t_val"]) > z
                             and np.sign(d_tr[j]) != np.sign(d_va[j]))
        a_tr = tr["rows"][:, j]
        r["psi_val"] = psi(a_tr, va["rows"][:, j])
        r["shift_val"] = shift_auc(a_tr, va["rows"][:, j])
        if te is not None and len(te["rows"]):
            r["psi_test"] = psi(a_tr, te["rows"][:, j])
            r["shift_test"] = shift_auc(a_tr, te["rows"][:, j])
        else:
            r["psi_test"] = r["shift_test"] = float("nan")
        feat_rows.append(r)
    feats = pd.DataFrame(feat_rows)
    feats["shift"] = ((feats[["psi_val", "psi_test"]].max(axis=1) > shift_psi)
                      | (feats[["shift_val", "shift_test"]].max(axis=1) > shift_auc_thr))

    # ---- family / group level -----------------------------------------------------------------------------------
    fam_rows = []
    for g, cols in families.items():
        r = row_for(g, cols)
        sub = feats[feats["family"] == g]
        raw = sub[sub["feature"] == g]
        raw = raw.iloc[0] if len(raw) else sub.iloc[0]
        for c in ("d_train", "d_val", "t_val", "uni_ndcg_gain_val", "psi_test", "shift_test", "psi_val", "shift_val"):
            r[c] = raw[c]
        r["signflip"], r["shift"] = bool(raw["signflip"]), bool(raw["shift"])
        fam_rows.append(r)
    fams = pd.DataFrame(fam_rows)
    grp_rows = [row_for(g, cols) for g, cols in groups_extra.items()]
    groups = pd.DataFrame(grp_rows)
    return {"families": fams, "features": feats, "groups": groups}


def tag_column(df: pd.DataFrame) -> pd.Series:
    def one(r):
        t = [r["verdict"]]
        if r.get("shift"):
            t.append("SHIFT")
        if r.get("signflip"):
            t.append("SIGNFLIP")
        if r.get("unstable"):
            t.append("UNSTABLE")
        return "+".join(t)
    return df.apply(one, axis=1)


def drop_suggestion(fams: pd.DataFrame, verdicts=("OVERFIT", "HARMFUL")) -> list[str]:
    out = []
    for _, r in fams[fams["verdict"].isin(verdicts)].iterrows():
        out += [r["name"], f"{r['name']}_feed_*"]
    return out


def write_report(path: Path, tables: dict[str, pd.DataFrame], meta: dict) -> str:
    fams, groups = tables["families"].copy(), tables["groups"].copy()
    fams["tags"] = tag_column(fams)
    fams = fams.sort_values("val_drop", ascending=False)

    def fmt(df: pd.DataFrame, cols: list[str]) -> str:
        if df.empty:
            return "_none_\n"
        head = "| " + " | ".join(cols) + " |\n|" + "|".join("---" for _ in cols) + "|\n"
        body = ""
        for _, r in df.iterrows():
            cells = []
            for c in cols:
                v = r[c]
                cells.append(f"{v:+.5f}" if isinstance(v, (float, np.floating)) and c.endswith(("drop", "gain_val", "se")) and np.isfinite(v)
                             else (f"{v:.3f}" if isinstance(v, (float, np.floating)) else str(v)))
            body += "| " + " | ".join(cells) + " |\n"
        return head + body

    cols = ["name", "train_drop", "val_drop", "val_se", "train_over_val", "val_blocks", "t_val", "uni_ndcg_gain_val", "tags"]
    lines = [f"# Feature diagnostics\n",
             f"checkpoint: `{meta.get('checkpoint')}`  |  base NDCG@30 train-sample {meta.get('base_train'):.4f}, val-sample {meta.get('base_val'):.4f} "
             f"(random {meta.get('rand_val'):.4f})  |  feeds train/val/test: {meta.get('n_train')}/{meta.get('n_val')}/{meta.get('n_test')}\n",
             "`drop` = NDCG@30 lost when the feature family is shuffled inside every feed (positive = the model relies on it and it helps). "
             "`train_over_val` >> 1 means the model uses the feature in-sample much more than it pays out-of-sample.\n"]
    for v, title in (("WORKS", "Works (generalises)"), ("OVERFIT", "Overfit (used in-sample, not out-of-sample)"),
                     ("HARMFUL", "Harmful (shuffling improves val)"), ("MARGINAL", "Marginal"), ("UNUSED", "Unused by the model")):
        sub = fams[fams["verdict"] == v]
        lines.append(f"\n## {title}: {len(sub)}\n")
        lines.append(fmt(sub if v != "UNUSED" else sub.head(40), cols))
    sh = fams[fams["shift"] & fams["verdict"].isin(["WORKS", "MARGINAL"])]
    lines.append(f"\n## Works on val but the raw feature shifts train->val/test: {len(sh)}\n")
    lines.append(fmt(sh, ["name", "val_drop", "psi_val", "shift_val", "psi_test", "shift_test"]))
    lines.append("\n## Groups (permuted jointly)\n")
    groups = groups.copy()
    groups["tags"] = tag_column(groups)
    lines.append(fmt(groups.sort_values("val_drop", ascending=False), ["name", "n_cols", "train_drop", "val_drop", "val_se", "train_over_val", "val_blocks", "tags"]))
    sug = drop_suggestion(tables["families"])
    lines.append("\n## Suggested ablation (OVERFIT + HARMFUL families)\n")
    lines.append("Verify with a retrain on the same split; one shuffle of a trained model is evidence, not proof.\n\n```\n"
                 + ("--drop-features " + " ".join(sug) if sug else "(nothing flagged)") + "\n```\n")
    text = "".join(lines)
    path.write_text(text, encoding="utf-8")
    return text


# --------------------------------------------------------------------------------------------------------------------
# driver
# --------------------------------------------------------------------------------------------------------------------
def _split_groups(model, names: Sequence[str], families: dict[str, list[int]], pattern: Sequence[str]):
    import ranking_data as rd
    if pattern:
        families = {f: c for f, c in families.items() if any(fnmatch.fnmatchcase(f, p) for p in pattern)}
    dropped = set(getattr(model, "dropped_numeric_features", ()) or ())
    extra: dict[str, list[int]] = {}
    for g in rd.FEATURE_DROP_GROUPS:
        try:
            cols = [names.index(n) for n in rd.resolve_dropped_features([g], [])]
        except ValueError:
            continue
        cols = [c for c in cols if c not in dropped]
        if cols:
            extra[f"group:{g}"] = cols
    for g, idx in rd.FEATURE_GROUP_INDICES.items():
        cols = [c for c in idx if c not in dropped]
        if cols:
            extra[f"expert_group:{g}"] = cols
    return families, extra


def main() -> None:
    import predict as P
    import ranking_data as rd
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data", type=Path, required=True)
    p.add_argument("--checkpoint", type=Path, required=True)
    p.add_argument("--output-dir", type=Path, required=True)
    p.add_argument("--splits", nargs="+", default=["train", "val", "test"], choices=("train", "val", "test"))
    p.add_argument("--sample-mod", type=int, default=10, help="use feeds with feed_id %% MOD == 0 (random-ish subsample over time)")
    p.add_argument("--max-feeds", type=int, default=0, help="cap per split (0 = no cap; the cap takes the FIRST feeds, i.e. biases time)")
    p.add_argument("--families", nargs="*", default=[], help="fnmatch patterns of families to permute (default: all)")
    p.add_argument("--skip-permute", action="store_true", help="only univariate / shift statistics (no model forward per family)")
    p.add_argument("--repeats", type=int, default=1, help="shuffles per family and batch")
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--device", default=None)
    p.add_argument("--amp", choices=("auto", "bf16", "fp16", "none"), default="auto")
    p.add_argument("--num-workers", type=int, default=2)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--z", type=float, default=2.0)
    p.add_argument("--keep-ratio", type=float, default=0.35)
    p.add_argument("--min-drop", type=float, default=1e-4)
    p.add_argument("--blocks", type=int, default=3, help="time blocks per split for stability columns")
    p.add_argument("--feature-cache", type=Path, default=None)
    p.add_argument("--item-stats", type=str, default=None)
    p.add_argument("--hist-stats", type=str, default=None)
    p.add_argument("--history-event-cache", type=Path, default=None)
    p.add_argument("--history-source-cache", type=Path, default=None)
    p.add_argument("--history-store", type=Path, default=None)
    p.add_argument("--feed-cache", type=Path, default=None)
    p.add_argument("--continuation-cache", type=Path, default=None)
    p.add_argument("--max-history", type=int, default=None)
    p.add_argument("--cache-workers", type=int, default=8)
    a = p.parse_args()
    device = torch.device(a.device or ("cuda" if torch.cuda.is_available() else "cpu"))
    data_root = a.data.expanduser().resolve()
    a.output_dir.mkdir(parents=True, exist_ok=True)
    names = list(rd.NUMERIC_FEATURE_NAMES)
    model, ck = P.load_model(a.checkpoint, device)
    fam_all = build_families(names, getattr(model, "dropped_numeric_features", ()) or ())
    families, extra = _split_groups(model, names, fam_all, a.families)
    groups = {**families_to_groups(families), **extra}
    print(f"{len(names)} features, {len(families)} families + {len(extra)} groups to permute"
          + (" (permutation skipped)" if a.skip_permute else ""), flush=True)
    del model
    accs: dict[str, dict] = {}
    for split in a.splits:
        has_y = split != "test"
        acc = SplitAcc(split, len(names), groups, with_target=has_y, permute=(has_y and not a.skip_permute),
                       repeats=a.repeats, seed=a.seed)
        t0 = time.time()
        P.predict_frame(data_root, split, [a.checkpoint], a.batch_size, device, a.amp, a.num_workers,
                        fold_mod=a.sample_mod, fold_keep=(0,) if a.sample_mod else None, max_feeds=a.max_feeds,
                        item_stats=a.item_stats, hist_stats=a.hist_stats, feature_cache=a.feature_cache,
                        cache_workers=a.cache_workers, history_event_cache=a.history_event_cache,
                        history_store=a.history_store, history_source_cache=a.history_source_cache,
                        max_history=a.max_history, feed_cache=a.feed_cache, continuation_cache=a.continuation_cache,
                        score_fn=acc, with_target=has_y)
        accs[split] = acc.arrays()
        np.savez_compressed(a.output_dir / f"raw_{split}.npz", **accs[split])
        print(f"{split}: {len(accs[split]['feed_ids']):,} feeds in {time.time() - t0:.0f}s", flush=True)
    if "train" not in accs or "val" not in accs:
        print("train and val are required for the verdicts; raw arrays saved.")
        return
    tables = analyse(accs["train"], accs["val"], accs.get("test"), names, families,
                     {g: c for g, c in groups.items() if g.startswith(("group:", "expert_group:"))},
                     z=a.z, keep_ratio=a.keep_ratio, min_drop=a.min_drop, n_blocks=a.blocks)
    for k, df in tables.items():
        df.to_csv(a.output_dir / f"{k}.csv", index=False)
    meta = {"checkpoint": str(a.checkpoint), "base_train": float(accs["train"]["base"].mean()),
            "base_val": float(accs["val"]["base"].mean()), "rand_val": float(accs["val"]["rand"].mean()),
            "n_train": len(accs["train"]["feed_ids"]), "n_val": len(accs["val"]["feed_ids"]),
            "n_test": len(accs["test"]["feed_ids"]) if "test" in accs else 0}
    text = write_report(a.output_dir / "report.md", tables, meta)
    print(text[:6000])
    print(f"\nFull report: {a.output_dir / 'report.md'}")


def families_to_groups(families: dict[str, list[int]]) -> dict[str, list[int]]:
    return dict(families)


if __name__ == "__main__":
    main()
