from __future__ import annotations

import math
from typing import Iterable, Sequence

import numpy as np
import torch
import torch.nn.functional as F

LENGTH_BINS = (5, 30, 50, 75, 100, 125, 150, 200, 301)


def ndcg_one(target: Sequence[int] | np.ndarray, score: Sequence[float] | np.ndarray, k: int = 30) -> float:
    y = np.asarray(target, dtype=np.int8)
    s = np.asarray(score, dtype=np.float64)
    if y.size != s.size:
        raise ValueError(f"target/score length mismatch: {y.size} vs {s.size}")
    if y.size == 0:
        return 1.0
    if not np.isfinite(s).all():
        raise ValueError("Scores contain NaN or infinity")
    positives = int((y > 0).sum())
    if positives == 0:
        return 1.0
    order = np.lexsort((y, -s))  # competition tie convention: negatives before positives
    top = order[:k]
    discount = 1.0 / np.log2(np.arange(2, 2 + len(top), dtype=np.float64))
    dcg = float(((y[top] > 0).astype(np.float64) * discount).sum())
    ideal_len = min(positives, k)
    idcg = float((1.0 / np.log2(np.arange(2, 2 + ideal_len, dtype=np.float64))).sum())
    return dcg / idcg if idcg > 0 else 1.0


def random_expected_ndcg(m: int, positives: int, k: int = 30) -> float:
    """Exact expected NDCG@k of a uniformly random ordering (each positive is equally likely at any rank)."""
    if positives <= 0 or m <= 0:
        return 1.0
    top = min(k, m)
    e_dcg = positives * float((1.0 / np.log2(np.arange(2, 2 + top))).sum()) / m
    idcg = float((1.0 / np.log2(np.arange(2, 2 + min(positives, k)))).sum())
    return min(1.0, e_dcg / idcg)


def mean_ndcg(feeds: Iterable[tuple[Sequence[int] | np.ndarray, Sequence[float] | np.ndarray]], k: int = 30) -> float:
    vals = [ndcg_one(y, s, k=k) for y, s in feeds]
    if not vals:
        raise ValueError("No feeds were evaluated")
    return float(np.mean(vals))


def length_report(n_cand: np.ndarray, ndcg: np.ndarray, rand: np.ndarray) -> list[dict]:
    """NDCG by feed length together with the random baseline, so length effects are not mistaken for model weakness."""
    rows = []
    for lo, hi in zip(LENGTH_BINS[:-1], LENGTH_BINS[1:]):
        sel = (n_cand >= lo) & (n_cand < hi)
        if sel.any():
            rows.append({"bin": f"{lo}-{hi - 1}", "feeds": int(sel.sum()), "ndcg": float(ndcg[sel].mean()),
                         "random": float(rand[sel].mean()),
                         "gain": float(ndcg[sel].mean() - rand[sel].mean())})
    return rows


# ------------------------------------------------------------------------------------------
# Losses
# ------------------------------------------------------------------------------------------

def listwise_ce_per_feed(scores: torch.Tensor, targets: torch.Tensor, candidate_mask: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Cross-entropy against a uniform distribution over each feed's positives; returns (loss_per_feed, has_pos)."""
    s = scores.float()
    y = targets > 0.5
    valid = candidate_mask.bool()
    pos = y & valid
    has_pos = pos.any(dim=1)
    log_all = torch.logsumexp(s.masked_fill(~valid, -1e4), dim=1)
    pos_count = pos.sum(dim=1).clamp_min(1).to(s.dtype)
    mean_pos = s.masked_fill(~pos, 0.0).sum(dim=1) / pos_count
    return log_all - mean_pos, has_pos


def topk_pair_loss(scores: torch.Tensor, targets: torch.Tensor, candidate_mask: torch.Tensor, k: int = 30) -> torch.Tensor:
    """Optional LambdaRank-style NDCG@k-weighted pairwise loss (kept for ablations; default weight 0)."""
    s = scores.float()
    y = targets > 0.5
    valid = candidate_mask.bool()
    has_pos = (y & valid).any(dim=1)
    order = torch.argsort(s.detach().masked_fill(~valid, -torch.inf), dim=1, descending=True)
    ranks = torch.empty_like(order)
    ranks.scatter_(1, order, torch.arange(s.shape[1], device=s.device).view(1, -1).expand_as(order))
    disc = torch.where(ranks < k, 1.0 / torch.log2(ranks.float() + 2.0), torch.zeros_like(s))
    n_pos = (y & valid).sum(dim=1).clamp(min=1, max=k)
    idcg = torch.cumsum(1.0 / torch.log2(torch.arange(k, device=s.device).float() + 2.0), 0)[n_pos - 1].clamp_min(1e-8)
    pair_mask = (y & valid).unsqueeze(2) & ((~y) & valid).unsqueeze(1)
    w = torch.abs(disc.unsqueeze(2) - disc.unsqueeze(1)) / idcg.view(-1, 1, 1) * pair_mask
    cost = F.softplus(s.unsqueeze(1) - s.unsqueeze(2))
    per_feed = (cost * w).sum((1, 2)) / w.sum((1, 2)).clamp_min(1e-8)
    ok = (w.sum((1, 2)) > 0) & has_pos
    return per_feed[ok].mean() if ok.any() else s.sum() * 0.0


def matched_position_loss(rel_scores: torch.Tensor, targets: torch.Tensor, candidate_mask: torch.Tensor, positions: torch.Tensor,
                          sigma: float = 0.3, floor: float = 0.01, unknown: int = 301) -> torch.Tensor:
    """Position-matched listwise loss on RELEVANCE-ONLY scores (no bias tower involved).
    For every positive i: -log( e^{s_i} / (e^{s_i} + sum_{j negative} w_ij e^{s_j}) ), w_ij = max(floor, exp(-(dlogpos)^2 / 2 sigma^2)),
    dlogpos = log1p(pos_i) - log1p(pos_j). Negatives shown at a similar position as the positive dominate the denominator, so the
    (monotone) position effect cancels to first order and the scores are trained to separate items at COMPARABLE exposure."""
    s = rel_scores.float()
    known = candidate_mask.bool() & (positions < unknown) & (positions >= 0)
    y = (targets > 0.5) & known
    neg = (targets <= 0.5) & known
    lp = torch.log1p(positions.float().clamp(0, unknown))
    d = lp.unsqueeze(2) - lp.unsqueeze(1)                                   # (B,M_i,M_j)
    logw = torch.logaddexp(-(d ** 2) / (2 * sigma ** 2), torch.full_like(d, math.log(floor)))
    cand = (s.unsqueeze(1) + logw).masked_fill(~neg.unsqueeze(1), -1e4)     # (B,i,j)
    logden = torch.logaddexp(s, torch.logsumexp(cand, dim=2))               # (B,M_i)
    per_pos = (logden - s) * y
    n_pos = y.sum(dim=1)
    ok = n_pos > 0
    if not ok.any():
        return s.sum() * 0.0
    per_feed = per_pos.sum(dim=1) / n_pos.clamp_min(1)
    return per_feed[ok].mean()



def production_order_loss(pos_scores: torch.Tensor, positions: torch.Tensor, candidate_mask: torch.Tensor,
                          power: float = 0.7, unknown: int = 301) -> torch.Tensor:
    """Dense auxiliary loss: imitate the production ranker. Target distribution over a feed's candidates is
    q_i ~ (1 + pos_i)^-power (top-heavy); loss = cross-entropy(q, softmax(pos_scores)). Candidates with unknown pos are ignored."""
    valid = candidate_mask.bool() & (positions < unknown) & (positions >= 0)
    enough = valid.sum(dim=1) >= 2
    if not enough.any():
        return pos_scores.sum() * 0.0
    w = (1.0 + positions.float().clamp_min(0)).pow(-power) * valid
    q = w / w.sum(dim=1, keepdim=True).clamp_min(1e-12)
    logp = torch.log_softmax(pos_scores.float().masked_fill(~valid, -1e4), dim=1)
    per_feed = -(q * logp.masked_fill(~valid, 0.0)).sum(dim=1)
    return per_feed[enough].mean()


def ranking_loss(out: dict[str, torch.Tensor], targets: torch.Tensor, candidate_mask: torch.Tensor,
                 aux_weight: float = 0.3, pair_weight: float = 0.0, k: int = 30,
                 positions: torch.Tensor | None = None, matched_weight: float = 0.0,
                 matched_sigma: float = 0.3, matched_floor: float = 0.003,
                 feed_weights: torch.Tensor | None = None,
                 hier_loss: str = "joint",
                 pos_aux_weight = 0.5) -> tuple[torch.Tensor, dict[str, float]]:
    """Main listwise CE + auxiliary listwise CE for each expert (+ optional pairwise term)."""
    def _wmean(pf, hp):
        if not hp.any():
            return pf.sum() * 0.0
        if feed_weights is None:
            return pf[hp].mean()
        w = feed_weights.to(pf.dtype)[hp]
        return (pf[hp] * w).sum() / w.sum().clamp_min(1e-8)
    if hier_loss in ("cat", "item"):
        # stage-specific training of the hierarchical model: only log P(category) or only log P(item | category) of the positives
        lp = out["cat_logp"] if hier_loss == "cat" else out["within_logp"]
        pos = (targets > 0.5) & candidate_mask.bool()
        has = pos.any(dim=1)
        pf = -(lp.float() * pos).sum(dim=1) / pos.sum(dim=1).clamp_min(1)
        stage = _wmean(pf, has)
        return stage, {"main": float(stage.detach()), "pair": 0.0, "aux": [], "matched": 0.0}
    per_feed, has_pos = listwise_ce_per_feed(out["scores"], targets, candidate_mask)
    main = _wmean(per_feed, has_pos) if has_pos.any() else out["scores"].sum() * 0.0
    total = main
    aux_vals = []
    if aux_weight > 0:
        es = out["expert_scores"]
        aux_terms = []
        for j in range(es.shape[-1]):
            pf, hp = listwise_ce_per_feed(es[..., j], targets, candidate_mask)
            aux_terms.append(_wmean(pf, hp) if hp.any() else es[..., j].sum() * 0.0)
        aux = torch.stack(aux_terms)
        aux_vals = [float(v) for v in aux.detach().cpu()]
        total = total + aux_weight * aux.mean()
    matched_val = 0.0
    if matched_weight > 0 and positions is not None and "rel_scores" in out:
        mt = matched_position_loss(out["rel_scores"], targets, candidate_mask, positions, sigma=matched_sigma, floor=matched_floor)
        matched_val = float(mt.detach())
        total = total + matched_weight * mt
    pair = out["scores"].sum() * 0.0
    if pair_weight > 0:
        pair = topk_pair_loss(out["scores"], targets, candidate_mask, k=k)
        total = (1.0 - pair_weight) * total + pair_weight * pair

    pos_aux_val = 0.0
    if pos_aux_weight > 0 and positions is not None and "pos_scores" in out:
        pa = production_order_loss(out["pos_scores"], positions, candidate_mask)
        pos_aux_val = float(pa.detach())
        total = total + pos_aux_weight * pa
    return total, {"main": float(main.detach()), "pair": float(pair.detach()), "aux": aux_vals, "matched": matched_val,"pos_aux":pos_aux_val}
