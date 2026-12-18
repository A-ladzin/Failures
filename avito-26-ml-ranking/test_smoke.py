"""Offline sanity tests (no real data needed): python test_smoke.py"""
import json
import tempfile
from pathlib import Path

import numpy as np
import torch

import ranking_data as rd
from model import AdaptiveSignalRanker
from ranking_metrics import ndcg_one, random_expected_ndcg, ranking_loss


def synth_batch(b=3, m=17, h=11, seed=0):
    g = torch.Generator().manual_seed(seed)
    mask = torch.ones(b, m, dtype=torch.bool); mask[1, 12:] = False
    hm = torch.ones(b, h, dtype=torch.bool); hm[2] = False; hm[0, 6:] = False
    return dict(
        item_vecs=torch.randn(b, m, 128, generator=g) * 20, categories=torch.randint(0, 30, (b, m), generator=g),
        numeric=torch.randn(b, m, rd.NUM_NUMERIC_FEATURES, generator=g), candidate_mask=mask,
        user_vecs=torch.randn(b, 128, generator=g) * 20, hist_vecs=torch.randn(b, h, 128, generator=g) * 20,
        hist_categories=torch.randint(0, 30, (b, h), generator=g), hist_events=torch.randint(0, 11, (b, h), generator=g),
        hist_sources=torch.randint(0, 6, (b, h), generator=g), history_mask=hm,
        targets=(torch.rand(b, m, generator=g) < 0.1).float(),
        positions=torch.randint(0, 40, (b, m), generator=g),
    )


def test_schema():
    assert rd.NUM_NUMERIC_FEATURES == len(rd.NUMERIC_FEATURE_NAMES) == sum(len(v) for v in rd.FEATURE_GROUP_INDICES.values())
    assert sorted(i for v in rd.FEATURE_GROUP_INDICES.values() for i in v) == list(range(rd.NUM_NUMERIC_FEATURES))


def test_model_properties():
    torch.manual_seed(0)
    model = AdaptiveSignalRanker(d_model=32, nhead=4, dropout=0.0, expert_dropout=0.0)
    b = synth_batch()
    model.train(); model(**{**b, "positions": None})  # warm the feature standardiser
    model.eval()
    with torch.no_grad():
        s = model(**{**b, "positions": None})
        assert s.shape == b["candidate_mask"].shape and torch.isfinite(s).all()
        # candidate order must not matter (val/test candidates are shuffled)
        perm = torch.randperm(17)
        bp = {k: (v[:, perm] if k in ("item_vecs", "categories", "numeric", "candidate_mask", "targets", "positions") else v) for k, v in b.items()}
        sp = model(**{**bp, "positions": None})
        assert torch.allclose(s[:, perm], sp, atol=1e-4), "not permutation-equivariant"
        # padding must not influence valid rows
        b2 = {k: v.clone() for k, v in b.items()}
        b2["item_vecs"][1, 12:] = 999; b2["numeric"][1, 12:] = 55
        s2 = model(**{**b2, "positions": None})
        assert torch.allclose(s[1, :12], s2[1, :12], atol=1e-4), "padding leaks"
        # position bias is a train-only input
        s3 = model(**b)
        assert torch.allclose(s, s3), "pos_bias is initialised to zero, scores must match at init"
    model.train()
    out = model(**b, return_aux=True)
    loss, parts = ranking_loss(out, b["targets"], b["candidate_mask"])
    loss.backward()
    assert all(p.grad is None or torch.isfinite(p.grad).all() for p in model.parameters())
    g = out["gates"][b["candidate_mask"]]
    assert torch.allclose(g.sum(-1), torch.ones(g.shape[0]), atol=1e-3)


def test_metric():
    y = np.array([0, 1, 0, 0]); assert ndcg_one(y, np.array([4, 3, 2, 1])) == 1 / np.log2(3)
    assert abs(random_expected_ndcg(4, 1, k=30) - np.mean([1, 1 / np.log2(3), 0.5, 1 / np.log2(5)])) < 1e-9


def test_tiny_overfit():
    torch.manual_seed(1)
    model = AdaptiveSignalRanker(d_model=32, nhead=4, dropout=0.0)
    b = synth_batch(b=4, m=20, h=8, seed=3); b["targets"][:, 5] = 1.0
    b["numeric"][:, 5, 0] += 3.0  # a learnable signal
    opt = torch.optim.Adam(model.parameters(), lr=3e-3)
    first = None
    for _ in range(80):
        out = model(**b, return_aux=True)
        loss, _ = ranking_loss(out, b["targets"], b["candidate_mask"])
        opt.zero_grad(); loss.backward(); opt.step()
        first = first if first is not None else float(loss.detach())
    assert float(loss) < first * 0.5, (first, float(loss))


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn(); print("ok", name)
