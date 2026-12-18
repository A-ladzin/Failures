from __future__ import annotations

import numpy as np
import torch

import diagnose_features as D
from ranking_metrics import ndcg_one


def _rand_batch(b=6, m=40, f=5, seed=0, ties=True):
    g = torch.Generator().manual_seed(seed)
    n = torch.randint(5, m + 1, (b,), generator=g)
    mask = torch.arange(m).unsqueeze(0) < n.unsqueeze(1)
    x = torch.randn(b, m, f, generator=g)
    if ties:
        x = torch.round(x)
    y = (torch.rand(b, m, generator=g) < 0.15) & mask
    return x, y.float(), mask


def test_ndcg_batch_matches_reference_including_ties_and_no_positive_feeds():
    x, y, mask = _rand_batch(b=12, m=60, f=1)
    y[3] = 0                                              # feed without positives -> 1.0
    s = x[..., 0]
    got = D.ndcg_batch(s, y, mask).numpy()
    for i in range(12):
        n = int(mask[i].sum())
        ref = ndcg_one(y[i, :n].numpy().astype(int), s[i, :n].numpy(), k=30)
        assert abs(got[i] - ref) < 1e-6, (i, got[i], ref)


def test_within_feed_permutation_keeps_padding_and_multiset():
    x, y, mask = _rand_batch(b=8, m=30, f=3, ties=False)
    perm = D.within_feed_permutation(mask, torch.Generator().manual_seed(1))
    out = D.permute_columns(x, [0, 2], perm)
    assert torch.equal(out[..., 1], x[..., 1])                                  # untouched column
    for i in range(8):
        n = int(mask[i].sum())
        assert torch.equal(torch.sort(out[i, :n, 0]).values, torch.sort(x[i, :n, 0]).values)
        assert torch.equal(out[i, n:, 0], x[i, n:, 0])
        # columns of a family share one permutation
        src = [int(torch.nonzero(x[i, :n, 0] == v)[0]) for v in out[i, :n, 0]]
        assert torch.equal(out[i, :n, 2], x[i, :n, 2][src])
    assert not torch.equal(out[..., 0], x[..., 0])


def test_family_grouping():
    names = ["a", "a_feed_z", "a_feed_rank", "b", "c_feed_z"]
    assert D.build_families(names) == {"a": [0, 1, 2], "b": [3], "c": [4]}
    assert "b" not in D.build_families(names, dropped=[3])


def test_effect_and_shift_stats():
    x, y, mask = _rand_batch(b=300, m=30, f=2, ties=False)
    x[..., 0] += 2.0 * y                                  # feature 0 separates positives, feature 1 is noise
    d = D.within_feed_effect(x, y, mask)
    assert np.nanmean(d[:, 0].numpy()) > 0.8 and abs(np.nanmean(d[:, 1].numpy())) < 0.3
    a = np.random.default_rng(0).normal(size=5000)
    assert D.shift_auc(a, a + 0.0) < 0.05 and D.shift_auc(a, a + 3.0) > 0.8
    assert D.psi(a, a[::-1]) < 0.01 and D.psi(a, a + 2.0) > 0.25


def test_verdict_rules():
    assert D.verdict(0.01, 0.001, 0.008, 0.001) == "WORKS"
    assert D.verdict(0.01, 0.001, 0.0005, 0.001) == "OVERFIT"
    assert D.verdict(0.01, 0.001, -0.005, 0.001) == "HARMFUL"
    assert D.verdict(0.0, 0.001, 0.0, 0.001) == "UNUSED"
    assert D.verdict(0.0, 0.001, 0.0015, 0.001) == "MARGINAL"


class _Stub(torch.nn.Module):
    """score = numeric[..., 0] + numeric[..., 1]; features 0 (real signal) and 1 (memorised only in train)."""
    dropped_numeric_features = ()

    def forward(self, **batch):
        return batch["numeric"][..., 0] + batch["numeric"][..., 1]


def _make_split(n_batches, m, f, signal_cols, seed, ts0):
    """batches whose positives correlate with the listed numeric columns."""
    g = torch.Generator().manual_seed(seed)
    out = []
    for bi in range(n_batches):
        b = 32
        mask = torch.ones(b, m, dtype=torch.bool)
        y = (torch.rand(b, m, generator=g) < 0.2).float()
        x = torch.randn(b, m, f, generator=g)
        for c in signal_cols:
            x[..., c] += 1.5 * y
        meta = [{"feed_id": bi * b + i, "timestamp": ts0 + bi * b + i} for i in range(b)]
        out.append(({"numeric": x, "candidate_mask": mask, "targets": y}, meta))
    return out


def _drive(acc, batches):
    model = _Stub()
    for batch, meta in batches:
        acc(model, batch, meta)
    return acc.arrays()


def test_end_to_end_pipeline_flags_overfit_feature():
    f = 4
    names = ["real", "memo", "noise", "noise2"]
    fams = D.build_families(names)
    groups = dict(fams)
    kw = dict(with_target=True, permute=True, seed=1)
    # train: both feature 0 and 1 carry the signal; val: only feature 0 does -> feature 1 is "memorised"
    tr = _drive(D.SplitAcc("train", f, groups, **kw), _make_split(10, 40, f, (0, 1), 1, 0))
    va = _drive(D.SplitAcc("val", f, groups, **kw), _make_split(10, 40, f, (0,), 2, 10_000))
    te = _drive(D.SplitAcc("test", f, groups, with_target=False, permute=False), _make_split(3, 40, f, (), 3, 20_000))
    tables = D.analyse(tr, va, te, names, fams, {}, n_blocks=2)
    v = dict(zip(tables["families"]["name"], tables["families"]["verdict"]))
    assert v["real"] == "WORKS", v
    assert v["memo"] == "OVERFIT", v
    assert v["noise"] in ("UNUSED", "MARGINAL") and v["noise2"] in ("UNUSED", "MARGINAL"), v
    fe = tables["features"].set_index("feature")
    assert fe.loc["real", "d_val"] > 0.5 and abs(fe.loc["memo", "d_val"]) < 0.2 and fe.loc["memo", "d_train"] > 0.5
    assert D.drop_suggestion(tables["families"]) == ["memo", "memo_feed_*"]
