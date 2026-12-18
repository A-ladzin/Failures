"""History-source expert: a second cached candidate-conditioned encoder (pretrained with --target event_source)."""
from __future__ import annotations

import numpy as np
import pytest
import torch

from model import AdaptiveSignalRanker
from ranking_data import NUM_NUMERIC_FEATURES, collate_feeds
from test_history_event_cache import _feed
from train_transformer import load_ranker_warm_start

CFG = {"d_model": 32, "n_classes": 4, "type_values": [0, 1, 2, 3]}


def _ranker(source: bool, event: bool = True, **kw):
    torch.manual_seed(3)
    return AdaptiveSignalRanker(
        d_model=48, nhead=6, candidate_layers=1, history_layers=1, cross_layers=1, dropout=0.0, expert_dropout=0.0,
        use_history_event_model=event, history_event_model_config=CFG if event else None, use_history_event_cache=event,
        use_history_source_cache=source, history_source_embedding_dim=24 if source else 0, **kw)


def _batch(b=2, m=4, h=3, event=True, source=True):
    torch.manual_seed(5)
    out = dict(
        item_vecs=torch.randn(b, m, 128), item_emb_present=torch.ones(b, m, dtype=torch.bool),
        categories=torch.randint(1, 10, (b, m)), numeric=torch.randn(b, m, NUM_NUMERIC_FEATURES),
        candidate_mask=torch.ones(b, m, dtype=torch.bool), user_vecs=torch.randn(b, 128),
        hist_vecs=torch.randn(b, h, 128), hist_categories=torch.randint(1, 10, (b, h)),
        hist_events=torch.randint(1, 10, (b, h)), hist_sources=torch.randint(1, 5, (b, h)),
        hist_emb_present=torch.ones(b, h, dtype=torch.bool), history_mask=torch.ones(b, h, dtype=torch.bool))
    if event:
        out["history_event_embeddings"] = torch.randn(b, m, 32, dtype=torch.float16)
    if source:
        out["history_source_embeddings"] = torch.randn(b, m, 24, dtype=torch.float16)
    return out


def test_source_expert_is_last_and_trainable():
    model = _ranker(source=True)
    assert model.expert_names == ("rel", "ui", "hist", "cat", "all", "history_event", "history_source")
    assert model.expert_history_source[0].in_features == 24
    out = model.train()(**_batch(), return_aux=True)
    assert out["gates"].shape == (2, 4, 7) and out["expert_scores"].shape == (2, 4, 7)
    out["scores"].sum().backward()
    assert model.expert_history_source[0].weight.grad is not None
    assert torch.isfinite(model.expert_history_source[0].weight.grad).all()


def test_source_expert_requires_matching_embeddings():
    model = _ranker(source=True)
    with pytest.raises(ValueError, match="history_source_embeddings"):
        model(**_batch(source=False))
    bad = _batch(); bad["history_source_embeddings"] = torch.randn(2, 4, 25)
    with pytest.raises(ValueError, match="shape"):
        model(**bad)
    with pytest.raises(ValueError):
        AdaptiveSignalRanker(use_history_source_cache=True, history_source_embedding_dim=0)


def test_source_expert_works_without_event_expert_and_changes_scores():
    model = _ranker(source=True, event=False).eval()
    assert model.expert_names[-1] == "history_source" and "history_event" not in model.expert_names
    b = _batch(event=False)
    with torch.no_grad():
        s1 = model(**b)
        b2 = dict(b); b2["history_source_embeddings"] = torch.randn(2, 4, 24, dtype=torch.float16)
        model.expert_history_source[-1].weight.normal_()
        s2 = model(**b2)
    assert not torch.allclose(s1, s2)


def test_collate_carries_source_embeddings():
    f1, f2 = _feed(1, 2, 1.0), _feed(2, 3, 2.0)
    f1["history_source_embeddings"] = np.full((2, 24), 3, dtype=np.float16)
    f2["history_source_embeddings"] = np.full((3, 24), 4, dtype=np.float16)
    batch = collate_feeds([f1, f2])
    z = batch["history_source_embeddings"]
    assert z.shape == (2, 3, 24) and torch.all(z[0, :2] == 3) and torch.all(z[1] == 4) and torch.count_nonzero(z[0, 2]) == 0
    del f2["history_source_embeddings"]
    with pytest.raises(ValueError, match="history-source"):
        collate_feeds([f1, f2])
    assert "history_source_embeddings" not in collate_feeds([_feed(1, 2, 1.0)])


def test_warm_start_from_ranker_without_source_expert(tmp_path):
    old = _ranker(source=False)
    with torch.no_grad():
        for p in old.parameters():
            p.normal_(0, 0.05)
    path = tmp_path / "old.pt"
    torch.save({"model_state": old.state_dict(), "model_config": {"d_model": 48, "nhead": 6}}, path)
    new = _ranker(source=True)
    info = load_ranker_warm_start(new, path)
    assert info["expanded"] == 3                      # gate input block, gate logit weight and bias
    sd_old, sd_new = old.state_dict(), new.state_dict()
    for k, v in sd_old.items():
        if k.startswith(("gate_net.0.weight", "gate_net.2")):
            continue
        assert torch.equal(sd_new[k], v), k
    # the new expert enters softly: zero gate input columns, bias -2
    assert torch.all(sd_new["gate_net.0.weight"][:, -48:] == 0)
    assert torch.all(sd_new["gate_net.2.bias"][-1] == -2.0)
    assert torch.equal(sd_new["gate_net.2.weight"][:-1], sd_old["gate_net.2.weight"])
