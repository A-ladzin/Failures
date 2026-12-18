"""CPU tests for the online candidate-conditioned history-event expert."""
from __future__ import annotations

import numpy as np
import torch

import ranking_data as rd
from history_event_encoder import HistoryEventCandidateEncoder
from model import AdaptiveSignalRanker
from pretrain_history_events import HistoryEventTypeModel


def _checkpoint(d_model=32, layers=1, heads=4, max_len=8, n_classes=5):
    torch.manual_seed(11)
    backbone = HistoryEventTypeModel(
        n_classes=n_classes, d_model=d_model, layers=layers, heads=heads,
        max_len=max_len, dropout=0.0,
    )
    values = list(range(10, 10 + n_classes))
    config = {
        "n_classes": n_classes, "d_model": d_model, "layers": layers,
        "encoder_layers": layers, "decoder_layers": max(1, layers // 2),
        "heads": heads, "max_len": max_len, "dropout": 0.0,
        "embedding_scale": 1.0 / 64.0,
        "architecture": HistoryEventTypeModel.ARCHITECTURE,
        "type_values": values,
    }
    return {"model": backbone.state_dict(), "type_values": np.asarray(values), "config": config}


def test_adapter_reverses_valid_prefix_and_truncates_recent_events():
    cfg = _checkpoint()["config"]
    adapter = HistoryEventCandidateEncoder(cfg).eval()
    # Newest-first history length=10, max_len=8. The online encoder must keep
    # events 0..7 (the 8 newest) and reverse those to 7..0 chronologically.
    newest_first = torch.arange(10, dtype=torch.long).view(1, 10)
    lengths = torch.tensor([10])
    got = adapter._chronological(newest_first, lengths, 8)
    assert got.tolist() == [[7, 6, 5, 4, 3, 2, 1, 0]]


def test_adapter_candidate_permutation_and_empty_history():
    torch.manual_seed(12)
    ckpt = _checkpoint(max_len=8)
    cfg = HistoryEventCandidateEncoder.config_from_checkpoint(ckpt)
    adapter = HistoryEventCandidateEncoder(cfg).eval()
    adapter.load_checkpoint(ckpt)

    b, h, m = 2, 5, 7
    hist_vec = torch.randint(-8, 8, (b, h, 128), dtype=torch.int8).float()
    hist_cat = torch.randint(0, 30, (b, h))
    hist_evt = torch.randint(0, 10, (b, h))
    hist_src = torch.randint(0, 6, (b, h))
    hist_mask = torch.tensor([[1, 1, 1, 1, 1], [0, 0, 0, 0, 0]], dtype=torch.bool)
    hist_present = torch.tensor([[1, 0, 1, 1, 0], [0, 0, 0, 0, 0]], dtype=torch.bool)
    cand_vec = torch.randint(-8, 8, (b, m, 128), dtype=torch.int8).float()
    cand_cat = torch.randint(0, 30, (b, m))
    cand_mask = torch.tensor([[1] * 7, [1] * 7], dtype=torch.bool)
    cand_present = torch.randint(0, 2, (b, m)).bool()

    kwargs = dict(
        history_vecs=hist_vec, history_categories=hist_cat, history_events=hist_evt,
        history_sources=hist_src, history_mask=hist_mask,
        history_embedding_present=hist_present, candidate_vecs=cand_vec,
        candidate_categories=cand_cat, candidate_mask=cand_mask,
        candidate_embedding_present=cand_present,
    )
    with torch.no_grad():
        z = adapter(**kwargs)
        perm = torch.randperm(m)
        kwargs_perm = dict(kwargs)
        for key in ("candidate_vecs", "candidate_categories", "candidate_mask", "candidate_embedding_present"):
            kwargs_perm[key] = kwargs[key][:, perm]
        zp = adapter(**kwargs_perm)
    torch.testing.assert_close(zp, z[:, perm], rtol=1e-5, atol=1e-6)
    assert torch.isfinite(z).all()
    assert torch.count_nonzero(z[1]).item() > 0  # BOS makes empty-history queries well-defined.


def test_ranker_loads_frozen_online_expert_and_trains_its_gate():
    torch.manual_seed(13)
    ckpt = _checkpoint()
    cfg = HistoryEventCandidateEncoder.config_from_checkpoint(ckpt)
    ranker = AdaptiveSignalRanker(
        d_model=32, nhead=4, candidate_layers=1, history_layers=1,
        cross_layers=1, dropout=0.0, expert_dropout=0.0,
        use_history_event_model=True, history_event_model_config=cfg,
    )
    ranker.load_history_event_checkpoint(ckpt)
    ranker.train()
    assert not ranker.history_event_encoder.training
    assert all(not p.requires_grad for p in ranker.history_event_encoder.parameters())

    b, m, h = 2, 7, 5
    batch = dict(
        item_vecs=torch.randn(b, m, 128), item_emb_present=torch.randint(0, 2, (b, m)).bool(),
        categories=torch.randint(0, 30, (b, m)),
        numeric=torch.randn(b, m, rd.NUM_NUMERIC_FEATURES),
        candidate_mask=torch.ones(b, m, dtype=torch.bool), user_vecs=torch.randn(b, 128),
        hist_vecs=torch.randn(b, h, 128), hist_emb_present=torch.randint(0, 2, (b, h)).bool(),
        hist_categories=torch.randint(0, 30, (b, h)), hist_events=torch.randint(0, 10, (b, h)),
        hist_sources=torch.randint(0, 6, (b, h)),
        history_mask=torch.tensor([[1] * h, [1, 1, 0, 0, 0]], dtype=torch.bool),
    )
    out = ranker(**batch, return_aux=True)
    assert out["scores"].shape == (b, m)
    assert out["gates"].shape == (b, m, 6)
    torch.testing.assert_close(out["gates"].sum(-1), torch.ones(b, m), atol=1e-5, rtol=1e-5)
    out["scores"].sum().backward()
    assert ranker.expert_history_event[0].weight.grad is not None
    assert torch.isfinite(ranker.expert_history_event[0].weight.grad).all()
    assert all(p.grad is None for p in ranker.history_event_encoder.parameters())
    # The separate pretraining checkpoint is no longer needed after ranker save:
    # its backbone is part of the ranker state_dict and reconstructed by model_config.
    config = dict(
        d_model=32, nhead=4, candidate_layers=1, history_layers=1,
        cross_layers=1, dropout=0.0, expert_dropout=0.0,
        use_history_event_model=True, history_event_model_config=cfg,
    )
    restored = AdaptiveSignalRanker(**config)
    restored.load_state_dict(ranker.state_dict(), strict=True)
    restored.eval()
    ranker.eval()
    with torch.no_grad():
        s1 = ranker(**batch)
        s2 = restored(**batch)
    torch.testing.assert_close(s1, s2, rtol=1e-5, atol=1e-6)


def test_collate_keeps_real_presence_flags():
    feed = {
        "feed_id": 10,
        "item_ids": np.asarray([1, 2]), "item_vecs": np.zeros((2, 128), np.float32),
        "item_emb_present": np.asarray([True, False]), "categories": np.asarray([3, 4]),
        "numeric": np.zeros((2, rd.NUM_NUMERIC_FEATURES), np.float32),
        "user_vec": np.zeros(128, np.float32),
        "hist_item_ids": np.asarray([9, 8, 7]), "hist_vecs": np.zeros((3, 128), np.float32),
        "hist_emb_present": np.asarray([False, True, False]),
        "hist_categories": np.asarray([4, 3, 2]), "hist_events": np.asarray([1, 2, 3]),
        "hist_sources": np.asarray([0, 1, 2]),
    }
    batch = rd.collate_feeds([feed])
    assert batch["item_emb_present"].tolist() == [[True, False]]
    assert batch["hist_emb_present"].tolist() == [[False, True, False]]


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("ok", name)
