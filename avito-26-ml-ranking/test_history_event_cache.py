from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))

from history_event_cache import CACHE_VERSION, HistoryEventEmbeddingStore
from ranking_data import NUM_NUMERIC_FEATURES, collate_feeds
from model import AdaptiveSignalRanker


def _write_cache(root: Path, split: str = "train") -> Path:
    d = root / split
    d.mkdir(parents=True)
    # Physical order is feed 20 then feed 10; index is sorted by feed_id.
    z20 = np.full((2, 32), 20, dtype=np.float16)
    z10 = np.full((3, 32), 10, dtype=np.float16)
    np.concatenate([z20, z10]).astype("<f2").tofile(d / "embeddings.f16")
    np.save(d / "feed_ids.npy", np.asarray([10, 20], dtype=np.int64))
    np.save(d / "offsets.npy", np.asarray([2, 0], dtype=np.uint64))
    np.save(d / "lengths.npy", np.asarray([3, 2], dtype=np.uint32))
    (d / "meta.json").write_text(json.dumps({
        "cache_version": CACHE_VERSION, "split": split, "complete": True, "num_feeds": 2,
        "num_candidates": 5, "embedding_dim": 32, "model_config": {"d_model": 32},
    }))
    return root


def test_store_lookup_and_order(tmp_path):
    root = _write_cache(tmp_path)
    store = HistoryEventEmbeddingStore(root, "train")
    assert store.lookup_feed(10, 3).shape == (3, 32)
    assert np.all(store.lookup_feed(10, 3) == 10)
    assert np.all(store.lookup_feed(20, 2) == 20)
    try:
        store.lookup_feed(10, 2)
    except ValueError as e:
        assert "candidate-count mismatch" in str(e)
    else:
        raise AssertionError("candidate-count mismatch was not caught")
    try:
        store.lookup_feed(999, 1)
    except KeyError:
        pass
    else:
        raise AssertionError("unknown feed_id was not caught")


def _feed(fid: int, n: int, z: float):
    return {
        "feed_id": fid,
        "item_ids": np.arange(n, dtype=np.int64),
        "item_vecs": np.zeros((n, 128), dtype=np.float32),
        "item_emb_present": np.ones(n, dtype=np.bool_),
        "categories": np.ones(n, dtype=np.int64),
        "numeric": np.zeros((n, NUM_NUMERIC_FEATURES), dtype=np.float32),
        "user_vec": np.zeros(128, dtype=np.float32),
        "hist_item_ids": np.asarray([1]),
        "hist_vecs": np.zeros((1, 128), dtype=np.float32),
        "hist_categories": np.ones(1, dtype=np.int64),
        "hist_events": np.ones(1, dtype=np.int64),
        "hist_sources": np.ones(1, dtype=np.int64),
        "hist_emb_present": np.ones(1, dtype=np.bool_),
        "history_event_embeddings": np.full((n, 32), z, dtype=np.float16),
    }


def test_collate_cached_embeddings():
    batch = collate_feeds([_feed(1, 2, 1.0), _feed(2, 3, 2.0)])
    z = batch["history_event_embeddings"]
    assert z.shape == (2, 3, 32) and z.dtype == torch.float16
    assert torch.all(z[0, :2] == 1) and torch.all(z[1, :3] == 2)
    assert torch.count_nonzero(z[0, 2]) == 0


def test_ranker_uses_cache_without_instantiating_encoder():
    cfg = {"d_model": 32, "n_classes": 4, "type_values": [0, 1, 2, 3]}
    model = AdaptiveSignalRanker(
        d_model=48, nhead=6, candidate_layers=1, history_layers=1, cross_layers=1,
        dropout=0.0, expert_dropout=0.0,
        use_history_event_model=True, history_event_model_config=cfg,
        use_history_event_cache=True,
        use_continuation_model=True,
        continuation_model_config={
            "d_model": 32, "heads": 4, "history_layers": 1, "decoder_layers": 1,
            "max_len": 8, "pred_len": 3, "num_event_types": 256, "dropout": 0.0,
            "candidate_chunk": 4, "embedding_scale": 1.0 / 64.0,
        },
    )
    assert model.history_event_encoder is None
    assert not any(k.startswith("history_event_encoder.") for k in model.state_dict())
    assert model.expert_names == ("rel", "ui", "hist", "cat", "all", "history_event", "continuation")
    assert model.expert_history_event[0].in_features == 32
    b, m, h = 2, 4, 3
    args = dict(
        item_vecs=torch.randn(b, m, 128), item_emb_present=torch.ones(b, m, dtype=torch.bool),
        categories=torch.randint(1, 10, (b, m)), numeric=torch.randn(b, m, NUM_NUMERIC_FEATURES),
        candidate_mask=torch.ones(b, m, dtype=torch.bool), user_vecs=torch.randn(b, 128),
        hist_vecs=torch.randn(b, h, 128), hist_categories=torch.randint(1, 10, (b, h)),
        hist_events=torch.randint(1, 10, (b, h)), hist_sources=torch.randint(1, 5, (b, h)),
        hist_emb_present=torch.ones(b, h, dtype=torch.bool), history_mask=torch.ones(b, h, dtype=torch.bool),
        history_event_embeddings=torch.randn(b, m, 32, dtype=torch.float16),
    )
    model.train()
    out = model(**args, return_aux=True)
    score = out["scores"]
    assert score.shape == (b, m) and torch.isfinite(score).all()
    assert out["expert_scores"].shape == (b, m, 7)
    assert out["continuation_logits"].shape == (b, m, 3, 256)
    score.sum().backward()
    assert model.expert_history_event[0].weight.grad is not None
    assert all(p.requires_grad for p in model.expert_history_event.parameters())


if __name__ == "__main__":
    import tempfile
    with tempfile.TemporaryDirectory() as d:
        test_store_lookup_and_order(Path(d))
    test_collate_cached_embeddings()
    test_ranker_uses_cache_without_instantiating_encoder()
    print("history-event cache tests passed")
