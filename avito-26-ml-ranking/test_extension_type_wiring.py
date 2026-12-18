"""extension_type is carried from the store to every consumer of the history (ranker, online/offline event encoder)."""
from __future__ import annotations

import numpy as np
import torch

import ranking_data as rd
from history_event_encoder import HistoryEventCandidateEncoder
from history_event_extraction import predict_candidate_embeddings_shared_kv
from model import AdaptiveSignalRanker
from test_history_event_extraction import make_batch, make_encoder


def test_collate_carries_extension_type_and_defaults_to_own_events():
    base = {
        "feed_id": 10,
        "item_ids": np.asarray([1, 2]), "item_vecs": np.zeros((2, 128), np.float32),
        "item_emb_present": np.asarray([True, False]), "categories": np.asarray([3, 4]),
        "numeric": np.zeros((2, rd.NUM_NUMERIC_FEATURES), np.float32),
        "user_vec": np.zeros(128, np.float32),
        "hist_item_ids": np.asarray([9, 8, 7]), "hist_vecs": np.zeros((3, 128), np.float32),
        "hist_emb_present": np.asarray([True, True, True]),
        "hist_categories": np.asarray([4, 3, 2]), "hist_events": np.asarray([1, 2, 3]),
        "hist_sources": np.asarray([0, 1, 2]),
    }
    with_ext = dict(base, hist_extension=np.asarray([0, 1, 2]))
    batch = rd.collate_feeds([with_ext, base])
    assert batch["hist_extension"].tolist() == [[0, 1, 2], [0, 0, 0]]


def test_encoder_extraction_and_online_paths_agree_with_extension_type():
    enc = make_encoder()
    enc.backbone.ext_emb.weight.data.normal_()   # a trained table; zero-init would hide the feature
    batch = make_batch()
    b, h = batch["history_mask"].shape
    # newest-first, as in the store: the OLDEST (last) valid events are the extensions
    batch["history_extension_type"] = torch.tensor([[0, 0, 1, 1, 2, 2], [0, 1, 1, 2, 0, 0], [0, 0, 0, 0, 0, 0]])
    with torch.inference_mode():
        online = enc(**batch)
        shared = predict_candidate_embeddings_shared_kv(enc, batch, candidate_chunk_size=4)
        no_ext = enc(**{k: v for k, v in batch.items() if k != "history_extension_type"})
    torch.testing.assert_close(online, shared, atol=2e-5, rtol=2e-5)
    assert not torch.allclose(online[:2], no_ext[:2])      # feature is used
    torch.testing.assert_close(online[2], no_ext[2])       # row 3 has only own events -> unchanged


def test_ranker_history_extension_is_zero_init_neutral_and_old_checkpoints_load():
    torch.manual_seed(0)
    model = AdaptiveSignalRanker(d_model=48, nhead=6, candidate_layers=1, history_layers=1, cross_layers=1,
                                 dropout=0.0, expert_dropout=0.0).eval()
    b, m, h = 2, 4, 5
    kw = dict(
        item_vecs=torch.randn(b, m, 128), categories=torch.randint(1, 8, (b, m)),
        numeric=torch.randn(b, m, rd.NUM_NUMERIC_FEATURES), candidate_mask=torch.ones(b, m, dtype=torch.bool),
        user_vecs=torch.randn(b, 128), hist_vecs=torch.randn(b, h, 128), hist_categories=torch.randint(1, 8, (b, h)),
        hist_events=torch.randint(1, 5, (b, h)), hist_sources=torch.randint(1, 4, (b, h)),
        history_mask=torch.ones(b, h, dtype=torch.bool),
    )
    ext = torch.tensor([[0, 0, 1, 2, 2], [0, 0, 0, 0, 0]])
    with torch.no_grad():
        base = model(**kw)
        torch.testing.assert_close(model(**kw, hist_extension=ext), base)       # zero-init
        model.hist_extension_emb.weight.normal_()
        model.hist_extension_emb.weight[0].zero_()   # type 0 stays neutral, so an all-own row must not change
        changed = model(**kw, hist_extension=ext)
        assert not torch.allclose(changed[0], base[0])
        torch.testing.assert_close(changed[1], base[1])                          # only own events -> unchanged
    # an old checkpoint (no hist_extension_emb) is accepted by predict.load_model's tolerance rule
    state = {k: v for k, v in model.state_dict().items() if k != "hist_extension_emb.weight"}
    fresh = AdaptiveSignalRanker(d_model=48, nhead=6, candidate_layers=1, history_layers=1, cross_layers=1)
    missing, unexpected = fresh.load_state_dict(state, strict=False)
    assert missing == ["hist_extension_emb.weight"] and not unexpected


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn(); print("ok", name)
