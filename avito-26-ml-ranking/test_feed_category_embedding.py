"""Feed-level next-category encoder: pretrain --target category (shared query), extractor, cache store, ranker expert."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
import torch

import pretrain_history_events as ph
from history_event_cache import FEED_CAT_CARDINALITY, FEED_UNSEEN_LOGP, FeedEmbeddingStore
from history_event_encoder import HistoryEventCandidateEncoder, HistoryFeedEncoder
from model import AdaptiveSignalRanker
from ranking_data import EMBED_DIM, NUM_NUMERIC_FEATURES, collate_feeds
from test_history_event_cache import _feed
from train_transformer import load_ranker_warm_start  # noqa: F401  (import check only)


def _model(shared=True, max_len=12, d=24):
    torch.manual_seed(1)
    return ph.HistoryEventTypeModel(n_classes=5, d_model=d, encoder_layers=2, decoder_layers=2, heads=4, max_len=max_len,
                                    dropout=0.0, shared_query=shared).eval()


def _hist(b=3, n=7, seed=2):
    g = torch.Generator().manual_seed(seed)
    return dict(
        vec=torch.randn(b, n, ph.EMBED_DIM, generator=g) * 0.3, cat=torch.randint(0, 20, (b, n), generator=g),
        typ=torch.randint(0, 6, (b, n), generator=g), src=torch.randint(0, 6, (b, n), generator=g),
        present=torch.ones(b, n, dtype=torch.bool), ext=torch.randint(0, 3, (b, n), generator=g))


def test_feed_embedding_equals_the_training_position_after_the_history():
    m = _model()
    h = _hist(b=3, n=7)
    lengths = torch.tensor([7, 4, 0])
    with torch.no_grad():
        z = m.predict_feed_embeddings(h["vec"], h["cat"], h["typ"], h["src"], h["present"], lengths, history_ext=h["ext"])
        # the training forward over [history..., anything] decodes position n from memory BOS + events < n
        for row, n in enumerate(lengths.tolist()):
            sl = slice(0, n + 1)
            ref = m.forward_embeddings(h["vec"][row:row + 1, sl] if n + 1 <= 7 else h["vec"][row:row + 1],
                                       h["cat"][row:row + 1, sl], h["typ"][row:row + 1, sl], h["src"][row:row + 1, sl],
                                       h["present"][row:row + 1, sl], lengths=torch.tensor([min(n + 1, 7)]),
                                       ext=h["ext"][row:row + 1, sl])
            if n + 1 <= 7:
                assert torch.allclose(ref[0, n], z[row], atol=1e-5), (row, n)


def test_shared_query_has_no_target_information():
    m = _model()
    h = _hist(b=2, n=6)
    lengths = torch.full((2,), 6)
    with torch.no_grad():
        base = m.forward_embeddings(h["vec"], h["cat"], h["typ"], h["src"], h["present"], lengths=lengths, ext=h["ext"])
        # change every field of the LAST event: the state that predicts it (position 5) must not move,
        h2 = {k: v.clone() for k, v in h.items()}
        h2["cat"][:, 5] = (h2["cat"][:, 5] + 7) % 20
        h2["vec"][:, 5] += 1.0
        h2["typ"][:, 5] = (h2["typ"][:, 5] + 1) % 6
        h2["src"][:, 5] = (h2["src"][:, 5] + 1) % 6
        moved = m.forward_embeddings(h2["vec"], h2["cat"], h2["typ"], h2["src"], h2["present"], lengths=lengths, ext=h2["ext"])
    assert torch.allclose(base[:, 5], moved[:, 5], atol=1e-6)
    assert torch.allclose(base[:, :5], moved[:, :5], atol=1e-6)          # earlier targets never see later events
    # whereas the candidate-conditioned model does see the target item/category in its query
    mc = _model(shared=False)
    with torch.no_grad():
        a = mc.forward_embeddings(h["vec"], h["cat"], h["typ"], h["src"], h["present"], lengths=lengths, ext=h["ext"])
        b = mc.forward_embeddings(h2["vec"], h2["cat"], h2["typ"], h2["src"], h2["present"], lengths=lengths, ext=h2["ext"])
    assert not torch.allclose(a[:, 5], b[:, 5], atol=1e-4)


def test_feed_embedding_is_padding_and_batch_independent():
    m = _model()
    h = _hist(b=2, n=7)
    with torch.no_grad():
        both = m.predict_feed_embeddings(h["vec"], h["cat"], h["typ"], h["src"], h["present"], torch.tensor([5, 7]), history_ext=h["ext"])
        one = m.predict_feed_embeddings(h["vec"][:1, :5], h["cat"][:1, :5], h["typ"][:1, :5], h["src"][:1, :5],
                                        h["present"][:1, :5], torch.tensor([5]), history_ext=h["ext"][:1, :5])
    assert torch.allclose(both[0], one[0], atol=1e-5)
    with pytest.raises(RuntimeError, match="shared_query"):
        _model(shared=False).predict_feed_embeddings(h["vec"], h["cat"], h["typ"], h["src"], h["present"], torch.tensor([5, 7]))


def test_category_target_labels_and_masks():
    m = _model()
    h = _hist(b=2, n=5)
    cat = h["cat"].clone()
    cat[0, 2] = -1                                                        # missing category is unknown, not class 0
    ext = torch.zeros_like(h["ext"]); ext[1, 3] = 1                       # extension events are context only
    prior = torch.zeros_like(ext); prior[1, 1] = 1
    lookup = torch.full((ph.RAW_CARDINALITY,), -1, dtype=torch.long)
    lookup[torch.arange(0, 20)] = torch.arange(0, 20) % 5                 # pretend 20 raw categories map to 5 classes
    batch = (h["vec"], cat, h["typ"], h["src"], h["present"], ext, prior, torch.tensor([5, 5]))
    logits, y, valid = ph.position_targets(m, batch, lookup, drop_prior_candidates=True, target="category")
    assert logits.shape == (2, 5, 5)
    assert y[0, 2].item() == -1 and not valid[0, 2]
    assert valid[0, 1] and valid[0, 4] and not valid[0, 0]                # t >= 1 only
    assert not valid[1, 3] and not valid[1, 1]                            # extension event / prior candidate
    _, _, valid_eval = ph.position_targets(m, batch, lookup, drop_prior_candidates=False, target="category")
    assert valid_eval[1, 1]


def test_candidate_encoder_rejects_shared_query_checkpoint_and_feed_encoder_needs_it():
    m = _model(shared=True, max_len=12, d=24)
    payload = {"model": m.state_dict(), "type_values": np.arange(5, dtype=np.int16), "config": {
        "d_model": 24, "layers": 2, "encoder_layers": 2, "decoder_layers": 2, "heads": 4, "max_len": 12, "dropout": 0.0,
        "n_classes": 5, "architecture": ph.HistoryEventTypeModel.ARCHITECTURE, "embedding_scale": 1 / 64,
        "label": "category", "shared_query": True}}
    cfg = HistoryEventCandidateEncoder.config_from_checkpoint(payload)
    assert cfg["shared_query"] is True and cfg["label"] == "category"
    enc = HistoryFeedEncoder(cfg)
    enc.load_checkpoint(payload)
    b, n = 2, 6
    kw = dict(history_vecs=torch.randint(-60, 60, (b, n, EMBED_DIM)).float(), history_categories=torch.randint(0, 5, (b, n)),
              history_events=torch.randint(0, 5, (b, n)), history_sources=torch.randint(0, 5, (b, n)),
              history_mask=torch.tensor([[1] * 6, [1] * 3 + [0] * 3], dtype=torch.bool),
              history_embedding_present=torch.ones(b, n, dtype=torch.bool))
    z, logits = enc(**kw)
    assert z.shape == (2, 24) and logits.shape == (2, 5)
    cand = HistoryEventCandidateEncoder(cfg)
    with pytest.raises(ValueError, match="feed-level"):
        cand(**kw, candidate_vecs=torch.zeros(b, 2, EMBED_DIM), candidate_categories=torch.zeros(b, 2, dtype=torch.long),
             candidate_mask=torch.ones(b, 2, dtype=torch.bool), candidate_embedding_present=torch.ones(b, 2, dtype=torch.bool))
    plain = dict(cfg, shared_query=False)
    with pytest.raises(ValueError, match="shared_query"):
        HistoryFeedEncoder(plain)
    with pytest.raises(ValueError, match="shared_query"):          # state dict of a different mode must not load silently
        other = HistoryEventCandidateEncoder(plain)
        other.load_checkpoint(payload)


# ---------------------------------------------------------------------------------------------------- extractor + store
def _write_dataset(root: Path, n_feeds=7):
    emb = np.random.default_rng(0).integers(-60, 60, size=(40, EMBED_DIM)).astype(np.int8)
    d = root / "train" / "item_embeddings"
    d.mkdir(parents=True)
    (d / "data.meta").write_text(json.dumps({"shape": list(emb.shape), "dtype": "int8", "order": "C"}))
    emb.tofile(d / "data.memmap")
    rng = np.random.default_rng(1)
    rows = []
    for f in range(n_feeds):
        m, h = 3, int(rng.integers(0, 9))
        rows.append({
            "feed_id": 100 + 3 * ((f * 5) % n_feeds), "timestamp": 1000 + f, "user_id": f % 3,
            "category_id": rng.integers(1, 6, m).tolist(), "f1": [0.1] * m, "f2": [0.2] * m, "f3": [0.3] * m,
            "f4": [0.4] * m, "f5": [0.5] * m, "item_id__embedding_idx": rng.integers(0, 40, m).tolist(),
            "item_id": rng.integers(1000, 2000, m).tolist(), "user_embedding": [0.0] * 128,
            "history__item_id": rng.integers(1000, 2000, h).tolist(), "history__category_id": rng.integers(1, 6, h).tolist(),
            "history__event_type": rng.integers(1, 5, h).tolist(), "history__event_source": rng.integers(1, 4, h).tolist(),
            "history__item_id__embedding_idx": rng.integers(0, 40, h).tolist()})
    p = root / "train" / "impressions"
    p.mkdir(parents=True)
    pq.write_table(pa.Table.from_pylist(rows), p / "part-00000.parquet", row_group_size=4)
    return rows


def test_extract_feed_embeddings_end_to_end(tmp_path):
    from extract_feed_embeddings import extract_split

    rows = _write_dataset(tmp_path / "data")
    m = _model(shared=True, max_len=12, d=24)
    types = np.asarray([1, 2, 3, 4, 5], dtype=np.int16)                       # classes = category ids
    payload = {"model": m.state_dict(), "type_values": types, "config": {
        "d_model": 24, "layers": 2, "encoder_layers": 2, "decoder_layers": 2, "heads": 4, "max_len": 12, "dropout": 0.0,
        "n_classes": 5, "architecture": ph.HistoryEventTypeModel.ARCHITECTURE, "embedding_scale": 1 / 64,
        "label": "category", "shared_query": True}}
    cfg = HistoryFeedEncoder.config_from_checkpoint(payload)
    enc = HistoryFeedEncoder(cfg)
    enc.load_checkpoint(payload)
    out = tmp_path / "cache"
    meta = extract_split(data_root=tmp_path / "data", split="train", output_root=out, encoder=enc, model_config=cfg,
                         device=torch.device("cpu"), batch_size=3, bucket_size=5, max_feeds=0, amp="none", overwrite=False,
                         max_history_events=0)
    assert meta["complete"] and meta["num_feeds"] == len(rows)
    store = FeedEmbeddingStore(out, "train", source_data_root=tmp_path / "data")
    table = np.fromfile(tmp_path / "data" / "train" / "item_embeddings" / "data.memmap", dtype=np.int8).reshape(-1, EMBED_DIM)
    for r in rows:
        z, lp = store.lookup_feed(r["feed_id"])
        h = len(r["history__item_id"])
        # reference: the model directly on this feed's history (newest first -> chronological)
        idx = np.asarray(r["history__item_id__embedding_idx"], dtype=np.int64)[::-1].copy()
        vec = torch.from_numpy(table[idx].astype(np.float32) / 64.0)[None] if h else torch.zeros(1, 1, EMBED_DIM)
        col = lambda k: torch.as_tensor(np.asarray(r[k], dtype=np.int64)[::-1].copy())[None] if h else torch.zeros(1, 1, dtype=torch.long)
        with torch.no_grad():
            ref_z, ref_logits = enc.backbone.predict_feed(
                vec, col("history__category_id"), col("history__event_type"), col("history__event_source"),
                torch.ones(1, max(h, 1), dtype=torch.bool), torch.tensor([h]))
        assert np.allclose(z.astype(np.float32), ref_z[0].numpy(), atol=2e-3), r["feed_id"]
        lp = lp.astype(np.float32)
        assert lp.shape == (FEED_CAT_CARDINALITY,)
        assert np.allclose(lp[types], torch.log_softmax(ref_logits[0], -1).numpy(), atol=2e-2)
        assert np.all(lp[[0, 6, 100, 255]] == FEED_UNSEEN_LOGP)                  # not a class of the head
        assert abs(np.exp(lp[types]).sum() - 1.0) < 1e-2
    with pytest.raises(KeyError):
        store.lookup_feed(5)
    with pytest.raises(FileExistsError):
        extract_split(data_root=tmp_path / "data", split="train", output_root=out, encoder=enc, model_config=cfg,
                      device=torch.device("cpu"), batch_size=3, bucket_size=5, max_feeds=0, amp="none", overwrite=False)


def test_store_rejects_candidate_cache_and_partial_cache(tmp_path):
    d = tmp_path / "c" / "train"
    d.mkdir(parents=True)
    (d / "meta.json").write_text(json.dumps({"cache_version": 2, "complete": True}))
    with pytest.raises(ValueError, match="not a feed-embedding cache"):
        FeedEmbeddingStore(tmp_path / "c", "train")


# ---------------------------------------------------------------------------------------------------- ranker expert
CFG = {"d_model": 32, "n_classes": 4, "type_values": [0, 1, 2, 3]}


def _ranker(**kw):
    torch.manual_seed(3)
    return AdaptiveSignalRanker(d_model=48, nhead=6, candidate_layers=1, history_layers=1, cross_layers=1, dropout=0.0,
                                expert_dropout=0.0, use_feed_cache=True, feed_embedding_dim=24, **kw)


def _batch(b=2, m=5, h=3):
    torch.manual_seed(5)
    return dict(
        item_vecs=torch.randn(b, m, 128), item_emb_present=torch.ones(b, m, dtype=torch.bool),
        categories=torch.randint(1, 6, (b, m)), numeric=torch.randn(b, m, NUM_NUMERIC_FEATURES),
        candidate_mask=torch.ones(b, m, dtype=torch.bool), user_vecs=torch.randn(b, 128),
        hist_vecs=torch.randn(b, h, 128), hist_categories=torch.randint(1, 10, (b, h)),
        hist_events=torch.randint(1, 10, (b, h)), hist_sources=torch.randint(1, 5, (b, h)),
        hist_emb_present=torch.ones(b, h, dtype=torch.bool), history_mask=torch.ones(b, h, dtype=torch.bool),
        feed_embeddings=torch.randn(b, 24, dtype=torch.float16),
        feed_cat_logp=torch.log_softmax(torch.randn(b, 256), -1).to(torch.float16))


def test_feedcat_expert_is_last_trainable_and_validates_inputs():
    model = _ranker()
    assert model.expert_names == ("rel", "ui", "hist", "cat", "all", "feedcat")
    out = model.train()(**_batch(), return_aux=True)
    assert out["gates"].shape == (2, 5, 6)
    out["scores"].sum().backward()
    assert torch.isfinite(model.expert_feedcat[0].weight.grad).all() and model.expert_feedcat[0].weight.grad.abs().sum() > 0
    assert model.feed_proj[1].weight.grad is not None
    bad = _batch(); bad.pop("feed_cat_logp")
    with pytest.raises(ValueError, match="feed_embeddings and feed_cat_logp"):
        model(**bad)
    bad = _batch(); bad["feed_embeddings"] = torch.randn(2, 25)
    with pytest.raises(ValueError, match="do not match"):
        model(**bad)
    with pytest.raises(ValueError):
        AdaptiveSignalRanker(use_feed_cache=True, feed_embedding_dim=0)


def test_feedcat_order_with_all_optional_experts_and_candidate_permutation_equivariance():
    model = AdaptiveSignalRanker(d_model=48, nhead=6, candidate_layers=1, history_layers=1, cross_layers=1, dropout=0.0,
                                 expert_dropout=0.0, use_history_source_cache=True, history_source_embedding_dim=8,
                                 use_future_expert=True, use_feed_cache=True, feed_embedding_dim=24)
    assert model.expert_names[-3:] == ("history_source", "future", "feedcat")
    model = _ranker().eval()
    b = _batch()
    perm = torch.tensor([3, 0, 4, 1, 2])
    bp = dict(b)
    for k in ("item_vecs", "item_emb_present", "categories", "numeric", "candidate_mask"):
        bp[k] = b[k][:, perm]
    with torch.no_grad():
        s, sp = model(**b), model(**bp)
    assert torch.allclose(s[:, perm], sp, atol=1e-4)


def test_feedcat_scores_follow_the_predicted_category_distribution():
    model = _ranker().eval()
    b = _batch(b=1, m=4)
    b["categories"] = torch.tensor([[1, 2, 3, 4]])
    outs = []
    for fav in (1, 4):
        lp = torch.full((1, 256), -12.0); lp[0, fav] = -0.01
        bb = dict(b); bb["feed_cat_logp"] = lp.to(torch.float16)
        with torch.no_grad():
            outs.append(model(**bb, return_aux=True)["expert_scores"][0, :, -1])
        assert outs[-1].shape == (4,)
    assert not torch.allclose(outs[0], outs[1])
    # train the expert score head briefly to prefer the predicted category: it must be learnable from these inputs
    model.train()
    opt = torch.optim.Adam(model.parameters(), lr=3e-3)
    for _ in range(150):
        fav = int(torch.randint(1, 5, (1,)))
        lp = torch.full((1, 256), -12.0); lp[0, fav] = -0.01
        bb = dict(b); bb["feed_cat_logp"] = lp.to(torch.float16)
        es = model(**bb, return_aux=True)["expert_scores"][0, :, -1]
        loss = torch.nn.functional.cross_entropy(es[None], torch.tensor([fav - 1]))
        opt.zero_grad(); loss.backward(); opt.step()
    model.eval()
    hits = 0
    for fav in range(1, 5):
        lp = torch.full((1, 256), -12.0); lp[0, fav] = -0.01
        bb = dict(b); bb["feed_cat_logp"] = lp.to(torch.float16)
        with torch.no_grad():
            hits += int(model(**bb, return_aux=True)["expert_scores"][0, :, -1].argmax().item() == fav - 1)
    assert hits >= 3


def test_collate_carries_feed_embeddings_and_warm_start_appends_expert(tmp_path):
    f1, f2 = _feed(1, 2, 1.0), _feed(2, 3, 2.0)
    for f, v in ((f1, 3), (f2, 4)):
        f["feed_embedding"] = np.full(24, v, dtype=np.float16)
        f["feed_cat_logp"] = np.full(256, -v, dtype=np.float16)
    batch = collate_feeds([f1, f2])
    assert batch["feed_embeddings"].shape == (2, 24) and torch.all(batch["feed_embeddings"][1] == 4)
    assert batch["feed_cat_logp"].shape == (2, 256) and torch.all(batch["feed_cat_logp"][0] == -3)
    f3 = _feed(3, 2, 1.0)
    with pytest.raises(ValueError, match="Mixed batch"):
        collate_feeds([f1, f3])
    # warm start: a ranker without the feed expert initialises the one with it (new experts' layers may be missing)
    base = AdaptiveSignalRanker(d_model=48, nhead=6, candidate_layers=1, history_layers=1, cross_layers=1, dropout=0.0)
    path = tmp_path / "base.pt"
    torch.save({"model_state": base.state_dict(), "model_config": {}}, path)
    new = _ranker()
    new._warm_start_config = {}
    info = load_ranker_warm_start(new, path)
    assert info["new"] > 0
