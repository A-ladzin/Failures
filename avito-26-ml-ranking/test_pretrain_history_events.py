"""Small CPU tests for candidate-conditioned history event-type pretraining."""
from __future__ import annotations

import numpy as np
import torch

from pretrain_history_events import (
    EMBED_DIM,
    HistoryEventTypeModel,
    gather_vecs,
    pad_hist,
    _majority_baseline,
    apply_train_tail_holdout_mask,
    warm_start_shared_encoder,
)


class _ArrowValues:
    def __init__(self, values):
        self.values = np.asarray(values)

    def to_numpy(self, zero_copy_only=False):
        return self.values


class _FakeListColumn:
    def __init__(self, rows):
        self.rows = [np.asarray(row) for row in rows]

    def value_lengths(self):
        return _ArrowValues([len(row) for row in self.rows])

    def flatten(self):
        if not self.rows:
            values = np.empty(0, dtype=np.int64)
        else:
            values = np.concatenate(self.rows) if any(len(x) for x in self.rows) else np.empty(0, dtype=np.int64)
        return _ArrowValues(values)


def test_pad_hist_chronology_and_alignment():
    cols = [
        _FakeListColumn([[4, 3, 2, 1], [7, 6], []]),
        _FakeListColumn([[14, 13, 12, 11], [17, 16], []]),
        _FakeListColumn([[24, 23, 22, 21], [27, 26], []]),
        _FakeListColumn([[104, 103, 102, 101], [107, 106], []]),
    ]
    out, lengths = pad_hist(cols, max_len=3)
    assert lengths.tolist() == [3, 2, 0]
    assert out[0].tolist() == [[2, 3, 4], [6, 7, -1], [-1, -1, -1]]
    assert out[1].tolist() == [[12, 13, 14], [16, 17, -1], [-1, -1, -1]]
    assert out[3].tolist() == [[102, 103, 104], [106, 107, -1], [-1, -1, -1]]


def test_pad_hist_rejects_misaligned_columns():
    cols = [_FakeListColumn([[1, 2], [3]]), _FakeListColumn([[4], [5]])]
    try:
        pad_hist(cols, max_len=4)
    except ValueError as exc:
        assert "misaligned" in str(exc)
    else:
        raise AssertionError("Expected misaligned history columns to raise")


def test_gather_vecs_and_missing_embedding_flag():
    table = np.arange(5 * EMBED_DIM, dtype=np.int8).reshape(5, EMBED_DIM)
    idx = np.asarray([[2, -1], [4, 1]], dtype=np.int32)
    vec, present = gather_vecs(table, idx)
    assert present.tolist() == [[True, False], [True, True]]
    np.testing.assert_allclose(vec[0, 0], table[2].astype(np.float32) / 64.0)
    np.testing.assert_allclose(vec[0, 1], np.zeros(EMBED_DIM, dtype=np.float32))


def test_causal_state_does_not_see_target_or_future_event():
    torch.manual_seed(7)
    model = HistoryEventTypeModel(
        n_classes=4, d_model=48, layers=2, heads=4, max_len=8, dropout=0.0
    ).eval()
    b, length = 2, 8
    vec = torch.randn(b, length, EMBED_DIM)
    cat = torch.randint(0, 32, (b, length))
    typ = torch.randint(0, 8, (b, length))
    src = torch.randint(0, 6, (b, length))
    present = torch.ones(b, length, dtype=torch.bool)

    with torch.no_grad():
        h1 = model.encode(vec, cat, typ, src, present)
        vec2, cat2, typ2, src2, present2 = vec.clone(), cat.clone(), typ.clone(), src.clone(), present.clone()
        target_t = 4
        # Change the target and every later event. The pre-target state at
        # position target_t must remain byte-close to the original state.
        vec2[:, target_t + 1:] = torch.randn_like(vec2[:, target_t + 1:]) * 10
        cat2[:, target_t + 1:] = (cat2[:, target_t + 1:] + 11) % 32
        typ2[:, target_t:] = (typ2[:, target_t:] + 3) % 8
        src2[:, target_t:] = (src2[:, target_t:] + 2) % 6
        present2[:, target_t:] = False
        h2 = model.encode(vec2, cat2, typ2, src2, present2)
        torch.testing.assert_close(h1[:, target_t], h2[:, target_t], rtol=1e-5, atol=1e-6)
        # State at t+1 may see event t, so the change must propagate there.
        assert not torch.allclose(h1[:, target_t + 1], h2[:, target_t + 1])


def test_explicit_lengths_keep_real_events_with_missing_category():
    torch.manual_seed(15)
    model = HistoryEventTypeModel(
        n_classes=3, d_model=48, layers=1, heads=4, max_len=5, dropout=0.0
    ).eval()
    vec = torch.randn(2, 5, EMBED_DIM)
    cat = torch.tensor([[2, -1, 4, -1, -1], [1, 3, -1, -1, -1]])
    typ = torch.randint(0, 5, (2, 5))
    src = torch.randint(0, 4, (2, 5))
    present = torch.ones(2, 5, dtype=torch.bool)
    lengths = torch.tensor([3, 2])
    with torch.no_grad():
        z = model.forward_embeddings(vec, cat, typ, src, present, lengths=lengths)
        # Event at position 1 is real even though category is missing. Changing
        # its event type/source must change the subsequent prefix memory.
        typ2, src2 = typ.clone(), src.clone()
        typ2[0, 1] = (typ2[0, 1] + 1) % 5
        src2[0, 1] = (src2[0, 1] + 1) % 4
        z2 = model.forward_embeddings(vec, cat, typ2, src2, present, lengths=lengths)
    assert torch.isfinite(z).all()
    assert not torch.allclose(z[0, 2], z2[0, 2])
    torch.testing.assert_close(z[0, 0], z2[0, 0])


def test_query_uses_only_candidate_fields_and_forward_shape():
    torch.manual_seed(3)
    model = HistoryEventTypeModel(
        n_classes=5, d_model=48, layers=1, heads=4, max_len=6, dropout=0.0
    ).eval()
    b, length = 3, 6
    vec = torch.randn(b, length, EMBED_DIM)
    cat = torch.randint(0, 32, (b, length))
    typ = torch.randint(0, 8, (b, length))
    src = torch.randint(0, 6, (b, length))
    present = torch.ones(b, length, dtype=torch.bool)
    with torch.no_grad():
        logits = model(vec, cat, typ, src, present)
        q1 = model.query(vec, cat, present)
        # Changing event_type/event_source does not enter the query API.
        q2 = model.query(vec, cat, present)
    assert logits.shape == (b, length, 5)
    torch.testing.assert_close(q1, q2)


def test_cross_attention_embedding_is_causal_and_target_type_is_not_input():
    torch.manual_seed(23)
    model = HistoryEventTypeModel(
        n_classes=4, d_model=48, layers=2, heads=4, max_len=8, dropout=0.0
    ).eval()
    b, length = 2, 8
    vec = torch.randn(b, length, EMBED_DIM)
    cat = torch.randint(0, 32, (b, length))
    typ = torch.randint(0, 8, (b, length))
    src = torch.randint(0, 6, (b, length))
    present = torch.ones(b, length, dtype=torch.bool)
    target_t = 4
    with torch.no_grad():
        z1 = model.forward_embeddings(vec, cat, typ, src, present)
        vec2, cat2, typ2, src2, present2 = vec.clone(), cat.clone(), typ.clone(), src.clone(), present.clone()
        # Mutate the target's item/category as well as event type/source. Only
        # the query's own item/category are expected to affect z_t; past must be unchanged.
        typ2[:, target_t:] = (typ2[:, target_t:] + 3) % 8
        src2[:, target_t:] = (src2[:, target_t:] + 2) % 6
        z_type = model.forward_embeddings(vec, cat, typ2, src2, present)
        torch.testing.assert_close(z1[:, target_t], z_type[:, target_t], rtol=1e-5, atol=1e-6)
        vec2[:, target_t + 1:] = torch.randn_like(vec2[:, target_t + 1:]) * 10
        cat2[:, target_t + 1:] = (cat2[:, target_t + 1:] + 11) % 32
        z2 = model.forward_embeddings(vec2, cat2, typ2, src2, present2)
        torch.testing.assert_close(z1[:, target_t], z2[:, target_t], rtol=1e-5, atol=1e-6)
        assert not torch.allclose(z1[:, target_t + 1], z2[:, target_t + 1])
        logits = model(vec, cat, typ, src, present)
        torch.testing.assert_close(logits, model.classify(z1))
    assert logits.shape == (b, length, 4)


def test_predict_candidates_uses_all_and_only_valid_history_prefix():
    torch.manual_seed(9)
    model = HistoryEventTypeModel(
        n_classes=3, d_model=48, layers=1, heads=4, max_len=8, dropout=0.0
    ).eval()
    b, hlen, m = 2, 6, 4
    hvec = torch.randn(b, hlen, EMBED_DIM)
    hcat = torch.randint(0, 32, (b, hlen))
    htyp = torch.randint(0, 8, (b, hlen))
    hsrc = torch.randint(0, 6, (b, hlen))
    hp = torch.ones(b, hlen, dtype=torch.bool)
    lengths = torch.tensor([6, 3])
    cvec = torch.randn(b, m, EMBED_DIM)
    ccat = torch.randint(0, 32, (b, m))
    cp = torch.ones(b, m, dtype=torch.bool)
    with torch.no_grad():
        logits = model.predict_candidates(hvec, hcat, htyp, hsrc, hp, lengths, cvec, ccat, cp)
        z = model.predict_candidate_embeddings(hvec, hcat, htyp, hsrc, hp, lengths, cvec, ccat, cp)
        # Each candidate must behave exactly like the next autoregressive
        # target token appended after its own (unpadded) history.
        for bi in range(b):
            n = int(lengths[bi])
            for cj in range(m):
                ext_vec = torch.cat([hvec[bi:bi+1, :n], cvec[bi:bi+1, cj:cj+1]], dim=1)
                ext_cat = torch.cat([hcat[bi:bi+1, :n], ccat[bi:bi+1, cj:cj+1]], dim=1)
                ext_typ = torch.cat([htyp[bi:bi+1, :n], torch.zeros((1, 1), dtype=torch.long)], dim=1)
                ext_src = torch.cat([hsrc[bi:bi+1, :n], torch.zeros((1, 1), dtype=torch.long)], dim=1)
                ext_present = torch.cat([hp[bi:bi+1, :n], cp[bi:bi+1, cj:cj+1]], dim=1)
                z_next = model.forward_embeddings(ext_vec, ext_cat, ext_typ, ext_src, ext_present)[:, n]
                torch.testing.assert_close(z[bi:bi+1, cj], z_next, rtol=1e-5, atol=1e-6)
    assert logits.shape == (b, m, 3)
    torch.testing.assert_close(logits, model.classify(z))


def test_pretraining_cross_attention_receives_gradients():
    torch.manual_seed(31)
    model = HistoryEventTypeModel(
        n_classes=6, d_model=48, layers=1, heads=4, max_len=6, dropout=0.0
    ).train()
    b, length = 3, 6
    vec = torch.randn(b, length, EMBED_DIM)
    cat = torch.randint(0, 32, (b, length))
    typ = torch.randint(0, 8, (b, length))
    src = torch.randint(0, 6, (b, length))
    present = torch.ones(b, length, dtype=torch.bool)
    logits = model(vec, cat, typ, src, present)
    loss = logits[:, 1:].float().square().mean()
    loss.backward()
    for name in (
        "encoder.layers.0.self_attn.q_proj.weight",
        "encoder.layers.0.self_attn.k_proj.weight",
        "encoder.layers.0.self_attn.v_proj.weight",
        "encoder.layers.0.attn_gate.weight",
        "decoder.layers.0.self_block.self_attn.q_proj.weight",
        "decoder.layers.0.cross_block.cross_attn.k_proj.weight",
        "decoder.layers.0.cross_block.cross_gate.weight",
        "decoder.layers.0.cross_block.ffn.w12.weight",
        "classifier.weight",
    ):
        param = dict(model.named_parameters())[name]
        assert param.grad is not None and torch.isfinite(param.grad).all()
        assert param.grad.abs().sum() > 0


def test_encoder_decoder_depth_gated_attention_and_swiglu():
    from pretrain_history_events import (
        GatedCrossAttentionBlock, GatedDecoderSelfAttention, GatedSelfAttentionBlock, SwiGLUFFN,
    )
    model = HistoryEventTypeModel(
        n_classes=4, d_model=48, layers=4, encoder_layers=3, decoder_layers=2,
        heads=4, max_len=8, dropout=0.0,
    )
    assert model.ARCHITECTURE == "causal_history_transformer_encdec_rope_v5_ext"
    assert len(model.encoder.layers) == 3
    assert len(model.decoder.layers) == 2
    assert isinstance(model.encoder.layers[0], GatedSelfAttentionBlock)
    assert isinstance(model.decoder.layers[0]["self_block"], GatedDecoderSelfAttention)
    assert isinstance(model.decoder.layers[0]["cross_block"], GatedCrossAttentionBlock)
    assert isinstance(model.encoder.layers[0].ffn, SwiGLUFFN)
    assert isinstance(model.decoder.layers[0]["cross_block"].ffn, SwiGLUFFN)


def test_warm_start_maps_legacy_encoder_weights_but_not_old_ffn_or_classifier():
    torch.manual_seed(61)
    model = HistoryEventTypeModel(
        n_classes=5, d_model=48, layers=2, heads=4, max_len=8, dropout=0.0
    )
    own = model.state_dict()
    old = {}
    for name in ("item_proj", "cat_emb", "type_emb", "source_emb", "embedding_present", "query_norm"):
        for suffix in ("weight", "bias"):
            key = f"{name}.{suffix}"
            if key in own:
                old[key] = torch.full_like(own[key], 0.125)
    old["bos"] = torch.full_like(own["bos"], 0.125)
    # Old absolute position table is intentionally ignored by the RoPE model.
    old["position_emb.weight"] = torch.full((10, 48), 0.125)
    old["context_norm.weight"] = torch.full_like(own["encoder_norm.weight"], 0.125)
    old["context_norm.bias"] = torch.full_like(own["encoder_norm.bias"], 0.125)
    for i in range(2):
        prefix = f"encoder.layers.{i}."
        old[prefix + "self_attn.in_proj_weight"] = torch.full((3 * 48, 48), 0.125)
        old[prefix + "self_attn.in_proj_bias"] = torch.full((3 * 48,), 0.125)
        for suffix in ("self_attn.out_proj.weight", "self_attn.out_proj.bias",
                       "norm1.weight", "norm1.bias", "norm2.weight", "norm2.bias"):
            key = prefix + suffix
            old[key] = torch.full_like(own[key], 0.125)
    old["encoder.layers.0.linear1.weight"] = torch.randn(192, 48)  # old GELU FFN, not transferred
    old["classifier.weight"] = torch.randn_like(own["classifier.weight"])

    before_decoder = model.decoder.layers[0]["cross_block"].cross_attn.q_proj.weight.detach().clone()
    before_classifier = model.classifier.weight.detach().clone()
    loaded, reused_layers = warm_start_shared_encoder(model, old)
    assert loaded > 0 and reused_layers == 2
    torch.testing.assert_close(model.item_proj.weight, torch.full_like(model.item_proj.weight, 0.125))
    for projection in ("q_proj", "k_proj", "v_proj"):
        weight = getattr(model.encoder.layers[0].self_attn, projection).weight
        torch.testing.assert_close(weight, torch.full_like(weight, 0.125))
    # Absolute position table must not be imported into RoPE.
    assert not any("position_emb" in key for key in model.state_dict())
    torch.testing.assert_close(model.decoder.layers[0]["cross_block"].cross_attn.q_proj.weight, before_decoder)
    torch.testing.assert_close(model.classifier.weight, before_classifier)
    # An old FFN tensor cannot overwrite the new SwiGLU block.
    assert "encoder.layers.0.linear1.weight" not in model.state_dict()



def test_rope_is_relative_and_used_in_encoder_decoder_cross_attention():
    from pretrain_history_events import RotaryMultiheadAttention
    torch.manual_seed(91)
    attn = RotaryMultiheadAttention(d_model=48, heads=4, dropout=0.0).eval()
    x = torch.randn(2, 7, 48)
    pos = torch.arange(7)[None, :].expand(2, -1)
    shifted = pos + 13
    with torch.no_grad():
        y1, _ = attn(x, x, x, q_position_ids=pos, k_position_ids=pos)
        y2, _ = attn(x, x, x, q_position_ids=shifted, k_position_ids=shifted)
    torch.testing.assert_close(y1, y2, rtol=2e-5, atol=2e-6)
    model = HistoryEventTypeModel(n_classes=3, d_model=48, layers=1, heads=4,
                                  max_len=5, dropout=0.0)
    assert isinstance(model.encoder.layers[0].self_attn, RotaryMultiheadAttention)
    assert isinstance(model.decoder.layers[0]["self_block"].self_attn, RotaryMultiheadAttention)
    assert isinstance(model.decoder.layers[0]["cross_block"].cross_attn, RotaryMultiheadAttention)

def test_full_max_len_history_is_a_trained_next_event_position():
    torch.manual_seed(73)
    max_len = 5
    model = HistoryEventTypeModel(
        n_classes=3, d_model=48, layers=2, heads=4, max_len=max_len, dropout=0.0
    ).eval()
    # max_len past events + one next target: this final target has a full-length context.
    h = max_len
    hist_vec = torch.randn(1, h, EMBED_DIM)
    hist_cat = torch.randint(0, 20, (1, h))
    hist_typ = torch.randint(0, 8, (1, h))
    hist_src = torch.randint(0, 6, (1, h))
    hist_present = torch.ones(1, h, dtype=torch.bool)
    cand_vec = torch.randn(1, 1, EMBED_DIM)
    cand_cat = torch.randint(0, 20, (1, 1))
    cand_present = torch.ones(1, 1, dtype=torch.bool)
    ext = model.forward_embeddings(
        torch.cat([hist_vec, cand_vec], 1), torch.cat([hist_cat, cand_cat], 1),
        torch.cat([hist_typ, torch.zeros(1, 1, dtype=torch.long)], 1),
        torch.cat([hist_src, torch.zeros(1, 1, dtype=torch.long)], 1),
        torch.cat([hist_present, cand_present], 1),
        lengths=torch.tensor([max_len + 1]),
    )
    with torch.no_grad():
        online = model.predict_candidate_embeddings(
            hist_vec, hist_cat, hist_typ, hist_src, hist_present,
            torch.tensor([max_len]), cand_vec, cand_cat, cand_present,
        )
    torch.testing.assert_close(online[:, 0], ext[:, max_len], rtol=1e-5, atol=1e-6)


def test_online_candidate_chunking_is_permutation_equivariant():
    torch.manual_seed(71)
    model = HistoryEventTypeModel(
        n_classes=4, d_model=48, layers=2, encoder_layers=2, decoder_layers=2,
        heads=4, max_len=12, dropout=0.0,
    ).eval()
    b, h, m = 2, 10, 73  # crosses the fixed 64-candidate inference chunk boundary
    hv = torch.randn(b, h, EMBED_DIM)
    hc = torch.randint(0, 30, (b, h))
    ht = torch.randint(0, 12, (b, h))
    hs = torch.randint(0, 6, (b, h))
    hp = torch.ones(b, h, dtype=torch.bool)
    lengths = torch.tensor([10, 6])
    cv = torch.randn(b, m, EMBED_DIM)
    cc = torch.randint(0, 30, (b, m))
    cp = torch.randint(0, 2, (b, m)).bool()
    cm = torch.ones(b, m, dtype=torch.bool)
    with torch.no_grad():
        z = model.predict_candidate_embeddings(hv, hc, ht, hs, hp, lengths, cv, cc, cp, cm)
        perm = torch.randperm(m)
        zp = model.predict_candidate_embeddings(hv, hc, ht, hs, hp, lengths,
                                                cv[:, perm], cc[:, perm], cp[:, perm], cm[:, perm])
    torch.testing.assert_close(zp, z[:, perm], rtol=1e-5, atol=1e-6)


def test_encoder_decoder_empty_history_is_finite():
    torch.manual_seed(53)
    model = HistoryEventTypeModel(
        n_classes=3, d_model=48, layers=2, heads=4, max_len=8, dropout=0.0
    ).eval()
    b, m, h = 2, 4, 5
    hvec = torch.zeros(b, h, EMBED_DIM)
    hcat = torch.full((b, h), -1, dtype=torch.long)
    htyp = torch.full((b, h), -1, dtype=torch.long)
    hsrc = torch.full((b, h), -1, dtype=torch.long)
    hp = torch.zeros((b, h), dtype=torch.bool)
    lengths = torch.tensor([0, 2])
    hcat[1, :2] = torch.tensor([3, 4]); htyp[1, :2] = torch.tensor([1, 2]); hsrc[1, :2] = 0
    cvec = torch.randn(b, m, EMBED_DIM)
    ccat = torch.randint(0, 30, (b, m))
    cp = torch.ones(b, m, dtype=torch.bool)
    mask = torch.ones(b, m, dtype=torch.bool)
    with torch.no_grad():
        z = model.predict_candidate_embeddings(hvec, hcat, htyp, hsrc, hp, lengths, cvec, ccat, cp, mask)
    assert z.shape == (b, m, 48)
    assert torch.isfinite(z).all()


if __name__ == "__main__":
    test_pad_hist_chronology_and_alignment()
    test_pad_hist_rejects_misaligned_columns()
    test_gather_vecs_and_missing_embedding_flag()
    test_causal_state_does_not_see_target_or_future_event()
    test_query_uses_only_candidate_fields_and_forward_shape()
    test_explicit_lengths_keep_real_events_with_missing_category()
    test_cross_attention_embedding_is_causal_and_target_type_is_not_input()
    test_predict_candidates_uses_all_and_only_valid_history_prefix()
    test_pretraining_cross_attention_receives_gradients()
    test_encoder_decoder_depth_gated_attention_and_swiglu()
    test_encoder_decoder_empty_history_is_finite()
    test_warm_start_maps_legacy_encoder_weights_but_not_old_ffn_or_classifier()
    test_online_candidate_chunking_is_permutation_equivariant()
    test_full_max_len_history_is_a_trained_next_event_position()
    print("all pretrain_history_events tests passed")


def test_majority_baseline_accepts_serialized_confusion_matrix():
    cm = [[8, 2, 0], [3, 5, 2], [1, 1, 7]]
    result = _majority_baseline(cm, majority_class=0)
    p = 10 / 29
    expected_f1 = 2 * p / (1 + p)
    assert abs(result["accuracy"] - p) < 1e-12
    assert abs(result["macro_f1"] - expected_f1 / 3) < 1e-12



def test_train_tail_holdout_mask_excludes_suffix_only_for_selected_rows():
    rows = np.asarray([10, 11, 12], dtype=np.int64)
    selected = np.zeros(20, dtype=bool)
    selected[[10, 12]] = True
    lengths = torch.tensor([20, 8, 14])
    valid = torch.ones((3, 20), dtype=torch.bool)
    pos = torch.arange(20)[None, :]
    valid &= (pos >= 1) & (pos < lengths[:, None])

    result = apply_train_tail_holdout_mask(valid, lengths, rows, selected, reserve=10)
    assert result[0].nonzero().flatten().tolist() == list(range(1, 10))
    assert result[1].nonzero().flatten().tolist() == list(range(1, 8))
    assert result[2].nonzero().flatten().tolist() == [1, 2, 3]


def test_extension_type_is_context_only_and_zero_init_is_neutral():
    from pretrain_history_events import position_targets
    torch.manual_seed(3)
    model = HistoryEventTypeModel(n_classes=4, d_model=48, layers=2, heads=4, max_len=6, dropout=0.0).eval()
    b, length = 2, 6
    vec = torch.randn(b, length, EMBED_DIM)
    cat = torch.randint(0, 32, (b, length))
    typ = torch.randint(0, 4, (b, length))
    src = torch.randint(0, 6, (b, length))
    present = torch.ones(b, length, dtype=torch.bool)
    n = torch.tensor([6, 5])
    ext = torch.tensor([[2, 2, 1, 0, 0, 0], [1, 0, 0, 0, 0, 0]])
    with torch.no_grad():
        # Fresh model: the zero-initialised table changes nothing.
        base = model(vec, cat, typ, src, present, lengths=n)
        torch.testing.assert_close(model(vec, cat, typ, src, present, lengths=n, ext=ext), base)
        # After training the table influences the output, but only through the encoder.
        model.ext_emb.weight.normal_()
        assert not torch.allclose(model(vec, cat, typ, src, present, lengths=n, ext=ext), base)
    lookup = torch.arange(256)
    typ_ok = typ.clamp(max=3)
    prior = torch.zeros_like(ext)
    batch = (vec, cat, typ_ok, src, present, ext, prior, n)
    _, _, valid = position_targets(model, batch, lookup)
    assert not valid[ext != 0].any()                      # extended events are never targets
    assert valid[0, 3:6].all() and valid[1, 1:5].all()    # own events with a causal context are
    # own events that are candidates of an earlier feed stay in the context but are not targets
    prior[0, 4] = 1; prior[1, 2] = 1
    _, _, valid2 = position_targets(model, (vec, cat, typ_ok, src, present, ext, prior, n), lookup)
    assert not valid2[0, 4] and not valid2[1, 2]
    assert valid2[0, 3] and valid2[0, 5] and valid2[1, 1] and valid2[1, 3]
    assert (valid & ~valid2).sum().item() == 2
    _, _, valid3 = position_targets(model, (vec, cat, typ_ok, src, present, ext, prior, n), lookup,
                                    drop_prior_candidates=False)
    assert torch.equal(valid3, valid)                     # evaluation keeps them


def test_candidate_prediction_accepts_history_ext():
    torch.manual_seed(5)
    model = HistoryEventTypeModel(n_classes=3, d_model=48, layers=1, heads=4, max_len=6, dropout=0.0).eval()
    model.ext_emb.weight.data.normal_()
    hv, hc = torch.randn(1, 4, EMBED_DIM), torch.randint(0, 20, (1, 4))
    ht, hs = torch.randint(0, 3, (1, 4)), torch.randint(0, 3, (1, 4))
    hp = torch.ones(1, 4, dtype=torch.bool)
    cv, cc, cp = torch.randn(1, 2, EMBED_DIM), torch.randint(0, 20, (1, 2)), torch.ones(1, 2, dtype=torch.bool)
    ln = torch.tensor([4])
    with torch.no_grad():
        a = model.predict_candidates(hv, hc, ht, hs, hp, ln, cv, cc, cp)
        b = model.predict_candidates(hv, hc, ht, hs, hp, ln, cv, cc, cp, history_ext=torch.tensor([[2, 1, 0, 0]]))
        c = model.predict_candidates(hv, hc, ht, hs, hp, ln, cv, cc, cp, history_ext=torch.zeros(1, 4, dtype=torch.long))
    assert not torch.allclose(a, b)
    torch.testing.assert_close(a, c)   # None == all zeros
