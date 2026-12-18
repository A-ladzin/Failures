#!/usr/bin/env python3
"""Numerical equivalence tests for extraction-only shared-KV candidate decoding."""
from __future__ import annotations

import torch

from history_event_encoder import HistoryEventCandidateEncoder
from history_event_extraction import predict_candidate_embeddings_shared_kv
from pretrain_history_events import RotaryMultiheadAttention
from pretrain_history_events import HistoryEventTypeModel


def reference_per_candidate(encoder, batch):
    """Slow reference: one decoder call per candidate, no shared candidate batch."""
    backbone = encoder.backbone
    history_mask = batch["history_mask"].bool()
    candidate_mask = batch["candidate_mask"].bool()
    b, hist_width = history_mask.shape
    m = candidate_mask.shape[1]
    lengths = history_mask.long().sum(dim=1).clamp(max=encoder.max_len)
    h_vec = encoder._chronological(batch["history_vecs"], lengths, encoder.max_len).float() * encoder.embedding_scale
    h_cat = encoder._chronological(batch["history_categories"], lengths, encoder.max_len).long()
    h_evt = encoder._chronological(batch["history_events"], lengths, encoder.max_len).long()
    h_src = encoder._chronological(batch["history_sources"], lengths, encoder.max_len).long()
    h_present = encoder._chronological(batch["history_embedding_present"], lengths, encoder.max_len).bool()
    c_vec = batch["candidate_vecs"].float() * encoder.embedding_scale
    c_cat = batch["candidate_categories"].long()
    c_present = batch["candidate_embedding_present"].bool()

    memory = backbone.encode(h_vec, h_cat, h_evt, h_src, h_present, lengths=lengths)
    history_valid = torch.arange(hist_width, device=h_cat.device)[None, :] < lengths[:, None]
    mem_padding = torch.cat([
        torch.zeros((b, 1), dtype=torch.bool, device=h_cat.device), ~history_valid
    ], dim=1)
    hist_query = backbone.query(h_vec, h_cat, h_present)
    hist_tokens = torch.cat([backbone.decoder_bos.expand(b, -1, -1), hist_query], dim=1)
    hist_pos = torch.cat([
        torch.zeros((b, 1), dtype=torch.long, device=h_cat.device),
        torch.arange(1, hist_width + 1, device=h_cat.device)[None, :].expand(b, -1),
    ], dim=1)
    hist_valid = torch.cat([
        torch.ones((b, 1), dtype=torch.bool, device=h_cat.device), history_valid
    ], dim=1)
    hist_padding = ~hist_valid
    hist_self_mask = backbone.causal_decoder_mask[:hist_width + 1, :hist_width + 1]
    hist_cross_mask = torch.ones((hist_width + 1, hist_width + 1), dtype=torch.bool, device=h_cat.device)
    hist_cross_mask[0, 0] = False
    for i in range(hist_width):
        hist_cross_mask[i + 1, :i + 1] = False

    decoder_history_inputs = []
    h = hist_tokens
    memory_positions = torch.arange(memory.shape[1], device=memory.device)[None, :].expand(b, -1)
    for layer in backbone.decoder.layers:
        decoder_history_inputs.append(h)
        h_self = layer["self_block"](
            h, position_ids=hist_pos, attn_mask=hist_self_mask,
            key_padding_mask=hist_padding, query_mask=hist_valid,
        )
        h = layer["cross_block"](
            h_self, memory, query_position_ids=hist_pos, memory_position_ids=memory_positions,
            attn_mask=hist_cross_mask, memory_padding_mask=mem_padding, query_mask=hist_valid,
        )

    candidate_base = backbone.query(c_vec, c_cat, c_present)
    candidate_positions = (lengths + 1)[:, None]
    outputs = []
    for j in range(m):
        c = candidate_base[:, j:j + 1]
        q_positions = candidate_positions
        for layer_idx, layer in enumerate(backbone.decoder.layers):
            self_block = layer["self_block"]
            context = torch.cat([decoder_history_inputs[layer_idx], c], dim=1)
            context_positions = torch.cat([
                torch.arange(hist_width + 1, device=h_cat.device)[None, :].expand(b, -1),
                q_positions,
            ], dim=1)
            context_padding = torch.cat([
                hist_padding, torch.zeros((b, 1), dtype=torch.bool, device=h_cat.device)
            ], dim=1)
            q = self_block.norm1(c)
            kv = self_block.norm1(context)
            attended, _ = RotaryMultiheadAttention.forward(
                self_block.self_attn, q, kv, kv,
                q_position_ids=q_positions, k_position_ids=context_positions,
                key_padding_mask=context_padding, need_weights=False,
            )
            c_self = c + self_block.drop1(attended * torch.sigmoid(self_block.attn_gate(q)))
            c = layer["cross_block"](
                c_self, memory,
                query_position_ids=q_positions,
                memory_position_ids=memory_positions,
                memory_padding_mask=mem_padding,
            )
        c = backbone.decoder_norm(c)
        outputs.append(c * candidate_mask[:, j:j + 1].unsqueeze(-1).to(c.dtype))
    return torch.cat(outputs, dim=1) if outputs else candidate_base.new_zeros((b, 0, backbone.d_model))


def make_encoder():
    cfg = {
        "n_classes": 7,
        "d_model": 32,
        "layers": 2,
        "encoder_layers": 2,
        "decoder_layers": 2,
        "heads": 4,
        "max_len": 8,
        "dropout": 0.0,
        "rope_theta": 10000.0,
        "embedding_scale": 1.0 / 64.0,
        "architecture": HistoryEventTypeModel.ARCHITECTURE,
        "type_values": list(range(7)),
    }
    enc = HistoryEventCandidateEncoder(cfg).eval()
    return enc


def make_batch():
    torch.manual_seed(1234)
    b, h, m = 3, 6, 9
    lengths = torch.tensor([6, 4, 1])
    history_mask = torch.arange(h)[None, :] < lengths[:, None]
    candidate_mask = torch.tensor([
        [1] * 9,
        [1] * 6 + [0] * 3,
        [1] * 2 + [0] * 7,
    ], dtype=torch.bool)
    return {
        "history_vecs": torch.randn(b, h, 128),
        "history_categories": torch.randint(-1, 256, (b, h)),
        "history_events": torch.randint(-1, 256, (b, h)),
        "history_sources": torch.randint(-1, 256, (b, h)),
        "history_mask": history_mask,
        "history_embedding_present": torch.rand(b, h) > 0.15,
        "candidate_vecs": torch.randn(b, m, 128),
        "candidate_categories": torch.randint(-1, 256, (b, m)),
        "candidate_mask": candidate_mask,
        "candidate_embedding_present": torch.rand(b, m) > 0.2,
    }


def test_shared_kv_matches_per_candidate_reference():
    enc = make_encoder()
    batch = make_batch()
    with torch.inference_mode():
        # Exact reference computes one candidate at a time, duplicating history K/V.
        ref = reference_per_candidate(enc, batch)
        # Also compare against the pre-existing public forward path so the
        # extractor-only optimization cannot silently drift from model semantics.
        public = enc(**batch)
        assert torch.allclose(public, ref, atol=2e-5, rtol=2e-5), (public - ref).abs().max().item()
        for chunk in (1, 2, 4, 64):
            got = predict_candidate_embeddings_shared_kv(enc, batch, candidate_chunk_size=chunk)
            err = (got - ref).abs().max().item()
            assert torch.allclose(got, ref, atol=2e-5, rtol=2e-5), (chunk, err)


def test_candidate_permutation_equivariance():
    enc = make_encoder()
    batch = make_batch()
    perm = torch.tensor([5, 0, 8, 1, 7, 3, 2, 6, 4])
    permuted = dict(batch)
    for key in ("candidate_vecs", "candidate_categories", "candidate_mask", "candidate_embedding_present"):
        permuted[key] = batch[key][:, perm]
    with torch.inference_mode():
        a = predict_candidate_embeddings_shared_kv(enc, batch, candidate_chunk_size=4)
        b = predict_candidate_embeddings_shared_kv(enc, permuted, candidate_chunk_size=4)
    inv = torch.argsort(perm)
    assert torch.allclose(a, b[:, inv], atol=2e-5, rtol=2e-5)


if __name__ == "__main__":
    test_shared_kv_matches_per_candidate_reference()
    test_candidate_permutation_equivariance()
    print("history-event extraction shared-KV tests passed")
