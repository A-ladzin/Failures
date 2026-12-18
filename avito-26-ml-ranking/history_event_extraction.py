from __future__ import annotations

"""Extraction-only fast path for HistoryEventCandidateEncoder.

This module deliberately keeps the optimization outside pretrain_history_events.py.
It reuses the pretrained model's public submodules and RotaryMultiheadAttention
primitive, but does not alter pretraining or online model code.
"""

from typing import Any

import torch

from pretrain_history_events import RotaryMultiheadAttention


@torch.inference_mode()
def predict_candidate_embeddings_shared_kv(
    encoder: torch.nn.Module,
    batch: dict[str, torch.Tensor],
    *,
    candidate_chunk_size: int = 64,
) -> torch.Tensor:
    """Produce the exact candidate-conditioned [B,M,D] outputs for extraction.

    The original online path processes candidates independently and repeatedly
    projects the same history K/V for every candidate. Here candidate queries in
    a bounded chunk attend to one shared history context. A per-query mask lets
    each candidate see all history tokens and only its own candidate token.

    No weights, checkpoint keys, or pretraining modules are changed.
    """
    if candidate_chunk_size < 1:
        raise ValueError("candidate_chunk_size must be >= 1")

    backbone = getattr(encoder, "backbone", None)
    if backbone is None:
        raise TypeError("encoder must be a HistoryEventCandidateEncoder with .backbone")
    if encoder.training or backbone.training:
        raise RuntimeError(
            "Candidate embedding extraction requires encoder.eval(): the pretrained "
            "RoPE module applies random position shifts while training."
        )

    history_mask = batch["history_mask"].bool()
    candidate_mask = batch["candidate_mask"].bool()
    if history_mask.ndim != 2 or candidate_mask.ndim != 2:
        raise ValueError("history_mask and candidate_mask must both be [B,L/M]")
    b, hist_width = history_mask.shape
    if candidate_mask.shape[0] != b:
        raise ValueError("history/candidate batch dimensions disagree")
    m = candidate_mask.shape[1]
    if hist_width > int(encoder.max_len):
        raise ValueError(f"history width {hist_width} exceeds max_len={encoder.max_len}")

    lengths = history_mask.long().sum(dim=1).clamp(max=int(encoder.max_len))
    # Preserve the exact preprocessing used by HistoryEventCandidateEncoder.forward.
    h_vec = encoder._chronological(
        batch["history_vecs"], lengths, int(encoder.max_len)
    ).float() * float(encoder.embedding_scale)
    h_cat = encoder._chronological(
        batch["history_categories"], lengths, int(encoder.max_len)
    ).long()
    h_evt = encoder._chronological(
        batch["history_events"], lengths, int(encoder.max_len)
    ).long()
    h_src = encoder._chronological(
        batch["history_sources"], lengths, int(encoder.max_len)
    ).long()
    h_present = encoder._chronological(
        batch["history_embedding_present"], lengths, int(encoder.max_len)
    ).bool()
    h_ext = (encoder._chronological(batch["history_extension_type"], lengths, int(encoder.max_len)).long()
             if batch.get("history_extension_type") is not None else None)
    c_vec = batch["candidate_vecs"].float() * float(encoder.embedding_scale)
    c_cat = batch["candidate_categories"].long()
    c_present = batch["candidate_embedding_present"].bool()

    if c_vec.shape[:2] != candidate_mask.shape or c_cat.shape != candidate_mask.shape:
        raise ValueError("candidate tensors do not agree with candidate_mask")
    if h_cat.shape[:2] != history_mask.shape:
        raise ValueError("history tensors do not agree with history_mask")

    # The backbone is expected to be in eval mode; extraction runs under
    # inference_mode and caller-controlled autocast.
    memory = backbone.encode(
        h_vec, h_cat, h_evt, h_src, h_present, lengths=lengths, ext=h_ext
    )
    history_valid = torch.arange(hist_width, device=h_cat.device)[None, :] < lengths[:, None]
    mem_padding = torch.cat([
        torch.zeros((b, 1), dtype=torch.bool, device=h_cat.device),
        ~history_valid,
    ], dim=1)

    # Decoder history prefix is evaluated once and reused by every candidate.
    hist_query = backbone.query(h_vec, h_cat, h_present)
    dec_bos = backbone.decoder_bos.expand(b, -1, -1)
    hist_tokens = torch.cat([dec_bos, hist_query], dim=1)
    hist_pos = torch.cat([
        torch.zeros((b, 1), dtype=torch.long, device=h_cat.device),
        torch.arange(1, hist_width + 1, device=h_cat.device)[None, :].expand(b, -1),
    ], dim=1)
    hist_valid = torch.cat([
        torch.ones((b, 1), dtype=torch.bool, device=h_cat.device),
        history_valid,
    ], dim=1)
    hist_padding = ~hist_valid
    hist_self_mask = backbone.causal_decoder_mask[: hist_width + 1, : hist_width + 1]
    hist_cross_mask = torch.ones(
        (hist_width + 1, hist_width + 1), dtype=torch.bool, device=h_cat.device
    )
    hist_cross_mask[0, 0] = False
    for i in range(hist_width):
        hist_cross_mask[i + 1, : i + 1] = False

    decoder_history_inputs: list[torch.Tensor] = []
    h = hist_tokens
    memory_positions = torch.arange(
        memory.shape[1], device=memory.device
    )[None, :].expand(b, -1)
    for layer in backbone.decoder.layers:
        decoder_history_inputs.append(h)
        h_self = layer["self_block"](
            h,
            position_ids=hist_pos,
            attn_mask=hist_self_mask,
            key_padding_mask=hist_padding,
            query_mask=hist_valid,
        )
        h = layer["cross_block"](
            h_self,
            memory,
            query_position_ids=hist_pos,
            memory_position_ids=memory_positions,
            attn_mask=hist_cross_mask,
            memory_padding_mask=mem_padding,
            query_mask=hist_valid,
        )

    if m == 0:
        return c_vec.new_zeros((b, 0, int(backbone.d_model)))

    candidate_base = backbone.query(c_vec, c_cat, c_present)
    candidate_positions = (lengths + 1)[:, None]
    history_positions = torch.arange(
        hist_width + 1, device=h_cat.device
    )[None, :].expand(b, -1)

    outputs: list[torch.Tensor] = []
    for start in range(0, m, candidate_chunk_size):
        stop = min(start + candidate_chunk_size, m)
        mc = stop - start
        c = candidate_base[:, start:stop]
        q_positions = candidate_positions.expand(-1, mc)

        for layer_idx, layer in enumerate(backbone.decoder.layers):
            self_block = layer["self_block"]
            history_input = decoder_history_inputs[layer_idx]

            # Shared history + this chunk's candidate keys. Each query is
            # allowed to attend to all history and only its own candidate key.
            context = torch.cat([history_input, c], dim=1)
            context_positions = torch.cat([history_positions, q_positions], dim=1)
            self_mask = torch.ones(
                (mc, hist_width + 1 + mc), dtype=torch.bool, device=h_cat.device
            )
            self_mask[:, : hist_width + 1] = False
            local = torch.arange(mc, device=h_cat.device)
            self_mask[local, hist_width + 1 + local] = False
            context_padding = torch.cat([
                hist_padding,
                torch.zeros((b, mc), dtype=torch.bool, device=h_cat.device),
            ], dim=1)

            q = self_block.norm1(c)
            kv = self_block.norm1(context)
            # Call the base implementation directly: the original
            # RotarySelfAttention.forward only exposes self-attention, while
            # the base module supports separate query and shared key/value.
            attended, _ = RotaryMultiheadAttention.forward(
                self_block.self_attn,
                q,
                kv,
                kv,
                q_position_ids=q_positions,
                k_position_ids=context_positions,
                attn_mask=self_mask,
                key_padding_mask=context_padding,
                need_weights=False,
            )
            c_self = c + self_block.drop1(
                attended * torch.sigmoid(self_block.attn_gate(q))
            )

            # Cross-attention receives the shared encoder memory once per
            # chunk; its K/V projections are therefore amortized across queries.
            c = layer["cross_block"](
                c_self,
                memory,
                query_position_ids=q_positions,
                memory_position_ids=memory_positions,
                memory_padding_mask=mem_padding,
            )

        c = backbone.decoder_norm(c)
        outputs.append(c * candidate_mask[:, start:stop].unsqueeze(-1).to(c.dtype))

    return torch.cat(outputs, dim=1)
