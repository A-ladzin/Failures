#!/usr/bin/env python3
"""Candidate-conditioned next-event-type pretraining from user histories.

For every event t (t >= 1), predict its event_type from:
    context: events [0, ..., t-1], each represented by
             item embedding + category + event_type + event_source + position;
    query:   event t's category + item embedding + embedding-present flag.

The target event_type and event_source are NEVER fed to the query. The target
is not visible to the causal context encoder either. There are no ranking
labels, category targets, item reconstruction, retrieval losses, or sampled
negative classes in this task.

Example:
  python pretrain_history_events.py --data D --output runs/history_type \
      --max-feeds 400000 --max-len 256 --epochs 10 --device cuda

The main train/validation split is by user_id, not feed_id: held-out users
stay out of optimization. Validation reports F1 on the last 1/3/5/10 eligible
events of held-out histories. Additionally, a small subset of optimization
feeds can reserve their last N events from the loss; their suffix metrics are
reported separately as a within-feed train-tail holdout diagnostic.
"""
from __future__ import annotations

import argparse
import contextlib
import csv
import json
import math
import os
import random
import tempfile
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from ranking_data import EMBED_DIM, load_embedding_memmap

try:
    from tqdm.auto import tqdm
except Exception:  # pragma: no cover - fallback for minimal environments
    def tqdm(x, **kwargs):
        return x


HISTORY_COLUMNS = [
    "history__category_id",
    "history__event_type",
    "history__event_source",
    "history__item_id__embedding_idx",
]
RAW_CARDINALITY = 256
# extension_type of a history event (see user_history_store.EVENT_DTYPE):
#   0 = event of the feed's own snapshot, 1 = older event prepended after an aligned overlap,
#   2 = older event concatenated from a disjoint earlier snapshot.
# Only extension_type 0 events carry event_type targets; 1/2 are context only.
EXT_CARDINALITY = 3


def _column_lengths(col) -> np.ndarray:
    return np.asarray(col.value_lengths().to_numpy(zero_copy_only=False), dtype=np.int64)


def pad_hist(rb_cols, max_len: int) -> tuple[list[np.ndarray], np.ndarray]:
    """Convert newest-first Arrow list columns to aligned chronological matrices.

    The most recent `max_len` events are retained. All columns are checked for
    equal per-row lengths before flattening, so silent field misalignment is
    impossible.
    """
    if not rb_cols:
        raise ValueError("pad_hist needs at least one history column")
    lens = _column_lengths(rb_cols[0])
    for i, col in enumerate(rb_cols[1:], start=1):
        other = _column_lengths(col)
        if not np.array_equal(lens, other):
            bad = int(np.flatnonzero(lens != other)[0])
            raise ValueError(
                f"History columns are misaligned at row {bad}: "
                f"column 0 length={lens[bad]}, column {i} length={other[bad]}"
            )

    n = np.minimum(lens, int(max_len))
    offsets = np.concatenate(([0], np.cumsum(lens, dtype=np.int64)[:-1]))
    cols = np.arange(max_len, dtype=np.int64)[None, :]
    valid = cols < n[:, None]
    # Source lists are newest-first; chronological index 0 is the oldest
    # retained event, i.e. element n-1 in the original row.
    src = offsets[:, None] + n[:, None] - 1 - cols
    out: list[np.ndarray] = []
    for col in rb_cols:
        flat = np.asarray(col.flatten().to_numpy(zero_copy_only=False))
        dst = np.full((len(n), max_len), -1, dtype=np.int64)
        if flat.size and valid.any():
            dst[valid] = flat[np.clip(src[valid], 0, flat.size - 1)].astype(np.int64, copy=False)
        out.append(dst)
    return out, n.astype(np.int32, copy=False)


def _normalize_raw_ids(x: np.ndarray, valid: np.ndarray) -> np.ndarray:
    """Match ranking_data.py's convention: real ids clipped to [0,255], pad=-1."""
    out = np.full(x.shape, -1, dtype=np.int16)
    if valid.any():
        out[valid] = np.clip(x[valid], 0, RAW_CARDINALITY - 1).astype(np.int16)
    return out


def _stable_user_bucket(user_ids: np.ndarray) -> np.ndarray:
    """Stable 0..99 hash buckets, independent of parquet partition/order."""
    # SplitMix64 finalizer. uint64 arithmetic intentionally wraps around.
    x = np.asarray(user_ids, dtype=np.int64).view(np.uint64).copy()
    x += np.uint64(0x9E3779B97F4A7C15)
    x = (x ^ (x >> np.uint64(30))) * np.uint64(0xBF58476D1CE4E5B9)
    x = (x ^ (x >> np.uint64(27))) * np.uint64(0x94D049BB133111EB)
    x = x ^ (x >> np.uint64(31))
    return (x % np.uint64(100)).astype(np.int16)


def read_histories(
    parts: list[Path],
    max_len: int,
    max_feeds: int,
    holdout_user_pct: int,
    seed: int,
    batch_size: int = 2048,
    anon_user_feed_limit: int = 50,
    history_store=None,
) -> tuple[list[np.ndarray], np.ndarray]:
    """Read histories and a leakage-aware holdout mask from train parquet.

    Normal user ids are assigned wholly to train or validation. Very frequent
    placeholder ids are split by unique feed_id because they do not represent
    one identifiable user (matching the convention in check_label_in_future_history.py).
    """
    try:
        import pyarrow.parquet as pq
    except ImportError as exc:
        raise RuntimeError("pyarrow is required: pip install pyarrow") from exc
    if not parts:
        raise FileNotFoundError("No train/impressions/part-*.parquet files found")
    total_rows = sum(pq.ParquetFile(p).metadata.num_rows for p in parts)
    sample_rate = min(1.0, max_feeds / max(total_rows, 1)) if max_feeds > 0 else 1.0
    rng = np.random.default_rng(seed)

    # The competition has high-frequency anonymous/placeholder user ids. They
    # do not identify one real person, so treating such an id as one giant user
    # would put every anonymous feed on the same side of validation. Use a
    # feed_id hash for ids above the same threshold used by the leakage probe.
    placeholder_ids: set[int] = set()
    if anon_user_feed_limit > 0:
        uid_parts = [
            np.asarray(
                pq.read_table(p, columns=["user_id"]).column(0).combine_chunks().to_numpy(zero_copy_only=False),
                dtype=np.int64,
            )
            for p in parts
        ]
        all_uid = np.concatenate(uid_parts) if uid_parts else np.empty(0, dtype=np.int64)
        unique_uid, uid_counts = np.unique(all_uid, return_counts=True)
        placeholder_ids = set(unique_uid[uid_counts > anon_user_feed_limit].tolist())
        print(f"Detected {len(placeholder_ids):,} high-frequency placeholder user ids; these are split by feed_id", flush=True)
        del uid_parts, all_uid, unique_uid, uid_counts
    placeholder_id_array = np.fromiter(placeholder_ids, dtype=np.int64) if placeholder_ids else np.empty(0, dtype=np.int64)
    # category, type, source: int16; embedding index: int32; optional source
    # split code: uint8; extension_type: uint8; length: int16.
    # Layout: (cat, typ, src, eidx, ext, n) without a store,
    #         (cat, typ, src, eidx, split, ext, n) with a UserHistoryStore.
    chunks: list[list[np.ndarray]] = [[] for _ in range(7 if history_store is not None else 6)]
    hold_chunks: list[np.ndarray] = []
    n_read = 0
    columns = ["user_id", "feed_id", *HISTORY_COLUMNS]

    print(
        f"Reading {total_rows:,} train feeds; Bernoulli sample rate={sample_rate:.4f}; "
        f"user holdout={holdout_user_pct}%",
        flush=True,
    )
    for path in parts:
        pf = pq.ParquetFile(path)
        for rb in pf.iter_batches(batch_size=batch_size, columns=columns, use_threads=True):
            uid = np.asarray(rb.column(0).to_numpy(zero_copy_only=False), dtype=np.int64)
            feed_id = np.asarray(rb.column(1).to_numpy(zero_copy_only=False), dtype=np.int64)
            take_mask = rng.random(rb.num_rows) < sample_rate
            take = np.flatnonzero(take_mask)
            if take.size == 0:
                continue
            sub = rb.take(take)
            (cat, typ, src, eidx), n = pad_hist(
                [sub.column(i + 2) for i in range(4)], max_len
            )
            valid = np.arange(max_len)[None, :] < n[:, None]
            cat = _normalize_raw_ids(cat, valid)
            typ = _normalize_raw_ids(typ, valid)
            src = _normalize_raw_ids(src, valid)
            eidx = np.where(valid, eidx, -1).astype(np.int32, copy=False)
            split_codes = None
            # Raw parquet snapshots consist only of the feed's own events (extension_type 0).
            ext = np.zeros((len(take), max_len), dtype=np.uint8)
            if history_store is not None:
                # The common store is newest-first. This pretrainer consumes
                # chronological rows, just like pad_hist, and resolves each
                # event embedding in the split table that originally produced
                # that snapshot's embedding index.
                split_codes = np.zeros((len(take), max_len), dtype=np.uint8)
                for local_i, fid in enumerate(feed_id[take]):
                    stored = history_store.lookup_feed(int(fid))
                    if stored is None:
                        # Non-repeated/placeholder users are deliberately not
                        # merged; their raw train snapshot remains valid.
                        continue
                    take_h = min(int(stored.size), max_len)
                    if take_h <= 0:
                        n[local_i] = 0
                        cat[local_i].fill(-1); typ[local_i].fill(-1); src[local_i].fill(-1)
                        eidx[local_i].fill(-1)
                        ext[local_i].fill(0)
                        continue
                    chronological = stored[:take_h][::-1]
                    cat[local_i].fill(-1); typ[local_i].fill(-1); src[local_i].fill(-1)
                    eidx[local_i].fill(-1); split_codes[local_i].fill(0); ext[local_i].fill(0)
                    cat[local_i, :take_h] = _normalize_raw_ids(
                        np.asarray(chronological["category"], dtype=np.int64),
                        np.ones(take_h, dtype=bool),
                    )
                    typ[local_i, :take_h] = _normalize_raw_ids(
                        np.asarray(chronological["event_type"], dtype=np.int64),
                        np.ones(take_h, dtype=bool),
                    )
                    src[local_i, :take_h] = _normalize_raw_ids(
                        np.asarray(chronological["event_source"], dtype=np.int64),
                        np.ones(take_h, dtype=bool),
                    )
                    eidx[local_i, :take_h] = np.asarray(chronological["embedding_idx"], dtype=np.int32)
                    split_codes[local_i, :take_h] = np.asarray(chronological["embedding_split"], dtype=np.uint8)
                    ext[local_i, :take_h] = np.asarray(chronological["extension_type"], dtype=np.uint8)
                    n[local_i] = take_h
                valid = np.arange(max_len)[None, :] < n[:, None]
                cat = np.where(valid, cat, -1).astype(np.int16, copy=False)
                typ = np.where(valid, typ, -1).astype(np.int16, copy=False)
                src = np.where(valid, src, -1).astype(np.int16, copy=False)
                eidx = np.where(valid, eidx, -1).astype(np.int32, copy=False)
                split_codes = np.where(valid, split_codes, 0).astype(np.uint8, copy=False)
            ext = np.where(valid, np.minimum(ext, EXT_CARDINALITY - 1), 0).astype(np.uint8, copy=False)
            # An actual missing embedding is -1; preserve it separately from
            # padding through the event-valid mask/sequence length.
            chunks[0].append(cat)
            chunks[1].append(typ)
            chunks[2].append(src)
            chunks[3].append(eidx)
            if history_store is not None:
                chunks[4].append(split_codes)
                chunks[5].append(ext)
                chunks[6].append(n.astype(np.int16, copy=False))
            else:
                chunks[4].append(ext)
                chunks[5].append(n.astype(np.int16, copy=False))
            held = _stable_user_bucket(uid[take]) < holdout_user_pct
            if placeholder_ids:
                is_placeholder = np.isin(uid[take], placeholder_id_array)
                if is_placeholder.any():
                    held[is_placeholder] = _stable_user_bucket(feed_id[take][is_placeholder]) < holdout_user_pct
            hold_chunks.append(held)
            n_read += len(take)
        print(f"  {path.name}: sampled {n_read:,} histories", flush=True)

    if not n_read:
        raise RuntimeError("Sampling produced no histories")
    arrs = [np.concatenate(x, axis=0) for x in chunks]
    is_holdout = np.concatenate(hold_chunks).astype(bool, copy=False)

    # Bernoulli sampling is convenient for streaming, but cap the final count
    # exactly when it happens to overshoot max_feeds.
    if max_feeds > 0 and len(is_holdout) > max_feeds:
        keep = rng.choice(len(is_holdout), size=max_feeds, replace=False)
        arrs = [x[keep] for x in arrs]
        is_holdout = is_holdout[keep]

    if not is_holdout.any() or is_holdout.all():
        raise RuntimeError(
            f"Invalid user split: train={int((~is_holdout).sum())}, "
            f"holdout={int(is_holdout.sum())}. Change --holdout-user-pct or --seed."
        )
    return arrs, is_holdout


def gather_vecs(table: np.ndarray, idx: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Gather int8 item embeddings in /64 float scale; -1 maps to zero vector."""
    flat = np.asarray(idx, dtype=np.int64).reshape(-1)
    out = np.zeros((flat.size, EMBED_DIM), dtype=np.float32)
    valid_pos = np.flatnonzero(flat >= 0)
    if valid_pos.size:
        ids = flat[valid_pos]
        too_large = ids >= table.shape[0]
        if too_large.any():
            bad = int(ids[np.flatnonzero(too_large)[0]])
            raise IndexError(f"History embedding index {bad} outside table size {table.shape[0]}")
        order = np.argsort(ids, kind="stable")
        sorted_pos = valid_pos[order]
        sorted_ids = ids[order]
        out[sorted_pos] = np.asarray(table[sorted_ids], dtype=np.float32)
    return (out.reshape(*idx.shape, EMBED_DIM) / 64.0), (idx >= 0)


class SwiGLUFFN(nn.Module):
    """SwiGLU feed-forward block with approximately 4x dense FFN capacity."""

    def __init__(self, d_model: int, multiple_of: int = 64):
        super().__init__()
        hidden = int(math.ceil((8 * d_model / 3) / multiple_of) * multiple_of)
        self.w12 = nn.Linear(d_model, 2 * hidden)
        self.w3 = nn.Linear(hidden, d_model)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        gate, value = self.w12(x).chunk(2, dim=-1)
        return self.w3(F.silu(gate) * value)


class RotaryEmbedding(nn.Module):
    """RoPE applied to Q/K in float32; supports per-example position ids."""

    def __init__(self, head_dim: int, base: float = 10000.0):
        super().__init__()
        rotary_dim = head_dim - (head_dim % 2)
        if rotary_dim < 2:
            raise ValueError(f"head_dim={head_dim} is too small for RoPE")
        self.rotary_dim = rotary_dim
        inv_freq = 1.0 / (base ** (torch.arange(0, rotary_dim, 2, dtype=torch.float32) / rotary_dim))
        self.register_buffer("inv_freq", inv_freq, persistent=False)

    def _rotate(self, x: torch.Tensor, position_ids: torch.Tensor) -> torch.Tensor:
        # x [B,H,L,D], position_ids [B,L]
        rd = self.rotary_dim
        x_rot, x_pass = x[..., :rd], x[..., rd:]
            
        freqs = position_ids.float().unsqueeze(-1) * self.inv_freq.view(1, 1, -1)
        cos = freqs.cos().to(dtype=x.dtype).unsqueeze(1)
        sin = freqs.sin().to(dtype=x.dtype).unsqueeze(1)
        x1, x2 = x_rot[..., :rd // 2], x_rot[..., rd // 2:]
        rotated = torch.cat((-x2, x1), dim=-1)
        cos_full = torch.cat((cos, cos), dim=-1)
        sin_full = torch.cat((sin, sin), dim=-1)
        return torch.cat((x_rot * cos_full + rotated * sin_full, x_pass), dim=-1)

    def forward(self, q: torch.Tensor, k: torch.Tensor, q_pos: torch.Tensor, k_pos: torch.Tensor):
        batch_size = q.shape[0]
        is_training = self.training

        if is_training:
            # 1. Задаем максимальный сдвиг (например, до 64 токенов вперед)
            # Это значит, что модель на обучении увидит позиции вплоть до 255 + 64 = 319
            max_shift = 64 
            
            # 2. Генерируем случайный сдвиг для каждого батча
            shift = torch.randint(0, max_shift, (batch_size, 1)).to(q.device)
            
            # 3. Прибавляем сдвиг к позициям (срабатывает вещание/broadcasting)
            # position_ids = position_ids.unsqueeze(0) + shift

            q_pos = q_pos+shift
            k_pos = k_pos+shift


            
        return self._rotate(q, q_pos), self._rotate(k, k_pos)


class RotaryMultiheadAttention(nn.Module):
    """Batch-first multi-head attention with explicit RoPE positions and SDPA masks."""

    def __init__(self, d_model: int, heads: int, dropout: float):
        super().__init__()
        if d_model % heads:
            raise ValueError("d_model must be divisible by heads")
        self.d_model = d_model
        self.num_heads = heads
        self.head_dim = d_model // heads
        self.dropout = float(dropout)
        self.q_proj = nn.Linear(d_model, d_model)
        self.k_proj = nn.Linear(d_model, d_model)
        self.v_proj = nn.Linear(d_model, d_model)
        self.out_proj = nn.Linear(d_model, d_model)
        self.rotary = RotaryEmbedding(self.head_dim)

    @staticmethod
    def _positions(pos, batch: int, length: int, device):
        if pos is None:
            return torch.arange(length, device=device).view(1, length).expand(batch, -1)
        if pos.ndim == 1:
            pos = pos.view(1, -1).expand(batch, -1)
        if pos.shape != (batch, length):
            raise ValueError(f"position ids must have shape {(batch, length)}, got {tuple(pos.shape)}")
        return pos.to(device=device, dtype=torch.long)

    def forward(self, query, key, value, *, attn_mask=None, key_padding_mask=None,
                q_position_ids=None, k_position_ids=None, need_weights=False):
        if need_weights:
            raise ValueError("RotaryMultiheadAttention does not return attention weights")
        b, q_len, _ = query.shape
        k_len = key.shape[1]
        q = self.q_proj(query).view(b, q_len, self.num_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(key).view(b, k_len, self.num_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(value).view(b, k_len, self.num_heads, self.head_dim).transpose(1, 2)
        q_pos = self._positions(q_position_ids, b, q_len, query.device)
        k_pos = self._positions(k_position_ids, b, k_len, query.device)
        q, k = self.rotary(q, k, q_pos, k_pos)

        mask = None
        if attn_mask is not None:
            # PyTorch MHA boolean masks use True=blocked; SDPA uses True=allowed.
            if attn_mask.dtype == torch.bool:
                mask = (~attn_mask)[None, None, :, :]
            else:
                mask = attn_mask.to(dtype=q.dtype)[None, None, :, :]
        if key_padding_mask is not None:
            blocked = key_padding_mask.to(device=query.device, dtype=torch.bool)[:, None, None, :]
            if mask is None:
                mask = ~blocked
            elif mask.dtype == torch.bool:
                mask = mask & ~blocked
            else:
                mask = mask.masked_fill(blocked, float("-inf"))
        out = F.scaled_dot_product_attention(
            q, k, v, attn_mask=mask,
            dropout_p=self.dropout if self.training else 0.0,
            is_causal=False,
        )
        out = out.transpose(1, 2).contiguous().view(b, q_len, self.d_model)
        return self.out_proj(out), None


class GatedSelfAttentionBlock(nn.Module):
    """Pre-LN causal self-attention with RoPE, output gate and SwiGLU FFN."""
    def __init__(self, d_model: int, heads: int, dropout: float):
        super().__init__()
        self.norm1 = nn.LayerNorm(d_model)
        self.self_attn = RotaryMultiheadAttention(d_model, heads, dropout)
        self.attn_gate = nn.Linear(d_model, d_model)
        nn.init.constant_(self.attn_gate.bias, -1.0)
        self.drop1 = nn.Dropout(dropout)
        self.norm2 = nn.LayerNorm(d_model)
        self.ffn = SwiGLUFFN(d_model)
        self.drop2 = nn.Dropout(dropout)

    def forward(self, x, *, position_ids=None, attn_mask=None, key_padding_mask=None, query_mask=None):
        q = self.norm1(x)
        attended, _ = self.self_attn(q, q, q, q_position_ids=position_ids,
                                     k_position_ids=position_ids, attn_mask=attn_mask,
                                     key_padding_mask=key_padding_mask, need_weights=False)
        x = x + self.drop1(attended * torch.sigmoid(self.attn_gate(q)))
        x = x + self.drop2(self.ffn(self.norm2(x)))
        if query_mask is not None:
            x = x * query_mask.unsqueeze(-1).to(x.dtype)
        return x


class GatedDecoderSelfAttention(nn.Module):
    """Decoder masked self-attention; FFN follows the cross-attention sublayer."""
    def __init__(self, d_model: int, heads: int, dropout: float):
        super().__init__()
        self.norm1 = nn.LayerNorm(d_model)
        self.self_attn = RotaryMultiheadAttention(d_model, heads, dropout)
        self.attn_gate = nn.Linear(d_model, d_model)
        nn.init.constant_(self.attn_gate.bias, -1.0)
        self.drop1 = nn.Dropout(dropout)

    def forward(self, x, *, position_ids=None, attn_mask=None, key_padding_mask=None, query_mask=None):
        q = self.norm1(x)
        attended, _ = self.self_attn(q, q, q, q_position_ids=position_ids,
                                     k_position_ids=position_ids, attn_mask=attn_mask,
                                     key_padding_mask=key_padding_mask, need_weights=False)
        x = x + self.drop1(attended * torch.sigmoid(self.attn_gate(q)))
        if query_mask is not None:
            x = x * query_mask.unsqueeze(-1).to(x.dtype)
        return x

    def forward_queries_to_context(self, query, context, *, query_position_ids,
                                   context_position_ids, key_padding_mask=None):
        q = self.norm1(query)
        kv = self.norm1(context)
        attended, _ = self.self_attn(q, kv, kv, q_position_ids=query_position_ids,
                                     k_position_ids=context_position_ids,
                                     key_padding_mask=key_padding_mask, need_weights=False)
        return query + self.drop1(attended * torch.sigmoid(self.attn_gate(q)))


class GatedCrossAttentionBlock(nn.Module):
    """Decoder cross-attention with independent RoPE positions and gated residual."""
    def __init__(self, d_model: int, heads: int, dropout: float):
        super().__init__()
        self.q_norm = nn.LayerNorm(d_model)
        self.kv_norm = nn.LayerNorm(d_model)
        self.cross_attn = RotaryMultiheadAttention(d_model, heads, dropout)
        self.cross_gate = nn.Linear(d_model, d_model)
        nn.init.constant_(self.cross_gate.bias, -1.0)
        self.cross_dropout = nn.Dropout(dropout)
        self.ff_norm = nn.LayerNorm(d_model)
        self.ffn = SwiGLUFFN(d_model)
        self.ff_dropout = nn.Dropout(dropout)

    def forward(self, x, memory, *, query_position_ids, memory_position_ids,
                attn_mask=None, memory_padding_mask=None, query_mask=None):
        q = self.q_norm(x)
        kv = self.kv_norm(memory)
        attended, _ = self.cross_attn(q, kv, kv, q_position_ids=query_position_ids,
                                      k_position_ids=memory_position_ids,
                                      attn_mask=attn_mask, key_padding_mask=memory_padding_mask,
                                      need_weights=False)
        x = x + self.cross_dropout(attended * torch.sigmoid(self.cross_gate(q)))
        x = x + self.ff_dropout(self.ffn(self.ff_norm(x)))
        if query_mask is not None:
            x = x * query_mask.unsqueeze(-1).to(x.dtype)
        return x


class _LayerStack(nn.Module):
    def __init__(self, layers: list[nn.Module]):
        super().__init__()
        self.layers = nn.ModuleList(layers)


class HistoryEventTypeModel(nn.Module):
    """Causal encoder-decoder for next-event-type prediction.

    Encoder:
      BOS + history events [item, category, event_type, event_source]
      -> causal stack of RoPE-gated self-attention + SwiGLU blocks.

    Decoder:
      history/candidate queries [item, category, embedding_present, position]
      -> causal RoPE decoder self-attention, repeated RoPE cross-attention to
         encoder memory, and SwiGLU FFNs.

    Crucial train/inference alignment:
      * During pretraining, decoder position t can see query tokens <=t and
        encoder memory positions <=t (BOS plus events strictly before t).
      * At ranking inference, each candidate is appended after all history
        queries. It can see every history query and its own query, but no other
        candidate query. Thus candidate predictions remain permutation-equivariant
        and have exactly the same causal semantics as the next-event position.

    event_type/event_source of target candidates are never decoder inputs.
    """

    ARCHITECTURE = "causal_history_transformer_encdec_rope_v5_ext"

    def __init__(
        self,
        n_classes: int,
        d_model: int = 192,
        layers: int = 4,
        heads: int = 6,
        max_len: int = 256,
        dropout: float = 0.1,
        encoder_layers: int | None = None,
        decoder_layers: int | None = None,
    ) -> None:
        super().__init__()
        if d_model % heads:
            raise ValueError(f"d_model={d_model} must be divisible by heads={heads}")
        self.n_classes = int(n_classes)
        self.d_model = int(d_model)
        self.max_len = int(max_len)
        self.encoder_layers = int(encoder_layers if encoder_layers is not None else layers)
        self.decoder_layers = int(decoder_layers if decoder_layers is not None else max(1, layers // 2))
        if self.encoder_layers < 1 or self.decoder_layers < 1:
            raise ValueError("encoder_layers and decoder_layers must both be >= 1")
        self.heads = int(heads)
        self.dropout_p = float(dropout)

        self.item_proj = nn.Linear(EMBED_DIM, d_model)
        # id 0 is padding; real ids 0..255 are shifted by +1.
        self.cat_emb = nn.Embedding(RAW_CARDINALITY + 1, d_model, padding_idx=0)
        self.type_emb = nn.Embedding(RAW_CARDINALITY + 1, d_model, padding_idx=0)
        self.source_emb = nn.Embedding(RAW_CARDINALITY + 1, d_model, padding_idx=0)
        self.embedding_present = nn.Embedding(2, d_model)
        # extension_type of a CONTEXT event (0 own / 1 aligned-extension / 2 disjoint-concat). id 0 is padding,
        # real values 0..2 are shifted by +1. Zero-initialised, so a fresh/warm-started model starts exactly
        # as the model without this feature. It is an encoder-only feature: decoder queries never see it.
        self.ext_emb = nn.Embedding(EXT_CARDINALITY + 1, d_model, padding_idx=0)
        nn.init.zeros_(self.ext_emb.weight)

        # Position is represented only through RoPE inside every attention layer.
        # Encoder/decoder token content remains position-free.
        self.bos = nn.Parameter(torch.zeros(1, 1, d_model))
        self.decoder_bos = nn.Parameter(torch.zeros(1, 1, d_model))
        self.query_norm = nn.LayerNorm(d_model)

        self.encoder = _LayerStack([
            GatedSelfAttentionBlock(d_model, heads, dropout)
            for _ in range(self.encoder_layers)
        ])
        self.encoder_norm = nn.LayerNorm(d_model)

        self.decoder = _LayerStack([
            nn.ModuleDict({
                "self_block": GatedDecoderSelfAttention(d_model, heads, dropout),
                "cross_block": GatedCrossAttentionBlock(d_model, heads, dropout),
            })
            for _ in range(self.decoder_layers)
        ])
        self.decoder_norm = nn.LayerNorm(d_model)
        self.classifier = nn.Linear(d_model, n_classes)

        # Encoder/decoder sequences include BOS plus up to max_len+1 event tokens.
        causal_encoder = torch.triu(
            torch.ones(max_len + 2, max_len + 2, dtype=torch.bool), diagonal=1
        )
        causal_decoder = torch.triu(
            torch.ones(max_len + 2, max_len + 2, dtype=torch.bool), diagonal=1
        )
        # Target t (0..max_len) may use memory BOS + events strictly before t.
        causal_cross = torch.arange(max_len + 2)[None, :] > torch.arange(max_len + 1)[:, None]
        self.register_buffer("causal_encoder_mask", causal_encoder, persistent=False)
        self.register_buffer("causal_decoder_mask", causal_decoder, persistent=False)
        self.register_buffer("causal_cross_mask", causal_cross, persistent=False)

    @property
    def layers(self) -> int:
        return self.encoder_layers

    @staticmethod
    def _shift_id(x: torch.Tensor) -> torch.Tensor:
        # Padding/missing ids (-1) -> embedding index 0; real [0,255] -> [1,256].
        return (x.clamp(min=-1, max=RAW_CARDINALITY - 1) + 1).long()

    @staticmethod
    def _shift_ext(ext: torch.Tensor | None, like: torch.Tensor) -> torch.Tensor:
        """extension_type ids -> embedding indices. ``None`` means every event is the feed's own (type 0)."""
        if ext is None:
            ext = torch.zeros_like(like)
        if ext.shape != like.shape:
            raise ValueError(f"ext must have shape {tuple(like.shape)}, got {tuple(ext.shape)}")
        return (ext.clamp(min=-1, max=EXT_CARDINALITY - 1) + 1).long()

    def _valid_from_lengths(
        self,
        batch_size: int,
        length: int,
        device: torch.device,
        lengths: torch.Tensor | None,
    ) -> torch.Tensor:
        # Never infer padding from category values: a real event may have a
        # missing/unknown category (-1). Sequence lengths are the source of truth.
        if lengths is None:
            return torch.ones((batch_size, length), dtype=torch.bool, device=device)
        if lengths.ndim != 1 or lengths.shape[0] != batch_size:
            raise ValueError("lengths must have shape [B]")
        if torch.any(lengths < 0) or torch.any(lengths > length):
            raise ValueError(f"lengths values must be within [0,{length}]")
        steps = torch.arange(length, device=device)[None, :]
        return steps < lengths.long()[:, None]

    def encode(
        self,
        vec: torch.Tensor,
        cat: torch.Tensor,
        typ: torch.Tensor,
        src: torch.Tensor,
        present: torch.Tensor,
        lengths: torch.Tensor | None = None,
        ext: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Return encoder memory [B,L+1,D], with BOS at memory position 0."""
        b, length = cat.shape
        if length > self.max_len + 1:
            raise ValueError(
                f"Sequence length {length} exceeds max_len+1={self.max_len + 1} "
                "(max_len is the conditioning-history limit)"
            )
        valid = self._valid_from_lengths(b, length, cat.device, lengths)
        x = (
            self.item_proj(vec)
            + self.cat_emb(self._shift_id(cat))
            + self.type_emb(self._shift_id(typ))
            + self.source_emb(self._shift_id(src))
            + self.embedding_present(present.long())
            + self.ext_emb(self._shift_ext(ext, cat))
        )
        x = torch.cat([self.bos.expand(b, -1, -1), x], dim=1)
        pos = torch.arange(length + 1, device=x.device)[None, :].expand(b, -1)
        valid_with_bos = torch.cat([
            torch.ones((b, 1), dtype=torch.bool, device=cat.device), valid
        ], dim=1)
        key_padding_mask = ~valid_with_bos
        causal_mask = self.causal_encoder_mask[: length + 1, : length + 1]
        for block in self.encoder.layers:
            x = block(
                x,
                position_ids=pos,
                attn_mask=causal_mask,
                key_padding_mask=key_padding_mask,
                query_mask=valid_with_bos,
            )
        return self.encoder_norm(x) * valid_with_bos.unsqueeze(-1).to(x.dtype)

    def query(self, vec: torch.Tensor, cat: torch.Tensor, present: torch.Tensor) -> torch.Tensor:
        """Build decoder query tokens using item/category/presence only."""
        q = (
            self.item_proj(vec)
            + self.cat_emb(self._shift_id(cat))
            + self.embedding_present(present.long())
        )
        return self.query_norm(q)

    def _decode(
        self,
        query_tokens: torch.Tensor,
        memory: torch.Tensor,
        *,
        query_positions: torch.Tensor,
        self_attn_mask: torch.Tensor,
        cross_attn_mask: torch.Tensor,
        query_padding_mask: torch.Tensor | None = None,
        memory_padding_mask: torch.Tensor | None = None,
        query_valid_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        b, q_len, _ = query_tokens.shape
        if query_positions.shape != (b, q_len):
            raise ValueError("query_positions must have shape [B,Q]")
        query_positions = query_positions.clamp(0, self.max_len + 1)
        memory_positions = torch.arange(memory.shape[1], device=memory.device)[None, :].expand(b, -1)
        x = query_tokens
        for layer in self.decoder.layers:
            x = layer["self_block"](
                x,
                position_ids=query_positions,
                attn_mask=self_attn_mask,
                key_padding_mask=query_padding_mask,
                query_mask=query_valid_mask,
            )
            x = layer["cross_block"](
                x,
                memory,
                query_position_ids=query_positions,
                memory_position_ids=memory_positions,
                attn_mask=cross_attn_mask,
                memory_padding_mask=memory_padding_mask,
                query_mask=query_valid_mask,
            )
        return self.decoder_norm(x)

    def forward_embeddings(
        self,
        vec: torch.Tensor,
        cat: torch.Tensor,
        typ: torch.Tensor,
        src: torch.Tensor,
        present: torch.Tensor,
        lengths: torch.Tensor | None = None,
        ext: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Decode each event query from its prefix; returns [B,L,D]."""
        b, length = cat.shape
        if length > self.max_len + 1:
            raise ValueError(
                f"Sequence length {length} exceeds max_len+1={self.max_len + 1} "
                "(max_len is the conditioning-history limit)"
            )
        valid = self._valid_from_lengths(b, length, cat.device, lengths)
        if lengths is None:
            lengths = torch.full((b,), length, dtype=torch.long, device=cat.device)
        memory = self.encode(vec, cat, typ, src, present, lengths=lengths, ext=ext)
        event_queries = self.query(vec, cat, present)
        decoder_bos = self.decoder_bos.expand(b, -1, -1)
        query_tokens = torch.cat([decoder_bos, event_queries], dim=1)

        # Decoder position 0 is DEC_BOS; event t is position t+1.
        event_positions = torch.arange(1, length + 1, device=cat.device)[None, :].expand(b, -1)
        bos_position = torch.zeros((b, 1), dtype=torch.long, device=cat.device)
        positions = torch.cat([bos_position, event_positions], dim=1)
        query_valid = torch.cat([
            torch.ones((b, 1), dtype=torch.bool, device=cat.device), valid
        ], dim=1)
        query_padding = ~query_valid
        memory_padding = torch.cat([
            torch.zeros((b, 1), dtype=torch.bool, device=cat.device), ~valid
        ], dim=1)

        # Decoder row t+1 (event t) sees decoder BOS + q_0..q_t.
        self_mask = self.causal_decoder_mask[: length + 1, : length + 1]
        # Decoder BOS only sees encoder BOS. Target event t sees BOS + history <t.
        cross_mask = torch.ones((length + 1, length + 1), dtype=torch.bool, device=cat.device)
        cross_mask[0, 0] = False
        cross_mask[1:, :] = self.causal_cross_mask[:length, : length + 1]

        decoded = self._decode(
            query_tokens,
            memory,
            query_positions=positions,
            self_attn_mask=self_mask,
            cross_attn_mask=cross_mask,
            query_padding_mask=query_padding,
            memory_padding_mask=memory_padding,
            query_valid_mask=query_valid,
        )
        return decoded[:, 1:, :]

    def classify(self, z: torch.Tensor) -> torch.Tensor:
        return self.classifier(z)

    def forward(
        self,
        vec: torch.Tensor,
        cat: torch.Tensor,
        typ: torch.Tensor,
        src: torch.Tensor,
        present: torch.Tensor,
        lengths: torch.Tensor | None = None,
        ext: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Logits [B,L,C]; target event type/source are never query inputs."""
        return self.classify(self.forward_embeddings(vec, cat, typ, src, present, lengths=lengths, ext=ext))

    def predict_candidate_embeddings(
        self,
        history_vec: torch.Tensor,
        history_cat: torch.Tensor,
        history_typ: torch.Tensor,
        history_src: torch.Tensor,
        history_present: torch.Tensor,
        history_lengths: torch.Tensor,
        candidate_vec: torch.Tensor,
        candidate_cat: torch.Tensor,
        candidate_present: torch.Tensor,
        candidate_mask: torch.Tensor | None = None,
        history_ext: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Return [B,M,D] decoder states for candidate queries.

        ``history_ext`` is the extension_type of every history event (None = all 0). Candidates are new events
        of the feed itself, i.e. extension_type 0 by definition, and have no extension feature of their own.

        Decoder inputs are chronological history query tokens followed by all
        candidate queries. A candidate can attend to every history query and
        only itself among candidates. Every candidate receives the same RoPE
        position immediately after the valid history, so candidate order does
        not affect outputs.
        """
        b, hist_width = history_cat.shape
        m = candidate_cat.shape[1]
        if hist_width > self.max_len:
            raise ValueError(f"History width {hist_width} exceeds model max_len={self.max_len}")
        if history_lengths.ndim != 1 or history_lengths.shape[0] != b:
            raise ValueError("history_lengths must have shape [B]")
        lengths = history_lengths.long().clamp(min=0, max=hist_width)
        if torch.any(lengths > self.max_len):
            raise ValueError("history_lengths exceeds max_len")
        history_valid = torch.arange(hist_width, device=history_cat.device)[None, :] < lengths[:, None]
        memory = self.encode(
            history_vec, history_cat, history_typ, history_src, history_present,
            lengths=lengths, ext=history_ext,
        )
        mem_padding = torch.cat([
            torch.zeros((b, 1), dtype=torch.bool, device=history_cat.device),
            ~history_valid,
        ], dim=1)

        # Run decoder history tokens once. These states are exactly the prefix
        # query states that the autoregressive pretraining decoder had available
        # before its next-event query.
        hist_query = self.query(history_vec, history_cat, history_present)
        dec_bos = self.decoder_bos.expand(b, -1, -1)
        hist_tokens = torch.cat([dec_bos, hist_query], dim=1)
        hist_pos = torch.cat([
            torch.zeros((b, 1), dtype=torch.long, device=history_cat.device),
            torch.arange(1, hist_width + 1, device=history_cat.device)[None, :].expand(b, -1),
        ], dim=1)
        hist_valid = torch.cat([
            torch.ones((b, 1), dtype=torch.bool, device=history_cat.device),
            history_valid,
        ], dim=1)
        hist_padding = ~hist_valid
        hist_self_mask = self.causal_decoder_mask[: hist_width + 1, : hist_width + 1]
        hist_cross_mask = torch.ones(
            (hist_width + 1, hist_width + 1), dtype=torch.bool, device=history_cat.device
        )
        hist_cross_mask[0, 0] = False
        for i in range(hist_width):
            # Historical query i sees BOS + encoder states for events <i.
            hist_cross_mask[i + 1, : i + 1] = False

        decoder_history_inputs: list[torch.Tensor] = []
        h = hist_tokens
        for layer in self.decoder.layers:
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
                memory_position_ids=torch.arange(hist_width + 1, device=history_cat.device)[None, :].expand(b, -1),
                attn_mask=hist_cross_mask,
                memory_padding_mask=mem_padding,
                query_mask=hist_valid,
            )

        candidate_base = self.query(candidate_vec, candidate_cat, candidate_present)
        cand_positions = (lengths + 1)[:, None]
        if candidate_mask is None:
            candidate_mask = torch.ones((b, m), dtype=torch.bool, device=history_cat.device)
        if candidate_mask.shape != (b, m):
            raise ValueError("candidate_mask must have shape [B,M]")

        # No candidate can read another candidate. Process bounded chunks and
        # use the compact O(M*H) masked-query form instead of dense O(M^2).
        chunk_size = 64
        outputs: list[torch.Tensor] = []
        for start in range(0, m, chunk_size):
            stop = min(start + chunk_size, m)
            mc = stop - start
            c = candidate_base[:, start:stop]
            c_mask = candidate_mask[:, start:stop]
            for layer_idx, layer in enumerate(self.decoder.layers):
                history_input = decoder_history_inputs[layer_idx]
                # Each candidate gets [DEC_BOS, history query tokens, itself].
                context = torch.cat([
                    history_input[:, None, :, :].expand(-1, mc, -1, -1),
                    c.unsqueeze(2),
                ], dim=2).reshape(b * mc, hist_width + 2, self.d_model)
                query = c.reshape(b * mc, 1, self.d_model)
                context_padding = torch.cat([
                    hist_padding[:, None, :].expand(-1, mc, -1),
                    torch.zeros((b, mc, 1), dtype=torch.bool, device=history_cat.device),
                ], dim=2).reshape(b * mc, hist_width + 2)
                context_positions = torch.cat([
                    torch.arange(hist_width + 1, device=history_cat.device)[None, None, :].expand(b, mc, -1),
                    cand_positions[:, None, :].expand(-1, mc, -1),
                ], dim=2).reshape(b * mc, hist_width + 2)
                query_positions = cand_positions[:, None, :].expand(-1, mc, -1).reshape(b * mc, 1)
                c_self = layer["self_block"].forward_queries_to_context(
                    query, context,
                    query_position_ids=query_positions,
                    context_position_ids=context_positions,
                    key_padding_mask=context_padding,
                ).reshape(b, mc, self.d_model)

                memory_chunk = memory[:, None, :, :].expand(-1, mc, -1, -1).reshape(
                    b * mc, hist_width + 1, self.d_model
                )
                memory_padding_chunk = mem_padding[:, None, :].expand(-1, mc, -1).reshape(
                    b * mc, hist_width + 1
                )
                c = layer["cross_block"](
                    c_self.reshape(b * mc, 1, self.d_model),
                    memory_chunk,
                    query_position_ids=query_positions,
                    memory_position_ids=torch.arange(hist_width + 1, device=history_cat.device)[None, :].expand(b * mc, -1),
                    memory_padding_mask=memory_padding_chunk,
                ).reshape(b, mc, self.d_model)
            c = self.decoder_norm(c)
            outputs.append(c * c_mask.unsqueeze(-1).to(c.dtype))
        return torch.cat(outputs, dim=1) if outputs else candidate_base.new_zeros((b, 0, self.d_model))

    def predict_candidates(
        self,
        history_vec: torch.Tensor,
        history_cat: torch.Tensor,
        history_typ: torch.Tensor,
        history_src: torch.Tensor,
        history_present: torch.Tensor,
        history_lengths: torch.Tensor,
        candidate_vec: torch.Tensor,
        candidate_cat: torch.Tensor,
        candidate_present: torch.Tensor,
        candidate_mask: torch.Tensor | None = None,
        history_ext: torch.Tensor | None = None,
    ) -> torch.Tensor:
        z = self.predict_candidate_embeddings(
            history_vec, history_cat, history_typ, history_src, history_present,
            history_lengths, candidate_vec, candidate_cat, candidate_present,
            candidate_mask=candidate_mask, history_ext=history_ext,
        )
        return self.classify(z)


def make_batch(
    arrs: list[np.ndarray],
    rows: np.ndarray,
    table: np.ndarray,
    device: torch.device,
    history_embedding_resolver=None,
) -> tuple[torch.Tensor, ...]:
    # Layouts from read_histories: (cat, typ, src, eidx, ext, n) or (cat, typ, src, eidx, split, ext, n).
    if len(arrs) == 7:
        cat, typ, src, eidx, embedding_split, ext, n = (a[rows] for a in arrs)
    elif len(arrs) == 6:
        cat, typ, src, eidx, ext, n = (a[rows] for a in arrs)
        embedding_split = None
    else:
        raise ValueError(f"Unexpected history array layout with {len(arrs)} arrays; expected 6 or 7")
    # Trim per-batch padding. It saves attention and embedding-gather work for
    # batches without a max-length history.
    length = max(1, int(n.max(initial=1)))
    cat = cat[:, :length].astype(np.int64, copy=False)
    typ = typ[:, :length].astype(np.int64, copy=False)
    src = src[:, :length].astype(np.int64, copy=False)
    eidx = eidx[:, :length]
    ext = ext[:, :length].astype(np.int64, copy=False)
    if embedding_split is not None:
        if history_embedding_resolver is None:
            raise ValueError("Unified history pretraining requires SplitEmbeddingResolver")
        vec, present = history_embedding_resolver.lookup(eidx, embedding_split[:, :length])
        vec = vec / 64.0
    else:
        vec, present = gather_vecs(table, eidx)

    def to_dev(x, dtype=None):
        t = torch.from_numpy(np.ascontiguousarray(x))
        if dtype is not None:
            t = t.to(dtype=dtype)
        return t.to(device, non_blocking=True)

    return (
        to_dev(vec, torch.float32),
        to_dev(cat, torch.long),
        to_dev(typ, torch.long),
        to_dev(src, torch.long),
        to_dev(present, torch.bool),
        to_dev(ext, torch.long),
        to_dev(n, torch.long),
    )


def position_targets(
    model: HistoryEventTypeModel,
    batch: tuple[torch.Tensor, ...],
    type_lookup: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    vec, cat, typ, src, present, ext, n = batch
    logits = model(vec, cat, typ, src, present, lengths=n, ext=ext)
    y = type_lookup[typ.clamp(min=0, max=RAW_CARDINALITY - 1)]
    pos = torch.arange(typ.shape[1], device=typ.device)[None, :]
    # Targets only for the feed's own events (extension_type 0). Extended (older) events are context only.
    valid = (pos >= 1) & (pos < n[:, None]) & (y >= 0) & (ext == 0)
    return logits, y, valid


def apply_train_tail_holdout_mask(
    valid: torch.Tensor,
    lengths: torch.Tensor,
    batch_rows: np.ndarray,
    train_tail_eval_mask: np.ndarray,
    reserve: int,
) -> torch.Tensor:
    """Exclude reserved suffix targets for selected train-feed rows.

    `valid` is the ordinary target mask (t >= 1 and t < length). For selected
    rows, only t < length-reserve remains trainable. The suffix can therefore
    be evaluated later without its event_type labels contributing to CE.
    """
    selected = train_tail_eval_mask[batch_rows]
    if not selected.any():
        return valid
    selected_t = torch.from_numpy(selected).to(device=valid.device, dtype=torch.bool)
    pos = torch.arange(valid.shape[1], device=valid.device)[None, :]
    prefix_only = pos < (lengths[:, None] - int(reserve))
    valid &= (~selected_t[:, None]) | prefix_only
    return valid


def _autocast(device: torch.device, amp: str):
    if device.type != "cuda" or amp == "none":
        return contextlib.nullcontext()
    dtype = torch.bfloat16 if amp == "bf16" else torch.float16
    return torch.autocast(device_type="cuda", dtype=dtype)


def _compute_metrics(cm: np.ndarray, type_values: np.ndarray, unknown: int = 0) -> dict[str, Any]:
    support = cm.sum(axis=1).astype(np.int64)
    predicted = cm.sum(axis=0).astype(np.int64)
    tp = np.diag(cm).astype(np.float64)
    precision = tp / np.maximum(predicted, 1)
    recall = tp / np.maximum(support, 1)
    f1 = 2 * precision * recall / np.maximum(precision + recall, 1e-12)
    present = support > 0
    total = int(support.sum())
    accuracy = float(tp.sum() / max(total, 1))
    weighted_f1 = float(np.sum(f1 * support) / max(total, 1))
    per_class = {}
    for i, value in enumerate(type_values.tolist()):
        per_class[str(int(value))] = {
            "precision": float(precision[i]),
            "recall": float(recall[i]),
            "f1": float(f1[i]),
            "support": int(support[i]),
            "predicted": int(predicted[i]),
        }
    return {
        "positions": total,
        "unknown_targets": int(unknown),
        "accuracy": accuracy,
        "micro_f1": accuracy,
        "macro_f1": float(f1[present].mean()) if present.any() else 0.0,
        "weighted_f1": weighted_f1,
        "per_class": per_class,
        "confusion_matrix": cm.astype(int).tolist(),
    }


@torch.no_grad()
def evaluate(
    model: HistoryEventTypeModel,
    arrs: list[np.ndarray],
    rows: np.ndarray,
    table: np.ndarray,
    device: torch.device,
    type_lookup: torch.Tensor,
    type_values: np.ndarray,
    batch_size: int,
    amp: str,
    tails: tuple[int, ...] = (0, 1, 3, 5, 10),
    use_tqdm: bool = False,
    history_embedding_resolver=None,
) -> dict[str, Any]:
    if len(arrs) == 7 and history_embedding_resolver is None:
        raise ValueError(
            "Unified history validation received split-aware arrays but no "
            "SplitEmbeddingResolver. Construct the resolver from the train "
            "embedding table and pass it to evaluate()."
        )
    model.eval()
    n_cls = len(type_values)
    matrices = {tail: np.zeros((n_cls, n_cls), dtype=np.int64) for tail in tails}
    unknown = {tail: 0 for tail in tails}
    iterator = range(0, len(rows), batch_size)
    if use_tqdm:
        iterator = tqdm(iterator, desc="valid", leave=False)
    for start in iterator:
        batch_rows = rows[start : start + batch_size]
        batch = make_batch(arrs, batch_rows, table, device, history_embedding_resolver=history_embedding_resolver)
        with _autocast(device, amp):
            logits, y, base_valid = position_targets(model, batch, type_lookup)
        pred = logits.float().argmax(dim=-1)
        n = batch[-1]
        own_event = batch[-2] == 0   # extension_type 0: only the feed's own events are evaluated
        pos = torch.arange(y.shape[1], device=device)[None, :]
        for tail in tails:
            mask = (pos >= 1) & (pos < n[:, None]) & own_event
            if tail > 0:
                mask &= pos >= (n[:, None] - tail)
            unk_mask = mask & (y < 0)
            unknown[tail] += int(unk_mask.sum().item())
            mask &= y >= 0
            if mask.any():
                yt = y[mask].detach().cpu().numpy().astype(np.int64, copy=False)
                yp = pred[mask].detach().cpu().numpy().astype(np.int64, copy=False)
                flat = yt * n_cls + yp
                matrices[tail] += np.bincount(flat, minlength=n_cls * n_cls).reshape(n_cls, n_cls)
    return {
        "all" if tail == 0 else f"tail_{tail}": _compute_metrics(matrices[tail], type_values, unknown[tail])
        for tail in tails
    }


def _majority_baseline(cm: np.ndarray | list[list[int]], majority_class: int) -> dict[str, float]:
    """Metrics of a constant train-majority predictor on this validation slice.

    ``_compute_metrics`` serializes confusion matrices to nested Python lists for
    JSON logging, so normalize the input here before applying NumPy operations.
    """
    cm = np.asarray(cm, dtype=np.int64)
    if cm.ndim != 2 or cm.shape[0] != cm.shape[1]:
        raise ValueError(f"confusion matrix must be square, got shape={cm.shape}")
    if not 0 <= int(majority_class) < cm.shape[0]:
        raise ValueError(
            f"majority_class={majority_class} is outside confusion matrix with "
            f"{cm.shape[0]} classes"
        )
    support = cm.sum(axis=1).astype(np.float64)
    total = float(support.sum())
    if total <= 0:
        return {"accuracy": 0.0, "micro_f1": 0.0, "macro_f1": 0.0, "weighted_f1": 0.0}
    n_present = int((support > 0).sum())
    p = float(support[majority_class] / total)
    f1_majority = 2.0 * p / max(1.0 + p, 1e-12)
    weighted = f1_majority * p
    macro = f1_majority / max(n_present, 1)
    return {"accuracy": p, "micro_f1": p, "macro_f1": macro, "weighted_f1": weighted}


def _save_json(path: Path, value: Any) -> None:
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False), encoding="utf-8")



def warm_start_shared_encoder(
    model: HistoryEventTypeModel,
    old_state: dict[str, torch.Tensor],
) -> tuple[int, int]:
    """Transfer compatible embeddings and MHA/LayerNorm weights from v1/v2.

    GELU FFN tensors, old fusion/cross-attention and classifier are intentionally
    not reused. Encoder attention projections are architecture-compatible; the
    new attention gates, SwiGLU FFNs, decoder and classifier remain freshly init.
    Returns (loaded_tensor_count, reused_encoder_layer_count).
    """
    own_state = model.state_dict()
    compatible: dict[str, torch.Tensor] = {}
    for name in (
        "item_proj", "cat_emb", "type_emb", "source_emb",
        "embedding_present", "query_norm", "bos",
    ):
        for suffix in ("weight", "bias"):
            key = f"{name}.{suffix}"
            if key in old_state and key in own_state and old_state[key].shape == own_state[key].shape:
                compatible[key] = old_state[key]
        if name == "bos" and name in old_state and name in own_state and old_state[name].shape == own_state[name].shape:
            compatible[name] = old_state[name]

    # Old learned absolute positions are intentionally discarded: RoPE has no
    # position table, and retaining both would double-count positional signal.
    for old_name, new_name in (
        ("context_norm.weight", "encoder_norm.weight"),
        ("context_norm.bias", "encoder_norm.bias"),
    ):
        if old_name in old_state and new_name in own_state and old_state[old_name].shape == own_state[new_name].shape:
            compatible[new_name] = old_state[old_name]

    n_old = 0
    while f"encoder.layers.{n_old}.self_attn.in_proj_weight" in old_state:
        prefix = f"encoder.layers.{n_old}."
        old_w = old_state[prefix + "self_attn.in_proj_weight"]
        old_b = old_state.get(prefix + "self_attn.in_proj_bias")
        if old_w.shape[0] % 3 == 0:
            qw, kw, vw = old_w.chunk(3, dim=0)
            for proj_name, tensor in (("q_proj.weight", qw), ("k_proj.weight", kw), ("v_proj.weight", vw)):
                key = prefix + "self_attn." + proj_name
                if key in own_state and own_state[key].shape == tensor.shape:
                    compatible[key] = tensor
            if old_b is not None and old_b.shape[0] % 3 == 0:
                qb, kb, vb = old_b.chunk(3, dim=0)
                for proj_name, tensor in (("q_proj.bias", qb), ("k_proj.bias", kb), ("v_proj.bias", vb)):
                    key = prefix + "self_attn." + proj_name
                    if key in own_state and own_state[key].shape == tensor.shape:
                        compatible[key] = tensor
        for suffix in ("self_attn.out_proj.weight", "self_attn.out_proj.bias",
                       "norm1.weight", "norm1.bias", "norm2.weight", "norm2.bias"):
            key = prefix + suffix
            if key in old_state and key in own_state and old_state[key].shape == own_state[key].shape:
                compatible[key] = old_state[key]
        n_old += 1

    if not compatible:
        raise ValueError("Warm-start checkpoint has no shape-compatible shared encoder weights")
    model.load_state_dict(compatible, strict=False)
    return len(compatible), n_old


def _atomic_torch_save(payload: dict[str, Any], path: Path) -> None:
    """Write a checkpoint to a sibling temporary file, then atomically replace it.

    The previous checkpoint remains intact if serialization is interrupted or
    fails (for example, because the disk is full).
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(
        prefix=f".{path.name}.", suffix=".tmp", dir=str(path.parent)
    )
    os.close(fd)
    tmp_path = Path(tmp_name)
    try:
        torch.save(payload, tmp_path)
        # Flush file contents before publishing the new checkpoint. Open for
        # update so fsync also works on Windows file handles.
        with tmp_path.open("rb+") as f:
            os.fsync(f.fileno())
        os.replace(tmp_path, path)
    except BaseException:
        try:
            tmp_path.unlink(missing_ok=True)
        except Exception:
            pass
        raise


def _checkpoint_payload(
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    scaler: Any,
    epoch: int,
    step: int,
    best_score: float,
    bad_epochs: int,
    type_values: np.ndarray,
    args: argparse.Namespace,
    rng: np.random.Generator,
    resume_state: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Build a self-contained checkpoint for inference or exact training resume.

    `resume_state` is authoritative for new checkpoints. The top-level `epoch`
    field is retained for compatibility with older checkpoints/scripts.
    """
    if resume_state is None:
        resume_state = {
            "phase": "epoch_complete",
            "epoch_index": int(epoch),
            "next_batch_start": 0,
            "epoch_order": None,
            "loss_sum": 0.0,
            "position_sum": 0,
            "batches_seen": 0,
            "epoch_elapsed_seconds": 0.0,
        }
    phase = str(resume_state.get("phase", "epoch_complete"))
    epoch_index = int(resume_state.get("epoch_index", epoch))
    # Legacy semantics: top-level epoch is the number of completed epochs.
    legacy_epoch = epoch_index + 1 if phase == "validation" else epoch_index
    return {
        "model": model.state_dict(),
        "optimizer": optimizer.state_dict(),
        "scaler": scaler.state_dict() if scaler is not None else None,
        "epoch": int(legacy_epoch),
        "step": int(step),
        "best_score": float(best_score),
        "bad_epochs": int(bad_epochs),
        "type_values": type_values.astype(np.int16),
        "config": {
            "d_model": args.d_model,
            "layers": args.encoder_layers,
            "encoder_layers": args.encoder_layers,
            "decoder_layers": args.decoder_layers,
            "heads": args.heads,
            "max_len": args.max_len,
            "dropout": args.dropout,
            "n_classes": int(len(type_values)),
            "architecture": HistoryEventTypeModel.ARCHITECTURE,
            "embedding_scale": 1.0 / 64.0,
            "context_fields": ["category", "item_embedding", "event_type", "event_source", "extension_type", "position"],
            "target_fields": ["category", "item_embedding", "item_embedding_present"],
            "target_extension_types": [0],
            "ext_cardinality": EXT_CARDINALITY,
            "label": "event_type",
            "history_store_id": getattr(args, "history_store_id", None),
        },
        "args": {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
        "resume_state": resume_state,
        "numpy_rng_state": rng.bit_generator.state,
        "numpy_global_rng_state": np.random.get_state(),
        "torch_rng_state": torch.get_rng_state(),
        "cuda_rng_state_all": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
        "python_rng_state": random.getstate(),
    }


def build_adamw_param_groups(
    model: nn.Module,
    weight_decay: float,
) -> list[dict[str, Any]]:
    """Build AdamW groups with decay disabled for biases and normalization.

    All trainable parameters are assigned exactly once. Matrix/embedding
    weights receive ``weight_decay``; every parameter named ``*.bias`` and
    every affine parameter owned directly by a normalization module receives
    zero decay. We intentionally do not use ``parameter.ndim <= 1`` as a
    proxy: learned vectors/tokens outside normalization layers remain in the
    regularized group unless they are biases.
    """
    norm_types: tuple[type[nn.Module], ...] = (
        nn.LayerNorm,
        nn.GroupNorm,
        nn.modules.batchnorm._BatchNorm,
        nn.modules.instancenorm._InstanceNorm,
    )
    # PyTorch versions with a native RMSNorm should get the same treatment.
    rms_norm = getattr(nn, "RMSNorm", None)
    if rms_norm is not None:
        norm_types = (*norm_types, rms_norm)

    norm_param_ids: set[int] = set()
    for module in model.modules():
        if isinstance(module, norm_types):
            norm_param_ids.update(
                id(param)
                for param in module.parameters(recurse=False)
                if param.requires_grad
            )

    decay_params: list[nn.Parameter] = []
    no_decay_params: list[nn.Parameter] = []
    decay_names: list[str] = []
    no_decay_names: list[str] = []
    seen: set[int] = set()

    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        param_id = id(param)
        if param_id in seen:
            raise RuntimeError(f"Parameter {name!r} is registered more than once")
        seen.add(param_id)

        if name.endswith(".bias") or param_id in norm_param_ids:
            no_decay_params.append(param)
            no_decay_names.append(name)
        else:
            decay_params.append(param)
            decay_names.append(name)

    if not decay_params or not no_decay_params:
        raise RuntimeError(
            "Expected non-empty AdamW decay and no-decay groups; "
            f"got decay={len(decay_params)}, no_decay={len(no_decay_params)}"
        )

    # Keep the names in the group metadata for transparent checkpoint/debug
    # inspection without changing the optimizer's parameter semantics.
    groups: list[dict[str, Any]] = [
        {
            "params": decay_params,
            "weight_decay": float(weight_decay),
            "group_name": "decay",
        },
        {
            "params": no_decay_params,
            "weight_decay": 0.0,
            "group_name": "no_decay_bias_and_norm",
        },
    ]
    return groups

def main() -> None:
    ap = argparse.ArgumentParser(formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    ap.add_argument("--data", type=Path, required=True, help="competition root containing train/impressions and train/item_embeddings")
    ap.add_argument("--output", type=Path, required=True)
    ap.add_argument("--max-feeds", type=int, default=400_000, help="0 = use all train feed histories")
    ap.add_argument("--max-parts", type=int, default=0, help="0 = all train parquet parts")
    ap.add_argument("--history-store", type=Path, default=None,
                    help="use the same causal expanded UserHistoryStore as ranker/cache extraction")
    ap.add_argument("--max-len", type=int, default=256, help="maximum number of past events available to a target; pretraining reads max_len+1 events")
    ap.add_argument("--holdout-user-pct", type=int, default=5, help="stable hash fraction of users reserved for validation")
    ap.add_argument("--anon-user-feed-limit", type=int, default=50, help="ids occurring in more feeds than this are treated as anonymous placeholders and split by feed_id; 0 disables")
    ap.add_argument("--holdout", type=int, default=20_000, help="max sampled validation histories; 0 = all held-out histories")
    ap.add_argument(
        "--train-tail-eval-pct", type=float, default=5.0,
        help="percent of optimization feeds whose final suffix is excluded from loss and evaluated separately; 0 disables",
    )
    ap.add_argument(
        "--train-tail-reserve", type=int, default=10,
        help="number of final events withheld from training on selected optimization feeds (must be >=10 for tail-1/3/5/10 reporting)",
    )
    ap.add_argument("--batch", type=int, default=128)
    ap.add_argument("--d-model", type=int, default=192)
    ap.add_argument("--layers", type=int, default=4, help="legacy shorthand: default encoder depth; decoder defaults to max(1, layers//2)")
    ap.add_argument("--encoder-layers", type=int, default=2, help="override encoder depth")
    ap.add_argument("--decoder-layers", type=int, default=4, help="override decoder depth")
    ap.add_argument("--heads", type=int, default=6)
    ap.add_argument("--dropout", type=float, default=0.1)
    ap.add_argument("--epochs", type=int, default=10)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--weight-decay", type=float, default=0.001)
    ap.add_argument("--warmup-steps", type=int, default=500)
    ap.add_argument("--grad-clip", type=float, default=1.0)
    ap.add_argument("--label-smoothing", type=float, default=0.02)
    ap.add_argument("--amp", choices=("bf16", "fp16", "none"), default="bf16")
    ap.add_argument("--primary-tail", type=int, default=5, choices=(1, 3, 5, 10), help="validation suffix used to select best checkpoint")
    ap.add_argument("--patience", type=int, default=4, help="early stopping epochs; 0 disables")
    ap.add_argument("--seed", type=int, default=2026)
    ap.add_argument("--resume", type=Path, default=None, help="resume from last.pt or another compatible checkpoint")
    ap.add_argument("--checkpoint-every-batches", type=int, default=1000, help="atomically save last.pt after this many processed train batches; 0 disables periodic saves (epoch-boundary saves remain enabled)")
    ap.add_argument(
        "--init-checkpoint", type=Path, default=None,
        help=("warm-start compatible embeddings and encoder attention/LayerNorm weights "
              "from an older event checkpoint; new gates, SwiGLU, decoder and classifier "
              "are initialized randomly"),
    )
    ap.add_argument("--no-tensorboard", action="store_true")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()
    args.encoder_layers = int(args.encoder_layers if args.encoder_layers is not None else args.layers)
    args.decoder_layers = int(args.decoder_layers if args.decoder_layers is not None else max(1, args.layers // 2))

    if args.encoder_layers < 1 or args.decoder_layers < 1:
        raise ValueError("--encoder-layers and --decoder-layers must both be >=1")
    if not 1 <= args.holdout_user_pct <= 99:
        raise ValueError("--holdout-user-pct must be in [1,99]")
    if args.max_len < 2:
        raise ValueError("--max-len must be >=2 to have a context and target")
    if args.batch < 1 or args.epochs < 1:
        raise ValueError("--batch and --epochs must be positive")
    if args.checkpoint_every_batches < 0:
        raise ValueError("--checkpoint-every-batches must be >=0")
    if not 0.0 <= args.train_tail_eval_pct < 100.0:
        raise ValueError("--train-tail-eval-pct must be in [0, 100)")
    if args.train_tail_reserve < 10:
        raise ValueError("--train-tail-reserve must be >=10 to report tail-1/3/5/10")
    if args.train_tail_eval_pct > 0 and args.max_len < args.train_tail_reserve + 2:
        raise ValueError("--max-len must be at least train-tail-reserve + 2 when train-tail evaluation is enabled")

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
    torch.set_float32_matmul_precision("high")

    root = args.data.expanduser().resolve()
    out_dir = args.output.expanduser().resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    history_store = None
    history_embedding_resolver = None
    history_store_id = None
    args.history_store = args.history_store.expanduser().resolve() if args.history_store else None
    if args.history_store is not None:
        from user_history_store import UserHistoryStore, SplitEmbeddingResolver, read_user_history_store_meta
        store_meta = read_user_history_store_meta(args.history_store)
        if "train" not in store_meta.get("splits", {}):
            raise ValueError("UserHistoryStore must contain train for history-event pretraining")
        history_store_id = store_meta["store_id"]
        args.history_store_id = history_store_id
        history_store = UserHistoryStore(args.history_store, "train", source_data_root=root)
    if history_store_id is None:
        args.history_store_id = None
    device = torch.device(args.device)
    start_time = time.time()

    parts = sorted((root / "train" / "impressions").glob("part-*.parquet"))
    if args.max_parts > 0:
        parts = parts[: args.max_parts]
    arrs, holdout_mask = read_histories(
        parts, args.max_len + 1, args.max_feeds, args.holdout_user_pct, args.seed,
        anon_user_feed_limit=args.anon_user_feed_limit, history_store=history_store,
    )
    if len(arrs) == 7:
        cat, typ, src, eidx, _embedding_split, ext, lengths = arrs
    else:
        cat, typ, src, eidx, ext, lengths = arrs
    train_rows = np.flatnonzero(~holdout_mask)
    valid_rows = np.flatnonzero(holdout_mask)
    rng = np.random.default_rng(args.seed)
    if args.holdout > 0 and len(valid_rows) > args.holdout:
        valid_rows = rng.choice(valid_rows, size=args.holdout, replace=False)
    if len(train_rows) == 0 or len(valid_rows) == 0:
        raise RuntimeError("Train/validation split is empty")

    # Reserve the final N targets on a deterministic subset of optimization
    # feeds. These suffix labels are never used in CE, and are evaluated as a
    # separate train-feed tail holdout diagnostic after each epoch.
    train_tail_rows = np.empty(0, dtype=np.int64)
    train_tail_eval_mask = np.zeros(len(lengths), dtype=bool)
    if args.train_tail_eval_pct > 0:
        eligible_tail_rows = train_rows[lengths[train_rows] >= args.train_tail_reserve + 2]
        n_tail_rows = int(round(len(eligible_tail_rows) * args.train_tail_eval_pct / 100.0))
        n_tail_rows = min(max(n_tail_rows, 1), len(eligible_tail_rows)) if len(eligible_tail_rows) else 0
        if n_tail_rows == 0:
            raise RuntimeError(
                "No training histories are long enough for --train-tail-reserve; "
                "reduce the reserve or disable --train-tail-eval-pct"
            )
        tail_rng = np.random.default_rng(args.seed + 104729)
        train_tail_rows = np.sort(tail_rng.choice(eligible_tail_rows, size=n_tail_rows, replace=False))
        train_tail_eval_mask[train_tail_rows] = True

    # Define classifier labels strictly from optimization targets. A code that
    # appears only in user-validation or train-tail-held-out targets is unknown.
    train_types = typ[train_rows]
    train_lengths = lengths[train_rows]
    train_pos = np.arange(args.max_len + 1, dtype=np.int64)[None, :]
    # Classifier labels come only from the feed's own events (extension_type 0).
    train_mask = (train_pos >= 1) & (train_pos < train_lengths[:, None]) & (ext[train_rows] == 0)
    if len(train_tail_rows):
        is_tail_feed = train_tail_eval_mask[train_rows]
        train_mask &= (~is_tail_feed[:, None]) | (train_pos < (train_lengths[:, None] - args.train_tail_reserve))
    train_values = train_types[train_mask]
    train_values = train_values[train_values >= 0]
    if train_values.size == 0:
        raise RuntimeError("No event_type targets remain for optimization after train-tail reservation")
    type_values = np.unique(train_values).astype(np.int16)
    if len(type_values) < 2:
        raise RuntimeError(f"Expected >=2 train event_type classes, found {type_values.tolist()}")
    train_counts_by_code = {int(v): int((train_values == v).sum()) for v in type_values}
    majority_type_value = int(max(train_counts_by_code, key=train_counts_by_code.get))
    majority_class_idx = int(np.flatnonzero(type_values == majority_type_value)[0])
    type_lookup_np = np.full(RAW_CARDINALITY, -1, dtype=np.int64)
    type_lookup_np[type_values.astype(np.int64)] = np.arange(len(type_values), dtype=np.int64)
    type_lookup = torch.from_numpy(type_lookup_np).to(device)

    print(
        f"Histories: total={len(lengths):,}, train={len(train_rows):,}, "
        f"valid={len(valid_rows):,}, train_tail_eval={len(train_tail_rows):,}, "
        f"mean_len={lengths.mean():.1f}, p50={np.median(lengths):.0f}, "
        f"p95={np.quantile(lengths, .95):.0f}",
        flush=True,
    )
    print(
        "Event type classes: " + ", ".join(
            f"{int(v)}:{train_counts_by_code[int(v)]:,}" for v in type_values
        ),
        flush=True,
    )

    table, emb_meta = load_embedding_memmap(root / "train")
    # The array layout is the source of truth: seven arrays always carry
    # split-specific embedding indices and therefore must use the resolver.
    if len(arrs) == 7:
        from user_history_store import SplitEmbeddingResolver
        if history_embedding_resolver is None:
            history_embedding_resolver = SplitEmbeddingResolver(root, "train", table)
    elif history_embedding_resolver is not None:
        raise RuntimeError("Unexpected SplitEmbeddingResolver for the non-unified six-array history layout")
    if len(arrs) == 7 and history_embedding_resolver is None:
        raise RuntimeError(
            "Unified history arrays were loaded (7-array layout), but "
            "SplitEmbeddingResolver could not be initialized."
        )
    print(
        f"Embedding table: shape={table.shape}, dtype={table.dtype}; "
        f"model scale=1/64; GPU={device}",
        flush=True,
    )

    model = HistoryEventTypeModel(
        n_classes=len(type_values),
        d_model=args.d_model,
        layers=args.layers,
        encoder_layers=args.encoder_layers,
        decoder_layers=args.decoder_layers,
        heads=args.heads,
        max_len=args.max_len,
        dropout=args.dropout,
    ).to(device)
    if args.init_checkpoint is not None:
        if args.resume is not None:
            raise ValueError("Use only one of --resume and --init-checkpoint")
        init_payload = torch.load(args.init_checkpoint, map_location="cpu", weights_only=False)
        old_state = init_payload.get("model", init_payload.get("model_state"))
        if not isinstance(old_state, dict):
            raise ValueError(f"No model state in warm-start checkpoint: {args.init_checkpoint}")
        n_loaded, n_old = warm_start_shared_encoder(model, old_state)
        print(
            f"Warm-started {n_loaded} tensors from {args.init_checkpoint}; "
            f"reused {n_old} old encoder attention layers. New gated attention, "
            f"SwiGLU blocks, decoder and classifier are initialized from scratch.",
            flush=True,
        )
    optimizer = torch.optim.AdamW(build_adamw_param_groups(model,args.weight_decay), lr=args.lr)
    use_scaler = device.type == "cuda" and args.amp == "fp16"
    scaler = torch.cuda.amp.GradScaler(enabled=use_scaler) if device.type == "cuda" else None

    writer = None
    if not args.no_tensorboard:
        try:
            from tensorboardX import SummaryWriter
            writer = SummaryWriter(log_dir=str(out_dir / "tensorboard"))
        except Exception as exc:
            print(f"TensorBoard unavailable ({exc}); continuing with CSV/JSON logs", flush=True)

    csv_path = out_dir / "metrics.csv"
    csv_exists = csv_path.exists() and args.resume is not None
    csv_file = csv_path.open("a" if csv_exists else "w", newline="", encoding="utf-8")
    csv_writer = csv.DictWriter(
        csv_file,
        fieldnames=[
            "epoch", "train_loss", "train_positions",
            "valid_macro_f1", "valid_weighted_f1", "valid_accuracy",
            "valid_majority_macro_f1", "valid_positions",
            "train_tail5_macro_f1", "train_tail5_weighted_f1", "train_tail5_accuracy", "train_tail5_positions",
            "lr", "seconds",
        ],
    )
    if not csv_exists:
        csv_writer.writeheader()
        csv_file.flush()

    batches_per_epoch = math.ceil(len(train_rows) / args.batch)
    total_steps = max(1, batches_per_epoch * args.epochs)
    warmup_steps = min(max(args.warmup_steps, 0), max(1, total_steps // 10))
    global_step = 0
    start_epoch = 0
    best_score = -float("inf")
    bad_epochs = 0
    resume_phase = "train"
    resume_epoch = 0
    resume_batch_start = 0
    resume_order = None
    resume_loss_sum = 0.0
    resume_position_sum = 0
    resume_batches_seen = 0
    resume_epoch_elapsed = 0.0

    if args.resume is not None:
        ckpt = torch.load(args.resume, map_location="cpu", weights_only=False)
        if not np.array_equal(np.asarray(ckpt["type_values"]), type_values):
            raise ValueError("Resume checkpoint event_type classes differ from the current sampled dataset")
        saved_cfg = ckpt.get("config", {})
        if saved_cfg.get("history_store_id") != history_store_id:
            raise ValueError(
                "Resume checkpoint was created with a different UserHistoryStore "
                f"({saved_cfg.get('history_store_id')!r} != {history_store_id!r})"
            )
        saved_arch = saved_cfg.get("architecture")
        if saved_arch is not None and saved_arch != HistoryEventTypeModel.ARCHITECTURE:
            raise ValueError(
                f"Resume checkpoint architecture {saved_arch!r} != "
                f"{HistoryEventTypeModel.ARCHITECTURE!r}"
            )
        for key, expected in (
            ("encoder_layers", args.encoder_layers),
            ("decoder_layers", args.decoder_layers),
            ("d_model", args.d_model),
            ("heads", args.heads),
            ("max_len", args.max_len),
        ):
            if int(saved_cfg.get(key, -1)) != int(expected):
                raise ValueError(f"Resume checkpoint {key}={saved_cfg.get(key)!r} != current {expected!r}")

        # Changing any of these would silently alter the sampled split, tail
        # mask, order/batch boundaries, or LR schedule during an exact resume.
        saved_args = ckpt.get("args", {})
        exact_resume_args = (
            "max_feeds", "max_parts", "holdout_user_pct", "anon_user_feed_limit",
            "holdout", "train_tail_eval_pct", "train_tail_reserve", "batch",
            "epochs", "warmup_steps", "lr", "weight_decay", "grad_clip",
            "label_smoothing", "amp", "primary_tail", "seed", "dropout",
        )
        for key in exact_resume_args:
            if key in saved_args and saved_args[key] != getattr(args, key):
                raise ValueError(
                    f"Exact resume requires unchanged --{key.replace('_', '-')}: "
                    f"checkpoint={saved_args[key]!r}, current={getattr(args, key)!r}"
                )

        # Resume checkpoints from this script contain the complete architecture;
        # strict loading prevents a silent partial warm start from masquerading as resume.
        model.load_state_dict(ckpt["model"], strict=True)
        optimizer_state = ckpt.get("optimizer")
        if isinstance(optimizer_state, dict) and "state" in optimizer_state and "param_groups" in optimizer_state:
            optimizer.load_state_dict(optimizer_state)
        elif isinstance(optimizer_state, torch.optim.Optimizer):
            # Older best.pt files from this script pickled the optimizer object
            # itself instead of its state_dict. Recover its moments if present.
            optimizer.load_state_dict(optimizer_state.state_dict())
        elif args.resume.name.lower() == "last.pt":
            raise ValueError("last.pt is missing a valid optimizer state; refusing an inexact resume")
        if scaler is not None and ckpt.get("scaler"):
            scaler.load_state_dict(ckpt["scaler"])
        global_step = int(ckpt.get("step", int(ckpt.get("epoch", 0)) * batches_per_epoch))
        best_score = float(ckpt.get("best_score", ckpt.get("best_valid_macro_f1", -float("inf"))))
        bad_epochs = int(ckpt.get("bad_epochs", 0))

        rs = ckpt.get("resume_state")
        if isinstance(rs, dict):
            resume_phase = str(rs.get("phase", "epoch_complete"))
            resume_epoch = int(rs.get("epoch_index", ckpt.get("epoch", 0)))
            resume_batch_start = int(rs.get("next_batch_start", 0))
            resume_order = rs.get("epoch_order")
            if resume_order is not None:
                resume_order = np.asarray(resume_order, dtype=np.int64)
                if resume_order.ndim != 1 or not np.array_equal(np.sort(resume_order), np.sort(train_rows)):
                    raise ValueError("Checkpoint epoch_order does not match the current training split")
            resume_loss_sum = float(rs.get("loss_sum", 0.0))
            resume_position_sum = int(rs.get("position_sum", 0))
            resume_batches_seen = int(rs.get("batches_seen", 0))
            resume_epoch_elapsed = float(rs.get("epoch_elapsed_seconds", 0.0))
            if resume_phase not in {"train", "validation", "epoch_complete"}:
                raise ValueError(f"Unknown checkpoint resume phase: {resume_phase!r}")
            if resume_phase == "train" and resume_order is None:
                raise ValueError("Mid-epoch checkpoint is missing its saved epoch_order")
            if resume_batch_start < 0 or (resume_order is not None and resume_batch_start > len(resume_order)):
                raise ValueError("Checkpoint next_batch_start is outside the saved epoch_order")
            if resume_phase == "epoch_complete":
                resume_phase = "train"
                resume_order = None
                resume_batch_start = 0
                resume_loss_sum = 0.0
                resume_position_sum = 0
                resume_epoch_elapsed = 0.0
        else:
            # Backward compatibility with old last.pt files: their top-level
            # epoch already means the number of fully completed epochs.
            resume_phase = "train"
            resume_epoch = int(ckpt["epoch"])
            resume_batch_start = 0
            resume_order = None
            resume_loss_sum = 0.0
            resume_position_sum = 0
            resume_epoch_elapsed = 0.0

        start_epoch = resume_epoch
        if ckpt.get("numpy_rng_state"):
            rng.bit_generator.state = ckpt["numpy_rng_state"]
        if ckpt.get("numpy_global_rng_state") is not None:
            np.random.set_state(ckpt["numpy_global_rng_state"])
        if ckpt.get("torch_rng_state") is not None:
            torch.set_rng_state(ckpt["torch_rng_state"])
        if device.type == "cuda" and ckpt.get("cuda_rng_state_all") is not None:
            torch.cuda.set_rng_state_all(ckpt["cuda_rng_state_all"])
        if ckpt.get("python_rng_state") is not None:
            random.setstate(ckpt["python_rng_state"])
        print(
            f"Resumed from {args.resume}: phase={resume_phase}, epoch={start_epoch + 1}, "
            f"batch_start={resume_batch_start:,}, step={global_step:,}, best={best_score:.5f}; ",
            # f"optimizer={'restored' if isinstance(optimizer_state, dict) else 'not present'}",
            flush=True,
        )

    amp_active = args.amp if device.type == "cuda" else "none"
    tail_key = f"tail_{args.primary_tail}"
    history_jsonl = (out_dir / "history.jsonl").open("a" if args.resume else "w", encoding="utf-8")

    try:
        for epoch in range(start_epoch, args.epochs):
            # A validation-phase checkpoint means the whole training epoch has
            # already completed. Re-run validation, but NEVER replay its batches.
            run_validation_only = (resume_phase == "validation" and epoch == resume_epoch)
            epoch_started_at = time.time()
            epoch_elapsed_base = resume_epoch_elapsed if epoch == resume_epoch else 0.0
            lr_now = float(optimizer.param_groups[0]["lr"])

            if run_validation_only:
                loss_sum = resume_loss_sum
                position_sum = resume_position_sum
                train_loss = loss_sum / max(position_sum, 1)
                order = None
                print(
                    f"Resuming epoch {epoch + 1} directly at validation; "
                    f"training batches already completed ({position_sum:,} target positions).",
                    flush=True,
                )
            else:
                model.train()
                if epoch == resume_epoch and resume_phase == "train" and resume_order is not None:
                    order = resume_order
                    batch_start_resume = resume_batch_start
                    loss_sum = resume_loss_sum
                    position_sum = resume_position_sum
                else:
                    order = rng.permutation(train_rows)
                    batch_start_resume = 0
                    loss_sum = 0.0
                    position_sum = 0

                batches_seen = resume_batches_seen if (epoch == resume_epoch and resume_phase == "train") else 0
                # Publish a valid starting checkpoint before the first update.
                if not (epoch == resume_epoch and resume_phase == "train" and resume_order is not None):
                    initial_state = {
                        "phase": "train",
                        "epoch_index": int(epoch),
                        "next_batch_start": 0,
                        "epoch_order": order.copy(),
                        "loss_sum": 0.0,
                        "position_sum": 0,
                        "batches_seen": int(batches_seen),
                        "epoch_elapsed_seconds": float(epoch_elapsed_base),
                    }
                    _atomic_torch_save(
                        _checkpoint_payload(
                            model, optimizer, scaler, epoch, global_step, best_score,
                            bad_epochs, type_values, args, rng, initial_state,
                        ),
                        out_dir / "last.pt",
                    )

                bar = tqdm(
                    range(batch_start_resume, len(order), args.batch),
                    total=math.ceil(max(0, len(order) - batch_start_resume) / args.batch),
                    desc=f"epoch {epoch + 1}/{args.epochs}",
                    dynamic_ncols=True,
                )
                for batch_start in bar:
                    rows = order[batch_start : batch_start + args.batch]
                    batch = make_batch(
                        arrs, rows, table, device,
                        history_embedding_resolver=history_embedding_resolver,
                    )
                    lr_scale = (
                        min(1.0, (global_step + 1) / max(warmup_steps, 1))
                        if global_step < warmup_steps
                        else 0.5 * (
                            1.0 + math.cos(
                                math.pi * min(
                                    global_step - warmup_steps,
                                    max(total_steps - warmup_steps, 1),
                                ) / max(total_steps - warmup_steps, 1)
                            )
                        )
                    )
                    lr_now = args.lr * lr_scale
                    for group in optimizer.param_groups:
                        group["lr"] = lr_now

                    optimizer.zero_grad(set_to_none=True)
                    with _autocast(device, amp_active):
                        logits, y, valid = position_targets(model, batch, type_lookup)
                        valid = apply_train_tail_holdout_mask(
                            valid, batch[-1], rows, train_tail_eval_mask, args.train_tail_reserve
                        )
                        has_targets = bool(valid.any())
                        if has_targets:
                            loss = F.cross_entropy(
                                logits[valid].float(), y[valid],
                                label_smoothing=args.label_smoothing,
                            )

                    if has_targets:
                        n_pos = int(valid.sum().item())
                        if scaler is not None and use_scaler:
                            scaler.scale(loss).backward()
                            scaler.unscale_(optimizer)
                            nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
                            scaler.step(optimizer)
                            scaler.update()
                        else:
                            loss.backward()
                            nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
                            optimizer.step()
                        global_step += 1
                        loss_sum += float(loss.detach()) * n_pos
                        position_sum += n_pos
                        bar.set_postfix(
                            loss=f"{float(loss.detach()):.4f}",
                            pos=f"{position_sum:,}",
                            lr=f"{lr_now:.1e}",
                        )
                        if writer is not None:
                            writer.add_scalar("train/loss_step", float(loss.detach()), global_step)
                            writer.add_scalar("train/lr", lr_now, global_step)
                    else:
                        bar.set_postfix(pos=f"{position_sum:,}", lr=f"{lr_now:.1e}")

                    # Cursor points to the FIRST batch not yet optimized.
                    next_batch_start = min(batch_start + len(rows), len(order))
                    batches_seen += 1
                    if args.checkpoint_every_batches > 0 and batches_seen % args.checkpoint_every_batches == 0:
                        progress_state = {
                            "phase": "train",
                            "epoch_index": int(epoch),
                            "next_batch_start": int(next_batch_start),
                            "epoch_order": order.copy(),
                            "loss_sum": float(loss_sum),
                            "position_sum": int(position_sum),
                            "batches_seen": int(batches_seen),
                            "epoch_elapsed_seconds": float(epoch_elapsed_base + time.time() - epoch_started_at),
                        }
                        _atomic_torch_save(
                            _checkpoint_payload(
                                model, optimizer, scaler, epoch, global_step, best_score,
                                bad_epochs, type_values, args, rng, progress_state,
                            ),
                            out_dir / "last.pt",
                        )
                        bar.write(
                            f"  checkpoint saved after {batches_seen:,} train batches "
                            f"({next_batch_start:,}/{len(order):,} feed rows; "
                            f"optimizer steps={global_step:,})"
                        )

                train_loss = loss_sum / max(position_sum, 1)
                # Critical ordering: save the completed model/optimizer BEFORE
                # validation. If validation crashes, resume starts at validation.
                validation_state = {
                    "phase": "validation",
                    "epoch_index": int(epoch),
                    "next_batch_start": int(len(order)),
                    "epoch_order": None,
                    "loss_sum": float(loss_sum),
                    "position_sum": int(position_sum),
                    "batches_seen": int(batches_seen),
                    "epoch_elapsed_seconds": float(epoch_elapsed_base + time.time() - epoch_started_at),
                }
                _atomic_torch_save(
                    _checkpoint_payload(
                        model, optimizer, scaler, epoch, global_step, best_score,
                        bad_epochs, type_values, args, rng, validation_state,
                    ),
                    out_dir / "last.pt",
                )

            val = evaluate(
                model, arrs, valid_rows, table, device, type_lookup, type_values,
                args.batch, amp_active, tails=(0, 1, 3, 5, 10), use_tqdm=True,
                history_embedding_resolver=history_embedding_resolver,
            )
            train_tail = {}
            train_tail_majority_baseline = {}
            if len(train_tail_rows):
                train_tail = evaluate(
                    model, arrs, train_tail_rows, table, device, type_lookup, type_values,
                    args.batch, amp_active, tails=(1, 3, 5, 10), use_tqdm=True,
                    history_embedding_resolver=history_embedding_resolver,
                )
                train_tail_majority_baseline = {
                    name: _majority_baseline(metrics["confusion_matrix"], majority_class_idx)
                    for name, metrics in train_tail.items()
                }
            primary = val[tail_key]
            majority_baseline = {
                name: _majority_baseline(metrics["confusion_matrix"], majority_class_idx)
                for name, metrics in val.items()
            }
            score = float(primary["macro_f1"])
            epoch_seconds = epoch_elapsed_base + time.time() - epoch_started_at
            record = {
                "epoch": epoch + 1,
                "train_loss": train_loss,
                "train_positions": position_sum,
                "valid_macro_f1": score,
                "valid_weighted_f1": float(primary["weighted_f1"]),
                "valid_accuracy": float(primary["accuracy"]),
                "valid_majority_macro_f1": float(majority_baseline[tail_key]["macro_f1"]),
                "valid_positions": int(primary["positions"]),
                "train_tail5_macro_f1": float(train_tail.get("tail_5", {}).get("macro_f1", 0.0)),
                "train_tail5_weighted_f1": float(train_tail.get("tail_5", {}).get("weighted_f1", 0.0)),
                "train_tail5_accuracy": float(train_tail.get("tail_5", {}).get("accuracy", 0.0)),
                "train_tail5_positions": int(train_tail.get("tail_5", {}).get("positions", 0)),
                "lr": lr_now if position_sum else 0.0,
                "seconds": epoch_seconds,
            }

            improved = score > best_score + 1e-7
            if improved:
                best_score = score
                bad_epochs = 0
                best_state = {
                    "phase": "epoch_complete",
                    "epoch_index": int(epoch + 1),
                    "next_batch_start": 0,
                    "epoch_order": None,
                    "loss_sum": 0.0,
                    "position_sum": 0,
                    "batches_seen": 0,
                    "epoch_elapsed_seconds": 0.0,
                }
                best_payload = _checkpoint_payload(
                    model, optimizer, scaler, epoch + 1, global_step, best_score,
                    bad_epochs, type_values, args, rng, best_state,
                )
                best_payload.update({
                    "best_valid_macro_f1": best_score,
                    "primary_tail": args.primary_tail,
                    "decoder": "causal_history_queries_plus_candidate_queries",
                    "attention": "gated_multihead_self_and_cross_attention",
                    "feed_forward": "SwiGLU",
                })
                _atomic_torch_save(best_payload, out_dir / "best.pt")
                print(f"  saved new best checkpoint: macro-F1={best_score:.5f}", flush=True)
            else:
                bad_epochs += 1

            report = {
                "epoch": epoch + 1,
                "global_step": global_step,
                "train": {"loss": train_loss, "positions": position_sum},
                "validation": val,
                "train_tail_holdout": train_tail,
                "train_tail_majority_baseline": train_tail_majority_baseline,
                "train_tail_holdout_config": {
                    "feed_pct": args.train_tail_eval_pct,
                    "reserved_events": args.train_tail_reserve,
                    "feeds": int(len(train_tail_rows)),
                },
                "majority_baseline": majority_baseline,
                "train_majority_event_type": majority_type_value,
                "primary_metric": {"tail": args.primary_tail, "macro_f1": score},
                "epoch_seconds": epoch_seconds,
                "elapsed_seconds": time.time() - start_time,
            }

            # Commit the epoch as complete before writing human-readable logs.
            # If the process dies while writing metrics, resume will not retrain
            # or revalidate an epoch whose results have already been computed.
            completed_state = {
                "phase": "epoch_complete",
                "epoch_index": int(epoch + 1),
                "next_batch_start": 0,
                "epoch_order": None,
                "loss_sum": 0.0,
                "position_sum": 0,
                "batches_seen": 0,
                "epoch_elapsed_seconds": 0.0,
            }
            _atomic_torch_save(
                _checkpoint_payload(
                    model, optimizer, scaler, epoch + 1, global_step, best_score,
                    bad_epochs, type_values, args, rng, completed_state,
                ),
                out_dir / "last.pt",
            )

            csv_writer.writerow(record)
            csv_file.flush()
            history_jsonl.write(json.dumps(report, ensure_ascii=False) + "\n")
            history_jsonl.flush()
            _save_json(out_dir / "latest_metrics.json", report)
            print(
                f"\nEpoch {epoch + 1}: train CE={train_loss:.5f} ({position_sum:,} positions) | "
                f"tail-{args.primary_tail} macro-F1={score:.5f} "
                f"(majority={majority_baseline[tail_key]['macro_f1']:.5f}), "
                f"weighted-F1={primary['weighted_f1']:.5f}, accuracy={primary['accuracy']:.5f} "
                f"({primary['positions']:,} targets) | "
                f"{epoch_seconds:.1f}s",
                flush=True,
            )
            for name, metrics in val.items():
                print(
                    f"  {name:>7s}: macro-F1={metrics['macro_f1']:.5f} "
                    f"weighted-F1={metrics['weighted_f1']:.5f} "
                    f"acc={metrics['accuracy']:.5f} n={metrics['positions']:,} "
                    f"unknown={metrics['unknown_targets']}",
                    flush=True,
                )
            if train_tail:
                print("  train-feed suffix holdout (suffix targets excluded from CE):", flush=True)
                for name, metrics in train_tail.items():
                    base = train_tail_majority_baseline[name]
                    print(
                        f"    {name:>7s}: macro-F1={metrics['macro_f1']:.5f} "
                        f"weighted-F1={metrics['weighted_f1']:.5f} "
                        f"acc={metrics['accuracy']:.5f} n={metrics['positions']:,} "
                        f"majority={base['macro_f1']:.5f} unknown={metrics['unknown_targets']}",
                        flush=True,
                    )
            for cls, metrics in primary["per_class"].items():
                print(
                    f"    type={cls:>3s}: F1={metrics['f1']:.4f} "
                    f"P={metrics['precision']:.4f} R={metrics['recall']:.4f} "
                    f"support={metrics['support']:,} pred={metrics['predicted']:,}",
                    flush=True,
                )
            if writer is not None:
                writer.add_scalar("train/loss_epoch", train_loss, epoch + 1)
                for name, metrics in val.items():
                    writer.add_scalar(f"valid/{name}_macro_f1", metrics["macro_f1"], epoch + 1)
                    writer.add_scalar(f"valid/{name}_weighted_f1", metrics["weighted_f1"], epoch + 1)
                    writer.add_scalar(f"valid/{name}_accuracy", metrics["accuracy"], epoch + 1)
                    writer.add_scalar(
                        f"valid/{name}_majority_macro_f1",
                        majority_baseline[name]["macro_f1"], epoch + 1,
                    )
                for name, metrics in train_tail.items():
                    writer.add_scalar(f"train_tail_holdout/{name}_macro_f1", metrics["macro_f1"], epoch + 1)
                    writer.add_scalar(f"train_tail_holdout/{name}_weighted_f1", metrics["weighted_f1"], epoch + 1)
                    writer.add_scalar(f"train_tail_holdout/{name}_accuracy", metrics["accuracy"], epoch + 1)
                for cls, metrics in primary["per_class"].items():
                    writer.add_scalar(f"valid/{tail_key}/type_{cls}_f1", metrics["f1"], epoch + 1)

            if args.patience > 0 and bad_epochs >= args.patience:
                print(f"Early stopping: no improvement for {bad_epochs} epochs", flush=True)
                break

            # Subsequent iterations in this process start a fresh epoch.
            resume_phase = "train"
            resume_epoch = epoch + 1
            resume_order = None
            resume_batch_start = 0
            resume_loss_sum = 0.0
            resume_position_sum = 0
            resume_batches_seen = 0
            resume_epoch_elapsed = 0.0
    finally:
        history_jsonl.close()
        csv_file.close()
        if writer is not None:
            writer.close()

    print(
        f"Training complete. Best {tail_key} macro-F1={best_score:.5f}; "
        f"checkpoints: {out_dir / 'best.pt'} and {out_dir / 'last.pt'}; "
        f"elapsed={time.time() - start_time:.1f}s",
        flush=True,
    )


if __name__ == "__main__":
    main()
