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
import random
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
    # category, type, source: int16; embedding index: int32; length: int16.
    chunks: list[list[np.ndarray]] = [[] for _ in range(5)]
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
            # An actual missing embedding is -1; preserve it separately from
            # padding through the event-valid mask/sequence length.
            chunks[0].append(cat)
            chunks[1].append(typ)
            chunks[2].append(src)
            chunks[3].append(eidx)
            chunks[4].append(n.astype(np.int16, copy=False))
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


class HistoryEventTypeModel(nn.Module):
    """Causal history encoder + candidate-feature-conditioned event-type head."""

    def __init__(
        self,
        n_classes: int,
        d_model: int = 192,
        layers: int = 4,
        heads: int = 6,
        max_len: int = 256,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        if d_model % heads:
            raise ValueError(f"d_model={d_model} must be divisible by heads={heads}")
        self.n_classes = int(n_classes)
        self.max_len = int(max_len)
        self.item_proj = nn.Linear(EMBED_DIM, d_model)
        # id 0 is padding; real ids 0..255 are shifted by +1.
        self.cat_emb = nn.Embedding(RAW_CARDINALITY + 1, d_model, padding_idx=0)
        self.type_emb = nn.Embedding(RAW_CARDINALITY + 1, d_model, padding_idx=0)
        self.source_emb = nn.Embedding(RAW_CARDINALITY + 1, d_model, padding_idx=0)
        self.embedding_present = nn.Embedding(2, d_model)
        self.position_emb = nn.Embedding(max_len + 1, d_model)
        self.bos = nn.Parameter(torch.zeros(1, 1, d_model))

        enc_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=heads,
            dim_feedforward=4 * d_model,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(enc_layer, num_layers=layers, enable_nested_tensor=False)
        self.context_norm = nn.LayerNorm(d_model)
        self.query_norm = nn.LayerNorm(d_model)
        self.classifier = nn.Sequential(
            nn.Linear(3 * d_model, 2 * d_model),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(2 * d_model, d_model),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model, n_classes),
        )
        causal = torch.triu(torch.ones(max_len + 1, max_len + 1, dtype=torch.bool), diagonal=1)
        self.register_buffer("causal_mask", causal, persistent=False)

    @staticmethod
    def _shift_id(x: torch.Tensor) -> torch.Tensor:
        # Padding/missing ids (-1) -> embedding index 0; real [0,255] -> [1,256].
        return (x.clamp(min=-1, max=RAW_CARDINALITY - 1) + 1).long()

    def encode(
        self,
        vec: torch.Tensor,
        cat: torch.Tensor,
        typ: torch.Tensor,
        src: torch.Tensor,
        present: torch.Tensor,
    ) -> torch.Tensor:
        """Return [B,L+1,D]; position t is state after exactly t history events."""
        b, length = cat.shape
        if length > self.max_len:
            raise ValueError(f"Sequence length {length} exceeds model max_len={self.max_len}")
        x = (
            self.item_proj(vec)
            + self.cat_emb(self._shift_id(cat))
            + self.type_emb(self._shift_id(typ))
            + self.source_emb(self._shift_id(src))
            + self.embedding_present(present.long())
        )
        x = torch.cat([self.bos.expand(b, -1, -1), x], dim=1)
        pos = torch.arange(length + 1, device=x.device)
        x = x + self.position_emb(pos)[None, :, :]
        h = self.encoder(x, mask=self.causal_mask[: length + 1, : length + 1])
        return self.context_norm(h)

    def query(self, vec: torch.Tensor, cat: torch.Tensor, present: torch.Tensor) -> torch.Tensor:
        """Target representation: category + item embedding + presence; no type/source."""
        q = self.item_proj(vec) + self.cat_emb(self._shift_id(cat)) + self.embedding_present(present.long())
        return self.query_norm(q)

    def classify(self, h: torch.Tensor, q: torch.Tensor) -> torch.Tensor:
        return self.classifier(torch.cat([h, q, h * q], dim=-1))

    def forward(
        self,
        vec: torch.Tensor,
        cat: torch.Tensor,
        typ: torch.Tensor,
        src: torch.Tensor,
        present: torch.Tensor,
    ) -> torch.Tensor:
        """Logits [B,L,C] for event t, conditioned on events <t and target features."""
        states = self.encode(vec, cat, typ, src, present)[:, :-1]
        queries = self.query(vec, cat, present)
        return self.classify(states, queries)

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
    ) -> torch.Tensor:
        """Score every candidate as the *next* event after the full history.

        History tensors are chronological [B,H,...]. Candidate tensors are
        [B,M,...]. Returns logits [B,M,C]. The state at index `history_lengths`
        is used (after all H real events), and candidate queries contain no
        event_type or event_source input.
        """
        states = self.encode(
            history_vec, history_cat, history_typ, history_src, history_present
        )
        if history_lengths.ndim != 1 or history_lengths.shape[0] != states.shape[0]:
            raise ValueError("history_lengths must have shape [B]")
        lengths = history_lengths.long()
        if torch.any(lengths < 0) or torch.any(lengths > history_cat.shape[1]):
            raise ValueError("history_lengths contains a value outside [0, H]")
        batch_idx = torch.arange(states.shape[0], device=states.device)
        h = states[batch_idx, lengths]
        q = self.query(candidate_vec, candidate_cat, candidate_present)
        return self.classify(h[:, None, :].expand_as(q), q)


def make_batch(
    arrs: list[np.ndarray],
    rows: np.ndarray,
    table: np.ndarray,
    device: torch.device,
) -> tuple[torch.Tensor, ...]:
    cat, typ, src, eidx, n = (a[rows] for a in arrs)
    # Trim per-batch padding. It saves attention and embedding-gather work for
    # batches without a max-length history.
    length = max(1, int(n.max(initial=1)))
    cat = cat[:, :length].astype(np.int64, copy=False)
    typ = typ[:, :length].astype(np.int64, copy=False)
    src = src[:, :length].astype(np.int64, copy=False)
    eidx = eidx[:, :length]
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
        to_dev(n, torch.long),
    )


def position_targets(
    model: HistoryEventTypeModel,
    batch: tuple[torch.Tensor, ...],
    type_lookup: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    vec, cat, typ, src, present, n = batch
    logits = model(vec, cat, typ, src, present)
    y = type_lookup[typ.clamp(min=0, max=RAW_CARDINALITY - 1)]
    pos = torch.arange(typ.shape[1], device=typ.device)[None, :]
    valid = (pos >= 1) & (pos < n[:, None]) & (y >= 0)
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
) -> dict[str, Any]:
    model.eval()
    n_cls = len(type_values)
    matrices = {tail: np.zeros((n_cls, n_cls), dtype=np.int64) for tail in tails}
    unknown = {tail: 0 for tail in tails}
    iterator = range(0, len(rows), batch_size)
    if use_tqdm:
        iterator = tqdm(iterator, desc="valid", leave=False)
    for start in iterator:
        batch_rows = rows[start : start + batch_size]
        batch = make_batch(arrs, batch_rows, table, device)
        with _autocast(device, amp):
            logits, y, base_valid = position_targets(model, batch, type_lookup)
        pred = logits.float().argmax(dim=-1)
        n = batch[-1]
        pos = torch.arange(y.shape[1], device=device)[None, :]
        for tail in tails:
            mask = (pos >= 1) & (pos < n[:, None])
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
) -> dict[str, Any]:
    return {
        "model": model.state_dict(),
        "optimizer": optimizer.state_dict(),
        "scaler": scaler.state_dict() if scaler is not None else None,
        "epoch": int(epoch),
        "step": int(step),
        "best_score": float(best_score),
        "bad_epochs": int(bad_epochs),
        "type_values": type_values.astype(np.int16),
        "config": {
            "d_model": args.d_model,
            "layers": args.layers,
            "heads": args.heads,
            "max_len": args.max_len,
            "dropout": args.dropout,
            "n_classes": int(len(type_values)),
            "embedding_scale": 1.0 / 64.0,
            "context_fields": ["category", "item_embedding", "event_type", "event_source", "position"],
            "target_fields": ["category", "item_embedding", "item_embedding_present"],
            "label": "event_type",
        },
        "args": {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
        "numpy_rng_state": rng.bit_generator.state,
        "torch_rng_state": torch.get_rng_state(),
        "cuda_rng_state_all": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
        "python_rng_state": random.getstate(),
    }


def main() -> None:
    ap = argparse.ArgumentParser(formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    ap.add_argument("--data", type=Path, required=True, help="competition root containing train/impressions and train/item_embeddings")
    ap.add_argument("--output", type=Path, required=True)
    ap.add_argument("--max-feeds", type=int, default=400_000, help="0 = use all train feed histories")
    ap.add_argument("--max-parts", type=int, default=0, help="0 = all train parquet parts")
    ap.add_argument("--max-len", type=int, default=256)
    ap.add_argument("--holdout-user-pct", type=int, default=5, help="stable hash fraction of users reserved for validation")
    ap.add_argument("--anon-user-feed-limit", type=int, default=50, help="ids occurring in more feeds than this are treated as anonymous placeholders and split by feed_id; 0 disables")
    ap.add_argument("--holdout", type=int, default=0, help="max sampled validation histories; 0 = all held-out histories")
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
    ap.add_argument("--layers", type=int, default=4)
    ap.add_argument("--heads", type=int, default=6)
    ap.add_argument("--dropout", type=float, default=0.1)
    ap.add_argument("--epochs", type=int, default=10)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--weight-decay", type=float, default=0.01)
    ap.add_argument("--warmup-steps", type=int, default=500)
    ap.add_argument("--grad-clip", type=float, default=1.0)
    ap.add_argument("--label-smoothing", type=float, default=0.0)
    ap.add_argument("--amp", choices=("bf16", "fp16", "none"), default="bf16")
    ap.add_argument("--primary-tail", type=int, default=5, choices=(1, 3, 5, 10), help="validation suffix used to select best checkpoint")
    ap.add_argument("--patience", type=int, default=4, help="early stopping epochs; 0 disables")
    ap.add_argument("--seed", type=int, default=2026)
    ap.add_argument("--resume", type=Path, default=None, help="resume from last.pt or another compatible checkpoint")
    ap.add_argument("--no-tensorboard", action="store_true")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()

    if not 1 <= args.holdout_user_pct <= 99:
        raise ValueError("--holdout-user-pct must be in [1,99]")
    if args.max_len < 2:
        raise ValueError("--max-len must be >=2 to have a context and target")
    if args.batch < 1 or args.epochs < 1:
        raise ValueError("--batch and --epochs must be positive")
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
    device = torch.device(args.device)
    start_time = time.time()

    parts = sorted((root / "train" / "impressions").glob("part-*.parquet"))
    if args.max_parts > 0:
        parts = parts[: args.max_parts]
    arrs, holdout_mask = read_histories(
        parts, args.max_len, args.max_feeds, args.holdout_user_pct, args.seed,
        anon_user_feed_limit=args.anon_user_feed_limit,
    )
    cat, typ, src, eidx, lengths = arrs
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
    train_pos = np.arange(args.max_len, dtype=np.int64)[None, :]
    train_mask = (train_pos >= 1) & (train_pos < train_lengths[:, None])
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
    print(
        f"Embedding table: shape={table.shape}, dtype={table.dtype}; "
        f"model scale=1/64; GPU={device}",
        flush=True,
    )

    model = HistoryEventTypeModel(
        n_classes=len(type_values),
        d_model=args.d_model,
        layers=args.layers,
        heads=args.heads,
        max_len=args.max_len,
        dropout=args.dropout,
    ).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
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
    if args.resume is not None:
        ckpt = torch.load(args.resume, map_location="cpu", weights_only=False)
        if not np.array_equal(np.asarray(ckpt["type_values"]), type_values):
            raise ValueError("Resume checkpoint event_type classes differ from the current sampled dataset")
        model.load_state_dict(ckpt["model"])
        optimizer.load_state_dict(ckpt["optimizer"])
        if scaler is not None and ckpt.get("scaler"):
            scaler.load_state_dict(ckpt["scaler"])
        start_epoch = int(ckpt["epoch"])
        global_step = int(ckpt["step"])
        best_score = float(ckpt["best_score"])
        bad_epochs = int(ckpt["bad_epochs"])
        if ckpt.get("numpy_rng_state"):
            rng.bit_generator.state = ckpt["numpy_rng_state"]
        if ckpt.get("torch_rng_state") is not None:
            torch.set_rng_state(ckpt["torch_rng_state"])
        if device.type == "cuda" and ckpt.get("cuda_rng_state_all") is not None:
            torch.cuda.set_rng_state_all(ckpt["cuda_rng_state_all"])
        if ckpt.get("python_rng_state") is not None:
            random.setstate(ckpt["python_rng_state"])
        print(f"Resumed from {args.resume}: epoch={start_epoch}, step={global_step}, best={best_score:.5f}", flush=True)

    amp_active = args.amp if device.type == "cuda" else "none"
    tail_key = f"tail_{args.primary_tail}"
    history_jsonl = (out_dir / "history.jsonl").open("a" if args.resume else "w", encoding="utf-8")

    try:
        for epoch in range(start_epoch, args.epochs):
            model.train()
            order = rng.permutation(train_rows)
            loss_sum = 0.0
            position_sum = 0
            epoch_start = time.time()
            bar = tqdm(
                range(0, len(order), args.batch),
                desc=f"epoch {epoch + 1}/{args.epochs}",
                dynamic_ncols=True,
            )
            for batch_start in bar:
                rows = order[batch_start : batch_start + args.batch]
                batch = make_batch(arrs, rows, table, device)
                lr_scale = (
                    min(1.0, (global_step + 1) / max(warmup_steps, 1))
                    if global_step < warmup_steps
                    else 0.5 * (1.0 + math.cos(math.pi * min(global_step - warmup_steps, max(total_steps - warmup_steps, 1)) / max(total_steps - warmup_steps, 1)))
                )
                lr_now = args.lr * lr_scale
                for group in optimizer.param_groups:
                    group["lr"] = lr_now

                optimizer.zero_grad(set_to_none=True)
                with _autocast(device, amp_active):
                    logits, y, valid = position_targets(model, batch, type_lookup)
                    # For selected train feeds, only positions before the
                    # reserved suffix contribute to optimization.
                    valid = apply_train_tail_holdout_mask(
                        valid, batch[-1], rows, train_tail_eval_mask, args.train_tail_reserve
                    )
                    if not valid.any():
                        continue
                    loss = F.cross_entropy(
                        logits[valid].float(), y[valid], label_smoothing=args.label_smoothing
                    )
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
                bar.set_postfix(loss=f"{float(loss.detach()):.4f}", pos=f"{position_sum:,}", lr=f"{lr_now:.1e}")
                if writer is not None:
                    writer.add_scalar("train/loss_step", float(loss.detach()), global_step)
                    writer.add_scalar("train/lr", lr_now, global_step)
            train_loss = loss_sum / max(position_sum, 1)

            val = evaluate(
                model, arrs, valid_rows, table, device, type_lookup, type_values,
                args.batch, amp_active, tails=(0, 1, 3, 5, 10), use_tqdm=True,
            )
            train_tail = {}
            train_tail_majority_baseline = {}
            if len(train_tail_rows):
                train_tail = evaluate(
                    model, arrs, train_tail_rows, table, device, type_lookup, type_values,
                    args.batch, amp_active, tails=(1, 3, 5, 10), use_tqdm=True,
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
            epoch_seconds = time.time() - epoch_start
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
            csv_writer.writerow(record)
            csv_file.flush()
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
                    writer.add_scalar(f"valid/{name}_majority_macro_f1", majority_baseline[name]["macro_f1"], epoch + 1)
                for name, metrics in train_tail.items():
                    writer.add_scalar(f"train_tail_holdout/{name}_macro_f1", metrics["macro_f1"], epoch + 1)
                    writer.add_scalar(f"train_tail_holdout/{name}_weighted_f1", metrics["weighted_f1"], epoch + 1)
                    writer.add_scalar(f"train_tail_holdout/{name}_accuracy", metrics["accuracy"], epoch + 1)
                for cls, metrics in primary["per_class"].items():
                    writer.add_scalar(f"valid/{tail_key}/type_{cls}_f1", metrics["f1"], epoch + 1)

            improved = score > best_score + 1e-7
            if improved:
                best_score = score
                bad_epochs = 0
                torch.save(
                    {
                        "model": model.state_dict(),
                        "type_values": type_values.astype(np.int16),
                        "config": {
                            "d_model": args.d_model, "layers": args.layers, "heads": args.heads,
                            "max_len": args.max_len, "dropout": args.dropout,
                            "n_classes": int(len(type_values)), "embedding_scale": 1.0 / 64.0,
                            "context_fields": ["category", "item_embedding", "event_type", "event_source", "position"],
                            "target_fields": ["category", "item_embedding", "item_embedding_present"],
                            "label": "event_type",
                        },
                        "epoch": epoch + 1,
                        "best_valid_macro_f1": best_score,
                        "primary_tail": args.primary_tail,
                    },
                    out_dir / "best.pt",
                )
                print(f"  saved new best checkpoint: macro-F1={best_score:.5f}", flush=True)
            else:
                bad_epochs += 1

            last_payload = _checkpoint_payload(
                model, optimizer, scaler, epoch + 1, global_step, best_score,
                bad_epochs, type_values, args, rng,
            )
            torch.save(last_payload, out_dir / "last.pt")
            if args.patience > 0 and bad_epochs >= args.patience:
                print(f"Early stopping: no improvement for {bad_epochs} epochs", flush=True)
                break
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
