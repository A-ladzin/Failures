#!/usr/bin/env python3
"""Build/cache candidate-conditioned next-event probabilities for Avito feeds.

For each candidate, the frozen HistoryEventTypeModel predicts P(event_type | full
user history, candidate category, candidate item embedding). The cache stores the
class probabilities (in the exact order in checkpoint['type_values']), normalized
entropy and maximum probability. The first experiment intentionally uses the
same pretrained checkpoint for train features too (NOT OOF); train metrics from
the resulting ranker are therefore an optimistic experiment only.

Cache layout:
    ROOT/{train,val,test}/features.npy   float16 [all_candidates, 12]
    ROOT/{train,val,test}/index.npz     feed_ids, starts, lens (sorted by feed_id)
    ROOT/{train,val,test}/meta.json     schema/checkpoint metadata, written last

Build:
    python history_event_features.py --data D --checkpoint runs/history_type/best.pt \
        --output runs/history_event_cache --splits train val test --device cuda
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path
from typing import Any, Iterable

import numpy as np

HISTORY_EVENT_N_CLASSES = 10
HISTORY_EVENT_FEATURE_DIM = HISTORY_EVENT_N_CLASSES + 2
HISTORY_EVENT_FEATURE_NAMES = tuple(
    [f"history_event_prob_type_{i}" for i in range(HISTORY_EVENT_N_CLASSES)]
    + ["history_event_entropy", "history_event_max_prob"]
)
CACHE_SCHEMA_VERSION = 1


class HistoryEventFeatureCache:
    """Feed-id indexed, read-only memmap of per-candidate event probabilities."""

    def __init__(self, path: str | Path):
        self.path = Path(path)
        self.meta = json.loads((self.path / "meta.json").read_text(encoding="utf-8"))
        if not self.meta.get("complete"):
            raise RuntimeError(f"History event cache is incomplete: {self.path}")
        if int(self.meta.get("schema_version", -1)) != CACHE_SCHEMA_VERSION:
            raise RuntimeError(f"Unsupported history event cache schema in {self.path}")
        if int(self.meta.get("feature_dim", -1)) != HISTORY_EVENT_FEATURE_DIM:
            raise RuntimeError(
                f"Expected {HISTORY_EVENT_FEATURE_DIM} event features, got {self.meta.get('feature_dim')}"
            )
        self.arr = np.load(self.path / "features.npy", mmap_mode="r")
        idx = np.load(self.path / "index.npz")
        self.ids = idx["feed_ids"].astype(np.int64, copy=False)
        self.starts = idx["starts"].astype(np.int64, copy=False)
        self.lens = idx["lens"].astype(np.int64, copy=False)
        if self.ids.ndim != 1 or self.starts.shape != self.ids.shape or self.lens.shape != self.ids.shape:
            raise RuntimeError(f"Corrupt history-event cache index: {self.path}")
        if self.arr.ndim != 2 or self.arr.shape[1] != HISTORY_EVENT_FEATURE_DIM:
            raise RuntimeError(f"Corrupt history-event feature matrix: {self.arr.shape}")

    def get(self, feed_id: int, n_candidates: int) -> np.ndarray:
        i = int(np.searchsorted(self.ids, int(feed_id)))
        if i >= self.ids.size or int(self.ids[i]) != int(feed_id):
            raise KeyError(f"feed_id={feed_id} not found in history event cache {self.path}")
        n = int(self.lens[i])
        if n != int(n_candidates):
            raise ValueError(
                f"feed_id={feed_id}: history event cache has {n} candidates, row has {n_candidates}"
            )
        start = int(self.starts[i])
        # Copy contiguous slice from memmap; return float32 for torch collation.
        return np.asarray(self.arr[start:start + n], dtype=np.float32).copy()


def _checkpoint_fingerprint(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(8 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _load_embedding_vectors(table: np.ndarray, indices: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Matches pretrain_history_events.gather_vecs: int8 embeddings are divided by 64."""
    idx = np.asarray(indices, dtype=np.int64)
    flat = idx.reshape(-1)
    out = np.zeros((flat.size, 128), dtype=np.float32)
    valid = flat >= 0
    if valid.any():
        valid_ids = flat[valid]
        bad = valid_ids >= table.shape[0]
        if bad.any():
            raise IndexError(f"Embedding index {int(valid_ids[np.flatnonzero(bad)[0]])} outside table size {table.shape[0]}")
        out[valid] = np.asarray(table[valid_ids], dtype=np.float32) / 64.0
    return out.reshape(*idx.shape, 128), valid.reshape(idx.shape)


def _history_arrays(row: dict[str, Any], max_len: int) -> tuple[np.ndarray, ...]:
    """Convert stored newest-first lists to chronological oldest-to-newest arrays."""
    names = (
        "history__category_id", "history__event_type", "history__event_source",
        "history__item_id__embedding_idx",
    )
    values = [np.asarray(row.get(n) or [], dtype=np.int64) for n in names]
    sizes = [x.size for x in values]
    if len(set(sizes)) != 1:
        raise ValueError(f"feed_id={row.get('feed_id')}: inconsistent history lengths {sizes}")
    # The stored list is newest-first. Keep the newest max_len and reverse it.
    out = [np.clip(x[:max_len][::-1], 0, 255) for x in values[:3]]
    out.append(values[3][:max_len][::-1])  # -1 means missing embedding, do not clip.
    n = min(sizes[0], max_len)
    return (*out, np.asarray(n, dtype=np.int64))


def _resolve_amp(name: str, device):
    import torch
    if device.type != "cuda" or name == "none":
        return False, torch.float32
    if name == "bf16":
        return True, torch.bfloat16
    if name == "fp16":
        return True, torch.float16
    return (True, torch.bfloat16) if torch.cuda.is_bf16_supported() else (True, torch.float16)


def _iter_batches(data_root: Path, split: str, columns: list[str], batch_rows: int) -> Iterable[tuple[str, Any]]:
    import pyarrow.parquet as pq
    parts = sorted((data_root / split / "impressions").glob("part-*.parquet"))
    if not parts:
        raise FileNotFoundError(f"No parquet parts under {data_root / split / 'impressions'}")
    for part in parts:
        pf = pq.ParquetFile(part)
        missing = [c for c in columns if c not in pf.schema_arrow.names]
        if missing:
            raise ValueError(f"{part} missing required columns {missing}")
        for rb in pf.iter_batches(batch_size=batch_rows, columns=columns, use_threads=True):
            yield part.name, rb


def _feed_batch_features(rows: list[dict[str, Any]], table: np.ndarray, model, device,
                          amp_enabled: bool, amp_dtype, max_len: int) -> list[np.ndarray]:
    import torch

    bsz = len(rows)
    hist = [_history_arrays(row, max_len) for row in rows]
    lengths = np.asarray([int(x[4]) for x in hist], dtype=np.int64)
    max_h = max(1, int(lengths.max(initial=0)))
    max_m = max(1, max(len(row.get("item_id") or []) for row in rows))

    h_cat = np.full((bsz, max_h), -1, dtype=np.int64)
    h_typ = np.full((bsz, max_h), -1, dtype=np.int64)
    h_src = np.full((bsz, max_h), -1, dtype=np.int64)
    h_idx = np.full((bsz, max_h), -1, dtype=np.int64)
    c_cat = np.zeros((bsz, max_m), dtype=np.int64)
    c_idx = np.full((bsz, max_m), -1, dtype=np.int64)
    cand_lens = np.zeros(bsz, dtype=np.int64)
    for i, (row, packed) in enumerate(zip(rows, hist)):
        hc, ht, hs, hi, n = packed
        n = int(n)
        if n:
            h_cat[i, :n] = hc
            h_typ[i, :n] = ht
            h_src[i, :n] = hs
            h_idx[i, :n] = hi
        cats = np.asarray(row.get("category_id") or [], dtype=np.int64)
        idx = np.asarray(row.get("item_id__embedding_idx") or [], dtype=np.int64)
        item_ids = np.asarray(row.get("item_id") or [], dtype=np.int64)
        if cats.size != item_ids.size or idx.size != item_ids.size:
            raise ValueError(
                f"feed_id={row.get('feed_id')}: candidate lengths item={item_ids.size}, category={cats.size}, embedding_idx={idx.size}"
            )
        m = int(item_ids.size)
        cand_lens[i] = m
        if m:
            c_cat[i, :m] = np.clip(cats, 0, 255)
            c_idx[i, :m] = idx

    h_vec, h_present = _load_embedding_vectors(table, h_idx)
    c_vec, c_present = _load_embedding_vectors(table, c_idx)

    def tensor(x, dtype=None):
        t = torch.from_numpy(np.ascontiguousarray(x))
        if dtype is not None:
            t = t.to(dtype=dtype)
        return t.to(device, non_blocking=True)

    args = (
        tensor(h_vec, torch.float32), tensor(h_cat, torch.long), tensor(h_typ, torch.long),
        tensor(h_src, torch.long), tensor(h_present, torch.bool), tensor(lengths, torch.long),
        tensor(c_vec, torch.float32), tensor(c_cat, torch.long), tensor(c_present, torch.bool),
    )
    with torch.no_grad(), torch.autocast(device_type=device.type, dtype=amp_dtype, enabled=amp_enabled):
        logits = model.predict_candidates(*args)
    probs = torch.softmax(logits.float(), dim=-1)
    probs = probs.clamp_min(1e-12)
    entropy = -(probs * probs.log()).sum(-1) / math.log(probs.shape[-1])
    max_prob = probs.max(-1).values
    feats = torch.cat([probs, entropy.unsqueeze(-1), max_prob.unsqueeze(-1)], dim=-1)
    feats = feats.detach().cpu().numpy().astype(np.float16, copy=False)
    return [feats[i, :int(cand_lens[i])].copy() for i in range(bsz)]


def build_split(data_root: Path, split: str, out_root: Path, checkpoint: Path, model,
                type_values: list[int], device, amp: str, batch_feeds: int,
                parquet_batch_rows: int, overwrite: bool = False) -> None:
    import torch
    from tqdm import tqdm
    from ranking_data import load_embedding_memmap

    out_dir = out_root / split
    if (out_dir / "meta.json").exists() and not overwrite:
        old = json.loads((out_dir / "meta.json").read_text(encoding="utf-8"))
        fp = _checkpoint_fingerprint(checkpoint)
        if old.get("checkpoint_sha256") == fp and old.get("complete"):
            print(f"[{split}] already built with this checkpoint: {out_dir}", flush=True)
            return
        raise FileExistsError(f"{out_dir} already contains a cache from another checkpoint; pass --overwrite")
    out_dir.mkdir(parents=True, exist_ok=True)
    meta_path = out_dir / "meta.json"
    if meta_path.exists():
        meta_path.unlink()

    columns_pass1 = ["feed_id", "item_id"]
    feed_ids, lens = [], []
    print(f"[{split}] indexing feed ids and candidate counts", flush=True)
    for _, rb in _iter_batches(data_root, split, columns_pass1, max(parquet_batch_rows, 256)):
        ids = np.asarray(rb.column(0).to_numpy(zero_copy_only=False), dtype=np.int64)
        lengths = np.asarray(rb.column(1).value_lengths().to_numpy(zero_copy_only=False), dtype=np.int64)
        feed_ids.append(ids); lens.append(lengths)
    fids = np.concatenate(feed_ids) if feed_ids else np.empty(0, dtype=np.int64)
    lens_a = np.concatenate(lens) if lens else np.empty(0, dtype=np.int64)
    if fids.size == 0:
        raise RuntimeError(f"[{split}] no feeds found")
    if np.unique(fids).size != fids.size:
        raise RuntimeError(f"[{split}] duplicate feed_id values")
    starts = np.concatenate(([0], np.cumsum(lens_a[:-1], dtype=np.int64)))
    total_candidates = int(lens_a.sum())
    print(f"[{split}] {fids.size:,} feeds, {total_candidates:,} candidates -> "
          f"{total_candidates * HISTORY_EVENT_FEATURE_DIM * 2 / 2**30:.2f} GiB float16", flush=True)

    feat_path = out_dir / "features.npy"
    arr = np.lib.format.open_memmap(
        feat_path, mode="w+", dtype=np.float16,
        shape=(max(total_candidates, 1), HISTORY_EVENT_FEATURE_DIM),
    )
    table, _ = load_embedding_memmap(data_root / split)
    columns = [
        "feed_id", "item_id", "category_id", "item_id__embedding_idx",
        "history__category_id", "history__event_type", "history__event_source",
        "history__item_id__embedding_idx",
    ]
    offset = 0
    pending: list[dict[str, Any]] = []
    pbar = tqdm(total=int(fids.size), desc=f"event features {split}", unit="feed")
    for _, rb in _iter_batches(data_root, split, columns, parquet_batch_rows):
        for row in rb.to_pylist():
            pending.append(row)
            if len(pending) >= batch_feeds:
                out_features = _feed_batch_features(pending, table, model, device, amp_enabled, amp_dtype,
                                                    int(model.max_len))
                for row_, features in zip(pending, out_features):
                    n = len(row_.get("item_id") or [])
                    if features.shape != (n, HISTORY_EVENT_FEATURE_DIM):
                        raise RuntimeError(f"feed_id={row_.get('feed_id')}: wrong feature shape {features.shape}")
                    arr[offset:offset + n] = features
                    offset += n
                pbar.update(len(pending)); pending.clear()
    if pending:
        out_features = _feed_batch_features(pending, table, model, device, amp_enabled, amp_dtype,
                                            int(model.max_len))
        for row_, features in zip(pending, out_features):
            n = len(row_.get("item_id") or [])
            arr[offset:offset + n] = features
            offset += n
        pbar.update(len(pending))
    pbar.close()
    arr.flush(); del arr
    if offset != total_candidates:
        raise RuntimeError(f"[{split}] wrote {offset:,} candidates, expected {total_candidates:,}")

    order = np.argsort(fids, kind="mergesort")
    np.savez(out_dir / "index.npz", feed_ids=fids[order], starts=starts[order], lens=lens_a[order])
    fp = _checkpoint_fingerprint(checkpoint)
    meta = {
        "complete": True, "schema_version": CACHE_SCHEMA_VERSION, "split": split,
        "feeds": int(fids.size), "candidates": total_candidates,
        "feature_dim": HISTORY_EVENT_FEATURE_DIM, "dtype": "float16",
        "feature_names": list(HISTORY_EVENT_FEATURE_NAMES),
        "event_type_values": [int(x) for x in type_values],
        "probability_columns_order": [int(x) for x in type_values],
        "entropy": "normalized_by_log_n_classes", "checkpoint": str(checkpoint.resolve()),
        "checkpoint_sha256": fp, "embedding_scale": 1.0 / 64.0,
        "train_features_are_oof": False,
        "note": "Experimental in-sample train features: the classifier was not cross-fitted on train feeds.",
    }
    meta_path.write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[{split}] cache complete: {out_dir}", flush=True)


def main() -> None:
    import torch
    from pretrain_history_events import HistoryEventTypeModel

    p = argparse.ArgumentParser(formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    p.add_argument("--data", type=Path, required=True)
    p.add_argument("--checkpoint", type=Path, required=True, help="pretrain_history_events.py best.pt")
    p.add_argument("--output", type=Path, required=True, help="cache root; train/val/test subdirs are created")
    p.add_argument("--splits", nargs="+", default=["train", "val", "test"], choices=["train", "val", "test"])
    p.add_argument("--batch-feeds", type=int, default=32)
    p.add_argument("--parquet-batch-rows", type=int, default=128)
    p.add_argument("--device", default=None)
    p.add_argument("--amp", choices=["auto", "bf16", "fp16", "none"], default="auto")
    p.add_argument("--overwrite", action="store_true")
    args = p.parse_args()

    checkpoint = args.checkpoint.expanduser().resolve()
    if not checkpoint.exists():
        raise FileNotFoundError(checkpoint)
    ck = torch.load(checkpoint, map_location="cpu", weights_only=False)
    config = ck.get("config") or {}
    type_values = np.asarray(ck.get("type_values", []), dtype=np.int64)
    if type_values.size != HISTORY_EVENT_N_CLASSES:
        raise ValueError(
            f"This ranker integration expects {HISTORY_EVENT_N_CLASSES} event classes, "
            f"checkpoint has {type_values.size}: {type_values.tolist()}"
        )
    model = HistoryEventTypeModel(
        n_classes=int(type_values.size), d_model=int(config["d_model"]),
        layers=int(config["layers"]), heads=int(config["heads"]),
        max_len=int(config["max_len"]), dropout=float(config["dropout"]),
    )
    model.load_state_dict(ck["model"], strict=True)
    data_root = args.data.expanduser().resolve()
    out_root = args.output.expanduser().resolve()
    device = torch.device(args.device or ("cuda" if torch.cuda.is_available() else "cpu"))
    amp_enabled, amp_dtype = _resolve_amp(args.amp, device)
    model.to(device).eval()
    print(
        f"Frozen event model: classes={type_values.tolist()}, d_model={config['d_model']}, "
        f"max_len={config['max_len']}, device={device}, amp={args.amp}", flush=True
    )
    for split in args.splits:
        build_split(data_root, split, out_root, checkpoint, model, type_values.tolist(), device,
                    args.amp, max(1, args.batch_feeds), max(1, args.parquet_batch_rows), args.overwrite)


if __name__ == "__main__":
    main()
