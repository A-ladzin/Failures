#!/usr/bin/env python3
"""Offline extraction of frozen HistoryEventCandidateEncoder outputs.

Writes one fp16 [num_candidates, d_model] matrix per split, plus a compact
feed_id -> candidate-slice index. Vectors are saved in original candidate order
and correspond to exactly the candidate-conditioned `event_z` consumed by the
sixth ranker expert, BEFORE its trainable `expert_history_event` projection.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
from tqdm import tqdm

from history_event_encoder import HistoryEventCandidateEncoder
from history_event_extraction import predict_candidate_embeddings_shared_kv
from history_event_cache import CACHE_VERSION
from ranking_data import load_embedding_memmap, iter_raw_rows, safe_list, EMBED_DIM


def sha256_file(path: Path, chunk_size: int = 8 << 20) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while True:
            chunk = f.read(chunk_size)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def lookup_vectors(indices: np.ndarray, matrix: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    indices = np.asarray(indices, dtype=np.int64)
    present = indices >= 0
    vectors = np.zeros((indices.size, EMBED_DIM), dtype=np.float32)
    if present.any():
        valid = indices[present]
        bad = valid >= matrix.shape[0]
        if bad.any():
            raise IndexError(f"Embedding index {int(valid[np.flatnonzero(bad)[0]])} outside table size {matrix.shape[0]}")
        vectors[present] = np.asarray(matrix[valid], dtype=np.float32)
    return vectors, present


def _shape(row: dict[str, Any], history_store=None) -> tuple[int, int]:
    m = len(safe_list(row, "item_id"))
    raw_h = len(safe_list(row, "history__item_id__embedding_idx"))
    h = (history_store.lookup_length(int(row.get("feed_id") or 0), raw_h)
         if history_store is not None else raw_h)
    return max(m, int(h * 0.65)), m + h // 4


def _bucketed_physical_order(candidate_lengths: np.ndarray, history_lengths: np.ndarray,
                             bucket_size: int) -> np.ndarray:
    """Return row indices in exactly the order used by process_chunk sorting.

    iter_raw_rows yields rows in sorted parquet-part/row-group order. The
    extractor then sorts each bucket by _shape(). This helper mirrors that
    stable sort without materializing Python row dictionaries in pass one.
    """
    candidate_lengths = np.asarray(candidate_lengths, dtype=np.int64)
    history_lengths = np.asarray(history_lengths, dtype=np.int64)
    if candidate_lengths.ndim != 1 or history_lengths.shape != candidate_lengths.shape:
        raise ValueError("candidate_lengths and history_lengths must be aligned 1-D arrays")
    if bucket_size <= 0:
        raise ValueError("bucket_size must be positive")

    n = candidate_lengths.size
    pieces: list[np.ndarray] = []
    for start in range(0, n, bucket_size):
        stop = min(n, start + bucket_size)
        m = candidate_lengths[start:stop]
        h = history_lengths[start:stop]
        # Match Python int(h * 0.65), then the second _shape tuple component.
        shape0 = np.maximum(m, (h.astype(np.float64) * 0.65).astype(np.int64))
        shape1 = m + h // 4
        local = np.arange(stop - start, dtype=np.int64)
        order = np.lexsort((local, shape1, shape0))  # stable tie-break by original row position
        pieces.append(order + start)
    return np.concatenate(pieces) if pieces else np.empty(0, dtype=np.int64)


def _build_preallocated_index(data_root: Path, split: str, bucket_size: int,
                              max_feeds: int, history_store=None) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, int]:
    """Pass 1: inspect only feed_id + list lengths, compute exact output layout.

    The physical layout mirrors the second pass' length-bucket sorting, so the
    second pass can write one contiguous block per GPU batch. Returned public
    index arrays are sorted by feed_id, while physical_feed_ids/lengths describe
    the append order in the preallocated embedding matrix.
    """
    import pyarrow.compute as pc
    import pyarrow.parquet as pq

    parts = sorted((data_root / split / "impressions").glob("part-*.parquet"))
    if not parts:
        raise FileNotFoundError(f"No part-*.parquet under {data_root / split / 'impressions'}")

    all_feed_ids: list[np.ndarray] = []
    all_candidate_lengths: list[np.ndarray] = []
    all_history_lengths: list[np.ndarray] = []
    rows_seen = 0

    def list_lengths(column: Any) -> np.ndarray:
        arr = column.combine_chunks()
        lengths = pc.list_value_length(arr)
        lengths = pc.fill_null(lengths, 0)
        return np.asarray(lengths.to_numpy(zero_copy_only=False), dtype=np.int64)

    for part in parts:
        pf = pq.ParquetFile(part)
        names = set(pf.schema_arrow.names)
        required = {"feed_id", "item_id", "history__item_id__embedding_idx"}
        missing = required - names
        if missing:
            raise ValueError(f"{part} missing columns required for cache index: {sorted(missing)}")
        for rg in range(pf.metadata.num_row_groups):
            table = pf.read_row_group(rg, columns=["feed_id", "item_id", "history__item_id__embedding_idx"])
            fids = np.asarray(table.column("feed_id").combine_chunks().to_numpy(zero_copy_only=False), dtype=np.int64)
            cand_lens = list_lengths(table.column("item_id"))
            hist_lens = list_lengths(table.column("history__item_id__embedding_idx"))
            if not (fids.size == cand_lens.size == hist_lens.size):
                raise RuntimeError(f"{part} row group {rg}: index columns have inconsistent row counts")
            if history_store is not None:
                hist_lens = history_store.lookup_lengths(fids, fallback=hist_lens)

            if max_feeds:
                remaining = max_feeds - rows_seen
                if remaining <= 0:
                    break
                take = min(int(fids.size), remaining)
                fids, cand_lens, hist_lens = fids[:take], cand_lens[:take], hist_lens[:take]
            all_feed_ids.append(fids)
            all_candidate_lengths.append(cand_lens)
            all_history_lengths.append(hist_lens)
            rows_seen += int(fids.size)
        if max_feeds and rows_seen >= max_feeds:
            break

    if not all_feed_ids:
        raise RuntimeError(f"No feeds found in split={split}")
    feed_ids_raw = np.concatenate(all_feed_ids)
    candidate_lengths_raw = np.concatenate(all_candidate_lengths)
    history_lengths_raw = np.concatenate(all_history_lengths)

    physical_order_all = _bucketed_physical_order(candidate_lengths_raw, history_lengths_raw, bucket_size)
    physical_order = physical_order_all[candidate_lengths_raw[physical_order_all] > 0]
    physical_feed_ids = feed_ids_raw[physical_order]
    physical_lengths = candidate_lengths_raw[physical_order].astype(np.uint32, copy=False)

    if physical_feed_ids.size == 0:
        raise RuntimeError(f"No non-empty feeds found in split={split}")
    physical_offsets = np.concatenate((np.zeros(1, dtype=np.uint64),
                                        np.cumsum(physical_lengths[:-1], dtype=np.uint64)))
    id_order = np.argsort(physical_feed_ids, kind="stable")
    sorted_feed_ids = physical_feed_ids[id_order].astype(np.int64, copy=False)
    if sorted_feed_ids.size > 1 and np.any(sorted_feed_ids[1:] == sorted_feed_ids[:-1]):
        duplicate = int(sorted_feed_ids[np.flatnonzero(sorted_feed_ids[1:] == sorted_feed_ids[:-1])[0]])
        raise ValueError(f"Duplicate feed_id={duplicate} in split={split}; cache key would be ambiguous")
    sorted_offsets = physical_offsets[id_order]
    sorted_lengths = physical_lengths[id_order]
    total_candidates = int(np.asarray(physical_lengths, dtype=np.uint64).sum(dtype=np.uint64))
    return (physical_feed_ids, physical_lengths, sorted_feed_ids, sorted_offsets,
            sorted_lengths, total_candidates)


def _prepare_batch(rows: list[dict[str, Any]], embeddings: np.ndarray, max_len: int, device: torch.device,
                   history_store=None, history_embedding_resolver=None):
    parsed = []
    for row in rows:
        item_ids = np.asarray(safe_list(row, "item_id"), dtype=np.int64)
        m = int(item_ids.size)
        if m <= 0:
            continue
        cats = np.asarray(safe_list(row, "category_id"), dtype=np.int64)
        item_idx = np.asarray(safe_list(row, "item_id__embedding_idx"), dtype=np.int64)
        if cats.size != m or item_idx.size != m:
            raise ValueError(f"feed_id={row.get('feed_id')}: candidate list lengths disagree")
        feed_id = int(row.get("feed_id") or 0)
        stored = history_store.lookup_feed(feed_id) if history_store is not None else None
        if stored is not None:
            h_cat = np.asarray(stored["category"], dtype=np.int64)
            h_evt = np.asarray(stored["event_type"], dtype=np.int64)
            h_src = np.asarray(stored["event_source"], dtype=np.int64)
            h_idx = np.asarray(stored["embedding_idx"], dtype=np.int64)
            if history_embedding_resolver is None:
                raise ValueError("UserHistoryStore requires SplitEmbeddingResolver during history-event extraction")
            take = min(int(h_idx.size), max_len)
            hv, hp = history_embedding_resolver.lookup(
                h_idx[:take], np.asarray(stored["embedding_split"][:take], dtype=np.int64)
            )
            h_cat, h_evt, h_src = h_cat[:take], h_evt[:take], h_src[:take]
            h_ext = np.asarray(stored["extension_type"][:take], dtype=np.int64)
            h = take
        else:
            h_cat = np.asarray(safe_list(row, "history__category_id"), dtype=np.int64)
            h_evt = np.asarray(safe_list(row, "history__event_type"), dtype=np.int64)
            h_src = np.asarray(safe_list(row, "history__event_source"), dtype=np.int64)
            h_idx = np.asarray(safe_list(row, "history__item_id__embedding_idx"), dtype=np.int64)
            if len({h_cat.size, h_evt.size, h_src.size, h_idx.size}) != 1:
                raise ValueError(f"feed_id={feed_id}: history list lengths disagree")
            take = min(int(h_idx.size), max_len)
            hv, hp = lookup_vectors(h_idx[:take], embeddings)
            h_cat, h_evt, h_src = h_cat[:take], h_evt[:take], h_src[:take]
            h_ext = np.zeros(take, dtype=np.int64)
            h = take
        cv, cp = lookup_vectors(item_idx, embeddings)
        parsed.append({
            "feed_id": int(row.get("feed_id") or 0),
            "m": m,
            "cv": cv,
            "cp": cp,
            "cc": np.clip(cats, 0, 255),
            "hv": hv,
            "hp": hp,
            "hc": np.clip(h_cat[:max_len], 0, 255),
            "he": np.clip(h_evt[:max_len], 0, 255),
            "hs": np.clip(h_src[:max_len], 0, 255),
            "hx": np.clip(h_ext[:max_len], 0, 2),
            "h": h,
        })
    if not parsed:
        return None, []
    b = len(parsed)
    max_m = max(x["m"] for x in parsed)
    max_h = max(1, max(x["h"] for x in parsed))
    cv = np.zeros((b, max_m, EMBED_DIM), np.float32)
    cp = np.zeros((b, max_m), np.bool_)
    cc = np.zeros((b, max_m), np.int64)
    cm = np.zeros((b, max_m), np.bool_)
    hv = np.zeros((b, max_h, EMBED_DIM), np.float32)
    hp = np.zeros((b, max_h), np.bool_)
    hc = np.zeros((b, max_h), np.int64)
    he = np.zeros((b, max_h), np.int64)
    hs = np.zeros((b, max_h), np.int64)
    hx = np.zeros((b, max_h), np.int64)
    hm = np.zeros((b, max_h), np.bool_)
    for i, x in enumerate(parsed):
        m, h = x["m"], x["h"]
        cv[i, :m], cp[i, :m], cc[i, :m], cm[i, :m] = x["cv"], x["cp"], x["cc"], True
        if h:
            hv[i, :h], hp[i, :h] = x["hv"], x["hp"]
            hc[i, :h], he[i, :h], hs[i, :h], hm[i, :h] = x["hc"], x["he"], x["hs"], True
            hx[i, :h] = x["hx"]
    batch = {
        "history_vecs": torch.from_numpy(hv).to(device),
        "history_categories": torch.from_numpy(hc).to(device),
        "history_events": torch.from_numpy(he).to(device),
        "history_sources": torch.from_numpy(hs).to(device),
        "history_extension_type": torch.from_numpy(hx).to(device),
        "history_mask": torch.from_numpy(hm).to(device),
        "history_embedding_present": torch.from_numpy(hp).to(device),
        "candidate_vecs": torch.from_numpy(cv).to(device),
        "candidate_categories": torch.from_numpy(cc).to(device),
        "candidate_mask": torch.from_numpy(cm).to(device),
        "candidate_embedding_present": torch.from_numpy(cp).to(device),
    }
    return batch, parsed


def extract_split(
    *, data_root: Path, split: str, output_root: Path, encoder: HistoryEventCandidateEncoder,
    model_config: dict[str, Any], device: torch.device, batch_size: int, bucket_size: int,
    max_feeds: int, amp: str, overwrite: bool, candidate_chunk_size: int,
    history_store_root: Path | None = None, max_history_events: int = 0,
) -> dict[str, Any]:
    split_out = output_root / split
    split_out.mkdir(parents=True, exist_ok=True)
    final_data = split_out / "embeddings.f16"
    if final_data.exists() and not overwrite:
        raise FileExistsError(f"{final_data} exists; use --overwrite to replace it")
    embeddings, emb_meta = load_embedding_memmap(data_root / split)
    # History events given to the encoder: newest N <= encoder.max_len. The candidate is appended as one more token, so
    # e.g. a max_len=512 encoder fed 500 (or 400) events sees sequences of <= 501 tokens, shorter than in pretraining.
    history_cap = min(int(encoder.max_len), int(max_history_events)) if max_history_events else int(encoder.max_len)
    history_store = None
    history_embedding_resolver = None
    if history_store_root is not None:
        from user_history_store import UserHistoryStore, SplitEmbeddingResolver
        history_store = UserHistoryStore(history_store_root, split, source_data_root=data_root,
                                         max_events=history_cap)
        history_embedding_resolver = SplitEmbeddingResolver(data_root, split, embeddings)
    max_len = history_cap
    amp_enabled = device.type == "cuda" and amp != "none"
    amp_dtype = torch.bfloat16 if amp == "bf16" else torch.float16
    encoder.eval().to(device)

    temp_data = split_out / "embeddings.f16.tmp"
    meta_path = split_out / "meta.json"
    if meta_path.exists():
        # Do not leave a stale "complete" marker while replacing the data files.
        meta_path.unlink()
    for tmp_path in (temp_data, split_out / "feed_ids.npy.tmp", split_out / "offsets.npy.tmp",
                     split_out / "lengths.npy.tmp", split_out / "meta.json.tmp"):
        if tmp_path.exists():
            tmp_path.unlink()

    started = time.time()
    index_started = time.time()
    (physical_feed_ids, physical_lengths, fid, off, lens,
     total_candidates) = _build_preallocated_index(data_root, split, bucket_size, max_feeds, history_store=history_store)
    index_seconds = time.time() - index_started
    embedding_dim = int(encoder.embedding_dim)
    expected_bytes = total_candidates * embedding_dim * np.dtype("<f2").itemsize
    print(f"[{split}] pre-indexed {len(fid):,} feeds / {total_candidates:,} candidates; "
          f"preallocating {expected_bytes / 1e9:.2f} GB ({expected_bytes / 2**30:.2f} GiB)", flush=True)

    # Allocate the full flat matrix once. Its physical feed order mirrors the
    # deterministic bucket sort in pass 2; each inference batch writes a single
    # contiguous slice instead of growing the file with append operations.
    output_memmap = np.memmap(temp_data, mode="w+", dtype="<f2",
                              shape=(total_candidates, embedding_dim))
    feed_cursor = 0
    candidate_cursor = 0
    buffer: list[dict[str, Any]] = []
    n_seen = 0

    def process_chunk(chunk: list[dict[str, Any]]) -> None:
        nonlocal feed_cursor, candidate_cursor
        # This must stay identical to the order computed in pass 1.
        chunk.sort(key=lambda row: _shape(row, history_store))
        for start in range(0, len(chunk), batch_size):
            rows = chunk[start:start + batch_size]
            batch, parsed = _prepare_batch(rows, embeddings, max_len, device,
                                           history_store=history_store,
                                           history_embedding_resolver=history_embedding_resolver)
            if batch is None:
                continue
            with torch.inference_mode():
                with torch.autocast(device_type=device.type, dtype=amp_dtype, enabled=amp_enabled):
                    z = predict_candidate_embeddings_shared_kv(
                        encoder, batch, candidate_chunk_size=candidate_chunk_size
                    )
            z_np = z.to(dtype=torch.float16).cpu().numpy()

            # Assert that the second pass has exactly the same bucket order and
            # per-feed candidate lengths as the cheap Arrow-only first pass.
            batch_fids = np.fromiter((int(item["feed_id"]) for item in parsed), dtype=np.int64,
                                     count=len(parsed))
            batch_lens = np.fromiter((int(item["m"]) for item in parsed), dtype=np.uint32,
                                     count=len(parsed))
            stop_feed = feed_cursor + len(parsed)
            if stop_feed > physical_feed_ids.size:
                raise RuntimeError("Second pass produced more non-empty feeds than the pre-index pass")
            if not np.array_equal(batch_fids, physical_feed_ids[feed_cursor:stop_feed]):
                mismatch = int(np.flatnonzero(batch_fids != physical_feed_ids[feed_cursor:stop_feed])[0])
                raise RuntimeError(
                    f"Two-pass ordering mismatch at feed {feed_cursor + mismatch}: "
                    f"second pass={int(batch_fids[mismatch])}, first pass={int(physical_feed_ids[feed_cursor + mismatch])}"
                )
            if not np.array_equal(batch_lens, physical_lengths[feed_cursor:stop_feed]):
                raise RuntimeError(f"Candidate-count mismatch at feed offset {feed_cursor}")

            n_candidates = int(batch_lens.sum(dtype=np.uint64))
            packed = np.empty((n_candidates, embedding_dim), dtype="<f2")
            pack_cursor = 0
            for i, m_u32 in enumerate(batch_lens):
                m = int(m_u32)
                packed[pack_cursor:pack_cursor + m] = z_np[i, :m]
                pack_cursor += m
            stop_candidate = candidate_cursor + n_candidates
            if stop_candidate > total_candidates:
                raise RuntimeError("Second pass wrote beyond the preallocated embedding matrix")
            output_memmap[candidate_cursor:stop_candidate] = packed
            candidate_cursor = stop_candidate
            feed_cursor = stop_feed

    rows_iter = iter_raw_rows(data_root, split, with_target=False, shuffle_files=False, seed=0, max_feeds=max_feeds)
    for row in tqdm(rows_iter, desc=f"extract {split}", unit="feed"):
        buffer.append(row)
        n_seen += 1
        if len(buffer) >= bucket_size:
            process_chunk(buffer)
            buffer = []
    if buffer:
        process_chunk(buffer)

    if feed_cursor != physical_feed_ids.size:
        raise RuntimeError(f"Second pass extracted {feed_cursor:,}/{physical_feed_ids.size:,} non-empty feeds")
    if candidate_cursor != total_candidates:
        raise RuntimeError(f"Second pass wrote {candidate_cursor:,}/{total_candidates:,} candidate vectors")

    output_memmap.flush()
    del output_memmap
    actual_bytes = temp_data.stat().st_size
    if actual_bytes != expected_bytes:
        raise RuntimeError(f"Preallocated cache file has unexpected size: {actual_bytes:,} != {expected_bytes:,} bytes")
    # Ensure the preallocated file is fully materialized before publishing it.
    with temp_data.open("rb+") as sync_file:
        os.fsync(sync_file.fileno())

    with (split_out / "feed_ids.npy.tmp").open("wb") as f:
        np.save(f, fid, allow_pickle=False)
    with (split_out / "offsets.npy.tmp").open("wb") as f:
        np.save(f, off, allow_pickle=False)
    with (split_out / "lengths.npy.tmp").open("wb") as f:
        np.save(f, lens, allow_pickle=False)

    if final_data.exists():
        final_data.unlink()
    temp_data.replace(final_data)
    (split_out / "feed_ids.npy.tmp").replace(split_out / "feed_ids.npy")
    (split_out / "offsets.npy.tmp").replace(split_out / "offsets.npy")
    (split_out / "lengths.npy.tmp").replace(split_out / "lengths.npy")

    part_paths = sorted((data_root / split / "impressions").glob("part-*.parquet"))
    metadata = {
        "cache_version": CACHE_VERSION,
        "split": split,
        "complete": not bool(max_feeds),
        "max_feeds_arg": int(max_feeds),
        "num_feeds": int(fid.size),
        "num_rows_seen": int(n_seen),
        "num_candidates": int(total_candidates),
        "embedding_dim": int(encoder.embedding_dim),
        "preallocated_bytes": int(total_candidates * encoder.embedding_dim * 2),
        "index_pass_seconds": round(index_seconds, 3),
        "storage_backend": "preallocated_memmap_two_pass",
        "candidate_chunk_size": int(candidate_chunk_size),
        "extraction_backend": "shared_kv_candidate_decoder",
        "dtype": "float16",
        "history_store_id": history_store.store_id if history_store is not None else None,
        "max_history_events": history_cap,
        "key": "(feed_id, candidate_index)",
        "candidate_order": "original item_id list order within each feed",
        "embedding_semantics": "HistoryEventCandidateEncoder output before trainable expert_history_event projection",
        "model_config": model_config,
        "checkpoint_sha256": None,
        "embedding_table": emb_meta,
        "source_parts": [{"name": p.name, "size_bytes": p.stat().st_size, "mtime_ns": p.stat().st_mtime_ns} for p in part_paths],
        "elapsed_seconds": round(time.time() - started, 3),
    }
    meta_tmp = split_out / "meta.json.tmp"
    meta_tmp.write_text(json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8")
    meta_tmp.replace(split_out / "meta.json")
    return metadata


def main() -> None:
    from user_history_store import read_user_history_store_meta
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", type=Path, required=True)
    p.add_argument("--checkpoint", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True, help="cache root; creates train/val/test subdirectories")
    p.add_argument("--history-store", type=Path, default=None,
                   help="causal expanded per-feed UserHistoryStore; cache key records its store_id")
    p.add_argument("--splits", nargs="+", choices=("train", "val", "test"), default=["train", "val", "test"])
    p.add_argument("--batch-size", type=int, default=32, help="number of feeds per GPU batch; inference mode uses much less VRAM than training")
    p.add_argument("--candidate-chunk-size", type=int, default=64, help="candidate queries processed together per feed; larger values amortize history K/V projections, but use more VRAM")
    p.add_argument("--bucket-size", type=int, default=256, help="feeds buffered for length bucketing; larger buckets reduce padding")
    p.add_argument("--max-history-events", type=int, default=0,
                   help="newest N history events given to the encoder (0 = encoder max_len). Must be <= encoder max_len; "
                        "e.g. 500 or 400 for a max_len=512 encoder, so the candidate token still fits")
    p.add_argument("--max-feeds", type=int, default=0, help="debug only; partial cache cannot be used for training/inference")
    p.add_argument("--device", default=None)
    p.add_argument("--amp", choices=("auto", "bf16", "fp16", "none"), default="auto")
    p.add_argument("--overwrite", action="store_true")
    a = p.parse_args()
    if a.batch_size <= 0 or a.bucket_size < a.batch_size:
        p.error("--batch-size must be >0 and --bucket-size >= --batch-size")
    if a.candidate_chunk_size <= 0:
        p.error("--candidate-chunk-size must be >0")

    checkpoint = a.checkpoint.expanduser().resolve()
    if not checkpoint.is_file():
        raise FileNotFoundError(checkpoint)
    payload = torch.load(checkpoint, map_location="cpu", weights_only=False)
    config = HistoryEventCandidateEncoder.config_from_checkpoint(payload)
    pretrain_history_store_id = payload.get("config", {}).get("history_store_id")
    extract_history_store_id = None
    if a.history_store is not None:
        extract_history_store_id = read_user_history_store_meta(a.history_store)["store_id"]
    if pretrain_history_store_id is not None and pretrain_history_store_id != extract_history_store_id:
        raise ValueError(
            "History-event checkpoint and extraction use different UserHistoryStore ids: "
            f"checkpoint={str(pretrain_history_store_id)[:16]} vs "
            f"extraction={str(extract_history_store_id)[:16] if extract_history_store_id else None}. "
            "Use the same --history-store for pretraining and extraction."
        )
    if pretrain_history_store_id is None and extract_history_store_id is not None:
        print(
            "WARNING: this checkpoint was pretrained without UserHistoryStore, but extraction "
            "will use expanded histories. This is valid for inference, but the backbone was "
            "not pretrained on the exact expanded-history distribution; re-pretraining with "
            "--history-store is recommended.",
            flush=True,
        )
    pretrain_cfg = payload.get("config", {})
    pretrain_drop_prior = pretrain_cfg.get("train_targets_exclude_prior_feed_candidates")
    pretrain_label = pretrain_cfg.get("label", "event_type")
    if extract_history_store_id is not None and not pretrain_drop_prior:
        print(
            "WARNING: this checkpoint was pretrained on events whose item was a candidate of an earlier feed of the "
            "same user (prior_candidate), so train-split embeddings of those candidates may be optimistic compared "
            "with val/test. Re-pretrain with --history-store and --drop-prior-candidates (default).",
            flush=True,
        )
    if a.max_history_events < 0 or a.max_history_events > int(config["max_len"]):
        raise SystemExit(f"--max-history-events must be in [0, encoder max_len={config['max_len']}]")
    encoder = HistoryEventCandidateEncoder(config)
    encoder.load_checkpoint(payload)
    device = torch.device(a.device or ("cuda" if torch.cuda.is_available() else "cpu"))
    if a.amp == "auto":
        amp = "bf16" if device.type == "cuda" and torch.cuda.is_bf16_supported() else ("fp16" if device.type == "cuda" else "none")
    else:
        amp = a.amp
    encoder.to(device).eval()
    output = a.output.expanduser().resolve()
    output.mkdir(parents=True, exist_ok=True)
    print(f"Checkpoint={checkpoint}; d_model={encoder.embedding_dim}; max_len={encoder.max_len}; device={device}; AMP={amp}; "
          f"feed_batch={a.batch_size}; candidate_chunk={a.candidate_chunk_size}", flush=True)
    print(f"Checkpoint SHA256={sha256_file(checkpoint)}", flush=True)
    all_meta = {}
    for split in a.splits:
        meta = extract_split(data_root=a.data.expanduser().resolve(), split=split, output_root=output,
                             encoder=encoder, model_config=config, device=device, batch_size=a.batch_size,
                             bucket_size=a.bucket_size, max_feeds=a.max_feeds, amp=amp, overwrite=a.overwrite,
                             candidate_chunk_size=a.candidate_chunk_size,
                             history_store_root=(a.history_store.expanduser().resolve() if a.history_store else None),
                             max_history_events=a.max_history_events)
        meta["checkpoint_sha256"] = sha256_file(checkpoint)
        meta["pretrain_history_store_id"] = pretrain_history_store_id
        meta["pretrain_train_targets_exclude_prior_feed_candidates"] = pretrain_drop_prior
        meta["pretrain_label"] = pretrain_label
        meta["history_store_version"] = (read_user_history_store_meta(a.history_store).get("store_version")
                                         if a.history_store is not None else None)
        meta_path = output / split / "meta.json"
        meta_path.write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
        all_meta[split] = {k: meta[k] for k in ("num_feeds", "num_candidates", "embedding_dim", "complete", "elapsed_seconds")}
        print(f"[{split}] feeds={meta['num_feeds']:,}; candidates={meta['num_candidates']:,}; dim={meta['embedding_dim']}; "
              f"disk={meta['num_candidates'] * meta['embedding_dim'] * 2 / 1e9:.2f} GB", flush=True)
    (output / "summary.json").write_text(json.dumps({"checkpoint": str(checkpoint), "checkpoint_sha256": sha256_file(checkpoint),
                                                       "model_config": config, "splits": all_meta}, ensure_ascii=False, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
