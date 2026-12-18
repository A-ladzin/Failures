#!/usr/bin/env python3
"""Offline extraction of ONE embedding per feed from a ``pretrain_history_events.py --target category`` checkpoint.

For every feed the frozen shared-query encoder reads the feed's history (UserHistoryStore if given, otherwise the parquet
history columns, newest ``--max-history-events`` events) and returns

  * z      [d_model]  decoder state of the shared query placed after the whole history (it carries "what comes next"),
  * logp   [256]      log P(category of the user's next event) by raw category id (categories that were not classes of the
                      pretrained head get FEED_UNSEEN_LOGP).

No candidate information is used: the vector is identical for all candidates of the feed. Output per split:
feed_embeddings.f16, feed_cat_logp.f16, feed_ids.npy (sorted), rows.npy (physical row of each sorted id), meta.json.
The ranker consumes it with ``--feed-cache`` (expert "feedcat").
"""
from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
from tqdm import tqdm

from extract_history_event_embeddings import lookup_vectors, sha256_file
from history_event_cache import FEED_CACHE_KIND, FEED_CACHE_VERSION, FEED_CAT_CARDINALITY, FEED_UNSEEN_LOGP
from history_event_encoder import HistoryFeedEncoder
from ranking_data import EMBED_DIM, iter_raw_rows, load_embedding_memmap, safe_list


def _history_length(row: dict[str, Any], history_store, cap: int) -> int:
    raw_h = len(safe_list(row, "history__item_id__embedding_idx"))
    h = history_store.lookup_length(int(row.get("feed_id") or 0), raw_h) if history_store is not None else raw_h
    return min(int(h), cap)


def _prepare_history_batch(rows: list[dict[str, Any]], embeddings: np.ndarray, max_len: int, device: torch.device,
                           history_store=None, history_embedding_resolver=None) -> dict[str, torch.Tensor]:
    parsed = []
    for row in rows:
        feed_id = int(row.get("feed_id") or 0)
        stored = history_store.lookup_feed(feed_id) if history_store is not None else None
        if stored is not None:
            if history_embedding_resolver is None:
                raise ValueError("UserHistoryStore requires SplitEmbeddingResolver during feed-embedding extraction")
            idx = np.asarray(stored["embedding_idx"], dtype=np.int64)
            take = min(int(idx.size), max_len)
            hv, hp = history_embedding_resolver.lookup(idx[:take], np.asarray(stored["embedding_split"][:take], dtype=np.int64))
            hc = np.asarray(stored["category"], dtype=np.int64)[:take]
            he = np.asarray(stored["event_type"], dtype=np.int64)[:take]
            hs = np.asarray(stored["event_source"], dtype=np.int64)[:take]
            hx = np.asarray(stored["extension_type"][:take], dtype=np.int64)
        else:
            hc = np.asarray(safe_list(row, "history__category_id"), dtype=np.int64)
            he = np.asarray(safe_list(row, "history__event_type"), dtype=np.int64)
            hs = np.asarray(safe_list(row, "history__event_source"), dtype=np.int64)
            idx = np.asarray(safe_list(row, "history__item_id__embedding_idx"), dtype=np.int64)
            if len({hc.size, he.size, hs.size, idx.size}) != 1:
                raise ValueError(f"feed_id={feed_id}: history list lengths disagree")
            take = min(int(idx.size), max_len)
            hv, hp = lookup_vectors(idx[:take], embeddings)
            hc, he, hs = hc[:take], he[:take], hs[:take]
            hx = np.zeros(take, dtype=np.int64)
        parsed.append((hv, hp, np.clip(hc, 0, 255), np.clip(he, 0, 255), np.clip(hs, 0, 255), np.clip(hx, 0, 2), take))
    b = len(parsed)
    w = max(1, max(p[6] for p in parsed))
    out = {
        "history_vecs": np.zeros((b, w, EMBED_DIM), np.float32), "history_embedding_present": np.zeros((b, w), np.bool_),
        "history_categories": np.zeros((b, w), np.int64), "history_events": np.zeros((b, w), np.int64),
        "history_sources": np.zeros((b, w), np.int64), "history_extension_type": np.zeros((b, w), np.int64),
        "history_mask": np.zeros((b, w), np.bool_),
    }
    for i, (hv, hp, hc, he, hs, hx, h) in enumerate(parsed):
        if h:
            out["history_vecs"][i, :h], out["history_embedding_present"][i, :h] = hv, hp
            out["history_categories"][i, :h], out["history_events"][i, :h], out["history_sources"][i, :h] = hc, he, hs
            out["history_extension_type"][i, :h], out["history_mask"][i, :h] = hx, True
    return {k: torch.from_numpy(v).to(device) for k, v in out.items()}


def _count_rows(data_root: Path, split: str, max_feeds: int) -> int:
    import pyarrow.parquet as pq
    parts = sorted((data_root / split / "impressions").glob("part-*.parquet"))
    if not parts:
        raise FileNotFoundError(f"No part-*.parquet under {data_root / split / 'impressions'}")
    n = sum(pq.ParquetFile(p).metadata.num_rows for p in parts)
    return min(n, max_feeds) if max_feeds else n


def extract_split(*, data_root: Path, split: str, output_root: Path, encoder: HistoryFeedEncoder, model_config: dict[str, Any],
                  device: torch.device, batch_size: int, bucket_size: int, max_feeds: int, amp: str, overwrite: bool,
                  history_store_root: Path | None = None, max_history_events: int = 0) -> dict[str, Any]:
    split_out = output_root / split
    split_out.mkdir(parents=True, exist_ok=True)
    final = {n: split_out / n for n in ("feed_embeddings.f16", "feed_cat_logp.f16", "feed_ids.npy", "rows.npy", "meta.json")}
    if final["feed_embeddings.f16"].exists() and not overwrite:
        raise FileExistsError(f"{final['feed_embeddings.f16']} exists; use --overwrite to replace it")
    if final["meta.json"].exists():
        final["meta.json"].unlink()                 # never leave a stale "complete" marker
    embeddings, emb_meta = load_embedding_memmap(data_root / split)
    history_cap = min(int(encoder.max_len), int(max_history_events)) if max_history_events else int(encoder.max_len)
    history_store = history_embedding_resolver = None
    if history_store_root is not None:
        from user_history_store import SplitEmbeddingResolver, UserHistoryStore
        history_store = UserHistoryStore(history_store_root, split, source_data_root=data_root, max_events=history_cap)
        history_embedding_resolver = SplitEmbeddingResolver(data_root, split, embeddings)
    amp_enabled = device.type == "cuda" and amp != "none"
    amp_dtype = torch.bfloat16 if amp == "bf16" else torch.float16
    encoder.eval().to(device)

    d = int(encoder.embedding_dim)
    n_total = _count_rows(data_root, split, max_feeds)
    tmp_z, tmp_p = split_out / "feed_embeddings.f16.tmp", split_out / "feed_cat_logp.f16.tmp"
    z_map = np.memmap(tmp_z, mode="w+", dtype="<f2", shape=(n_total, d))
    p_map = np.memmap(tmp_p, mode="w+", dtype="<f2", shape=(n_total, FEED_CAT_CARDINALITY))
    class_cat = torch.as_tensor(encoder.type_values, dtype=torch.long, device=device)
    feed_ids = np.empty(n_total, dtype=np.int64)
    cursor, started = 0, time.time()

    def flush(chunk: list[dict[str, Any]]) -> None:
        nonlocal cursor
        chunk.sort(key=lambda r: _history_length(r, history_store, history_cap))
        for s in range(0, len(chunk), batch_size):
            rows = chunk[s:s + batch_size]
            batch = _prepare_history_batch(rows, embeddings, history_cap, device, history_store, history_embedding_resolver)
            with torch.inference_mode(), torch.autocast(device_type=device.type, dtype=amp_dtype, enabled=amp_enabled):
                z, logits = encoder(**batch)
            logp = torch.full((len(rows), FEED_CAT_CARDINALITY), FEED_UNSEEN_LOGP, dtype=torch.float32, device=device)
            logp[:, class_cat] = torch.log_softmax(logits.float(), dim=-1)
            stop = cursor + len(rows)
            if stop > n_total:
                raise RuntimeError("More feeds than rows counted from the parquet metadata")
            z_map[cursor:stop] = z.float().cpu().numpy().astype("<f2")
            p_map[cursor:stop] = logp.cpu().numpy().astype("<f2")
            feed_ids[cursor:stop] = [int(r.get("feed_id") or 0) for r in rows]
            cursor = stop

    buffer: list[dict[str, Any]] = []
    for row in tqdm(iter_raw_rows(data_root, split, with_target=False, shuffle_files=False, seed=0, max_feeds=max_feeds),
                    desc=f"feed-extract {split}", unit="feed"):
        buffer.append(row)
        if len(buffer) >= bucket_size:
            flush(buffer)
            buffer = []
    if buffer:
        flush(buffer)
    if cursor != n_total:
        raise RuntimeError(f"Extracted {cursor:,}/{n_total:,} feeds")
    z_map.flush(); p_map.flush()
    del z_map, p_map
    for t in (tmp_z, tmp_p):
        with t.open("rb+") as f:
            os.fsync(f.fileno())
    order = np.argsort(feed_ids, kind="stable")
    sorted_ids = feed_ids[order]
    if sorted_ids.size > 1 and np.any(sorted_ids[1:] == sorted_ids[:-1]):
        raise ValueError(f"Duplicate feed_id={int(sorted_ids[np.flatnonzero(sorted_ids[1:] == sorted_ids[:-1])[0]])} in split={split}")
    np.save(split_out / "feed_ids.npy", sorted_ids, allow_pickle=False)
    np.save(split_out / "rows.npy", order.astype(np.int64), allow_pickle=False)
    tmp_z.replace(final["feed_embeddings.f16"])
    tmp_p.replace(final["feed_cat_logp.f16"])
    part_paths = sorted((data_root / split / "impressions").glob("part-*.parquet"))
    meta = {
        "cache_kind": FEED_CACHE_KIND, "cache_version": FEED_CACHE_VERSION, "split": split,
        "complete": not bool(max_feeds), "max_feeds_arg": int(max_feeds), "num_feeds": int(n_total),
        "embedding_dim": d, "cat_cardinality": FEED_CAT_CARDINALITY, "unseen_logp": FEED_UNSEEN_LOGP, "dtype": "float16",
        "history_store_id": history_store.store_id if history_store is not None else None,
        "max_history_events": history_cap, "key": "feed_id",
        "embedding_semantics": "decoder state of the shared next-category query after the whole feed history "
                               "(HistoryFeedEncoder), BEFORE the trainable ranker projection",
        "class_categories": [int(x) for x in encoder.type_values],
        "model_config": model_config, "embedding_table": emb_meta,
        "source_parts": [{"name": p.name, "size_bytes": p.stat().st_size, "mtime_ns": p.stat().st_mtime_ns} for p in part_paths],
        "elapsed_seconds": round(time.time() - started, 3),
    }
    (split_out / "meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    return meta


def main() -> None:
    from user_history_store import read_user_history_store_meta
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", type=Path, required=True)
    p.add_argument("--checkpoint", type=Path, required=True, help="best.pt of pretrain_history_events.py --target category")
    p.add_argument("--output", type=Path, required=True, help="cache root; creates train/val/test subdirectories")
    p.add_argument("--history-store", type=Path, default=None, help="UserHistoryStore (must be the one used for pretraining)")
    p.add_argument("--splits", nargs="+", choices=("train", "val", "test"), default=["train", "val", "test"])
    p.add_argument("--batch-size", type=int, default=128, help="feeds per GPU batch")
    p.add_argument("--bucket-size", type=int, default=2048, help="feeds buffered for length bucketing")
    p.add_argument("--max-history-events", type=int, default=0,
                   help="newest N history events (0 = encoder max_len); e.g. 500/400 for a max_len=512 encoder")
    p.add_argument("--max-feeds", type=int, default=0, help="debug only; a partial cache cannot be used")
    p.add_argument("--device", default=None)
    p.add_argument("--amp", choices=("auto", "bf16", "fp16", "none"), default="auto")
    p.add_argument("--overwrite", action="store_true")
    a = p.parse_args()
    if a.batch_size <= 0 or a.bucket_size < a.batch_size:
        p.error("--batch-size must be >0 and --bucket-size >= --batch-size")
    checkpoint = a.checkpoint.expanduser().resolve()
    payload = torch.load(checkpoint, map_location="cpu", weights_only=False)
    config = HistoryFeedEncoder.config_from_checkpoint(payload)
    if not config.get("shared_query") or config.get("label") != "category":
        raise SystemExit("Checkpoint is not a feed-level category model: pretrain with "
                         "`pretrain_history_events.py --target category` (config shared_query=True, label='category')")
    cfg = payload.get("config", {})
    pre_store = cfg.get("history_store_id")
    cur_store = read_user_history_store_meta(a.history_store)["store_id"] if a.history_store is not None else None
    if pre_store is not None and pre_store != cur_store:
        raise ValueError(f"Checkpoint and extraction use different UserHistoryStore ids: {str(pre_store)[:16]} vs "
                         f"{str(cur_store)[:16] if cur_store else None}")
    if cur_store is not None and not cfg.get("train_targets_exclude_prior_feed_candidates"):
        print("WARNING: checkpoint was pretrained without excluding prior-feed candidates from the targets; train-split "
              "embeddings may be optimistic compared with val/test (re-pretrain with --drop-prior-candidates).", flush=True)
    if a.max_history_events < 0 or a.max_history_events > int(config["max_len"]):
        raise SystemExit(f"--max-history-events must be in [0, encoder max_len={config['max_len']}]")
    encoder = HistoryFeedEncoder(config)
    encoder.load_checkpoint(payload)
    device = torch.device(a.device or ("cuda" if torch.cuda.is_available() else "cpu"))
    amp = a.amp if a.amp != "auto" else ("bf16" if device.type == "cuda" and torch.cuda.is_bf16_supported()
                                         else ("fp16" if device.type == "cuda" else "none"))
    output = a.output.expanduser().resolve()
    output.mkdir(parents=True, exist_ok=True)
    print(f"Checkpoint={checkpoint}; d_model={encoder.embedding_dim}; max_len={encoder.max_len}; device={device}; AMP={amp}", flush=True)
    sha = sha256_file(checkpoint)
    summary = {}
    for split in a.splits:
        meta = extract_split(data_root=a.data.expanduser().resolve(), split=split, output_root=output, encoder=encoder,
                             model_config=config, device=device, batch_size=a.batch_size, bucket_size=a.bucket_size,
                             max_feeds=a.max_feeds, amp=amp, overwrite=a.overwrite,
                             history_store_root=(a.history_store.expanduser().resolve() if a.history_store else None),
                             max_history_events=a.max_history_events)
        meta["checkpoint_sha256"] = sha
        meta["pretrain_history_store_id"] = pre_store
        meta["pretrain_train_targets_exclude_prior_feed_candidates"] = cfg.get("train_targets_exclude_prior_feed_candidates")
        (output / split / "meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
        summary[split] = {k: meta[k] for k in ("num_feeds", "embedding_dim", "complete", "elapsed_seconds")}
        print(f"[{split}] feeds={meta['num_feeds']:,}; dim={meta['embedding_dim']}", flush=True)
    (output / "summary.json").write_text(json.dumps({"checkpoint": str(checkpoint), "checkpoint_sha256": sha,
                                                       "model_config": config, "splits": summary}, ensure_ascii=False, indent=2),
                                         encoding="utf-8")


if __name__ == "__main__":
    main()
