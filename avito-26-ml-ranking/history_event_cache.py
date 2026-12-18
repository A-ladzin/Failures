from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np


CACHE_VERSION = 2


def read_history_event_cache_config(root: str | Path, split: str = "train", *, require_complete: bool = True) -> dict[str, Any]:
    split_dir = Path(root).expanduser().resolve() / split
    meta_path = split_dir / "meta.json"
    if not meta_path.is_file():
        raise FileNotFoundError(f"History-event cache metadata not found: {meta_path}")
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    if int(meta.get("cache_version", -1)) != CACHE_VERSION:
        raise ValueError(f"Unsupported history-event cache version in {meta_path}: {meta.get('cache_version')}")
    if require_complete and not bool(meta.get("complete", False)):
        raise ValueError(
            f"History-event cache for split={split!r} is partial ({meta.get('num_feeds'):,} feeds). "
            "Rebuild without --max-feeds before training/inference."
        )
    for name in ("embeddings.f16", "feed_ids.npy", "offsets.npy", "lengths.npy"):
        if not (split_dir / name).is_file():
            raise FileNotFoundError(f"Incomplete history-event cache: missing {split_dir / name}")
    cfg = meta.get("model_config")
    if not isinstance(cfg, dict) or int(cfg.get("d_model", 0)) <= 0:
        raise ValueError(f"Invalid model_config in {meta_path}")
    return meta


class HistoryEventEmbeddingStore:
    """Memory-mapped candidate-conditioned history-event vectors.

    The key is (feed_id, candidate_index). Candidate order is the original order
    in the impression row. The embedding matrix is append-ordered; compact sorted
    feed_ids/offsets/lengths arrays map feed_id to its contiguous candidate slice.
    """

    def __init__(self, root: str | Path, split: str, *, require_complete: bool = True, source_data_root: str | Path | None = None):
        self.root = Path(root).expanduser().resolve()
        self.split = str(split)
        self.split_dir = self.root / self.split
        self.meta = read_history_event_cache_config(self.root, self.split, require_complete=require_complete)
        if source_data_root is not None and self.meta.get("source_parts"):
            source_dir = Path(source_data_root).expanduser().resolve() / self.split / "impressions"
            current = [{"name": p.name, "size_bytes": p.stat().st_size, "mtime_ns": p.stat().st_mtime_ns}
                       for p in sorted(source_dir.glob("part-*.parquet"))]
            expected = self.meta["source_parts"]
            if current != expected:
                raise ValueError(
                    f"Source Parquet parts for split={self.split!r} differ from those used to extract the history-event cache. "
                    "Rebuild this split cache; cached candidate indexes cannot be safely reused."
                )
        self.embedding_dim = int(self.meta["embedding_dim"])
        self.num_candidates = int(self.meta["num_candidates"])
        self.feed_ids = np.load(self.split_dir / "feed_ids.npy", mmap_mode="r")
        self.offsets = np.load(self.split_dir / "offsets.npy", mmap_mode="r")
        self.lengths = np.load(self.split_dir / "lengths.npy", mmap_mode="r")
        if not (self.feed_ids.ndim == self.offsets.ndim == self.lengths.ndim == 1):
            raise ValueError("History-event cache index arrays must be one-dimensional")
        if not (len(self.feed_ids) == len(self.offsets) == len(self.lengths) == int(self.meta["num_feeds"])):
            raise ValueError("History-event cache index-array lengths disagree with metadata")
        if len(self.feed_ids) > 1 and np.any(self.feed_ids[1:] <= self.feed_ids[:-1]):
            raise ValueError("History-event cache feed_ids must be strictly increasing")
        if int(np.asarray(self.lengths, dtype=np.uint64).sum()) != self.num_candidates:
            raise ValueError("History-event cache index lengths do not sum to num_candidates")
        if np.any(self.offsets.astype(np.uint64) + self.lengths.astype(np.uint64) > self.num_candidates):
            raise ValueError("History-event cache contains an out-of-range candidate slice")
        expected_bytes = self.num_candidates * self.embedding_dim * np.dtype("<f2").itemsize
        data_path = self.split_dir / "embeddings.f16"
        actual_bytes = data_path.stat().st_size
        if actual_bytes != expected_bytes:
            raise ValueError(f"History-event cache data size mismatch: {actual_bytes:,} != {expected_bytes:,}")
        self.embeddings = np.memmap(data_path, dtype="<f2", mode="r", shape=(self.num_candidates, self.embedding_dim))

    def lookup_feed(self, feed_id: int, n_candidates: int) -> np.ndarray:
        pos = int(np.searchsorted(self.feed_ids, np.int64(feed_id)))
        if pos >= len(self.feed_ids) or int(self.feed_ids[pos]) != int(feed_id):
            raise KeyError(f"feed_id={feed_id} is absent from {self.split} history-event cache {self.root}")
        length = int(self.lengths[pos])
        if length != int(n_candidates):
            raise ValueError(
                f"History-event cache candidate-count mismatch for feed_id={feed_id}: "
                f"cache={length}, current parquet={n_candidates}. Candidate order/schema may have changed."
            )
        start = int(self.offsets[pos])
        return self.embeddings[start:start + length]


# ----------------------------------------------------------------------------------------------------------------------
# Feed-level cache: ONE vector (+ next-category log-probabilities) per feed, from extract_feed_embeddings.py
# (checkpoint of pretrain_history_events.py --target category).
FEED_CACHE_VERSION = 1
FEED_CACHE_KIND = "feed_next_category"
FEED_CAT_CARDINALITY = 256         # log-probs are indexed by the raw category id 0..255
FEED_UNSEEN_LOGP = -16.0           # category that was not a class of the pretrained head


def read_feed_embedding_cache_meta(root: str | Path, split: str = "train", *, require_complete: bool = True) -> dict[str, Any]:
    split_dir = Path(root).expanduser().resolve() / split
    meta_path = split_dir / "meta.json"
    if not meta_path.is_file():
        raise FileNotFoundError(f"Feed-embedding cache metadata not found: {meta_path}")
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    if meta.get("cache_kind") != FEED_CACHE_KIND or int(meta.get("cache_version", -1)) != FEED_CACHE_VERSION:
        raise ValueError(f"{meta_path} is not a feed-embedding cache (kind={meta.get('cache_kind')!r}, "
                         f"version={meta.get('cache_version')!r}); build it with extract_feed_embeddings.py")
    if require_complete and not bool(meta.get("complete", False)):
        raise ValueError(f"Feed-embedding cache for split={split!r} is partial; rebuild without --max-feeds")
    for name in ("feed_embeddings.f16", "feed_cat_logp.f16", "feed_ids.npy", "rows.npy"):
        if not (split_dir / name).is_file():
            raise FileNotFoundError(f"Incomplete feed-embedding cache: missing {split_dir / name}")
    return meta


class FeedEmbeddingStore:
    """Memory-mapped per-feed vectors: z [D] (decoder state of the shared next-category query) and log P(next category)
    over the 256 raw category ids. Key = feed_id; ``feed_ids`` is sorted, ``rows`` maps it to the physical row."""

    def __init__(self, root: str | Path, split: str, *, require_complete: bool = True, source_data_root: str | Path | None = None):
        self.root = Path(root).expanduser().resolve()
        self.split = str(split)
        self.split_dir = self.root / self.split
        self.meta = read_feed_embedding_cache_meta(self.root, self.split, require_complete=require_complete)
        if source_data_root is not None and self.meta.get("source_parts"):
            source_dir = Path(source_data_root).expanduser().resolve() / self.split / "impressions"
            current = [{"name": p.name, "size_bytes": p.stat().st_size, "mtime_ns": p.stat().st_mtime_ns}
                       for p in sorted(source_dir.glob("part-*.parquet"))]
            if current != self.meta["source_parts"]:
                raise ValueError(f"Source Parquet parts for split={self.split!r} differ from those used for the feed-embedding "
                                 "cache. Rebuild this split cache.")
        self.embedding_dim = int(self.meta["embedding_dim"])
        n = int(self.meta["num_feeds"])
        self.feed_ids = np.load(self.split_dir / "feed_ids.npy", mmap_mode="r")
        self.rows = np.load(self.split_dir / "rows.npy", mmap_mode="r")
        if not (self.feed_ids.ndim == self.rows.ndim == 1 and len(self.feed_ids) == len(self.rows) == n):
            raise ValueError("Feed-embedding cache index arrays disagree with metadata")
        if n > 1 and np.any(self.feed_ids[1:] <= self.feed_ids[:-1]):
            raise ValueError("Feed-embedding cache feed_ids must be strictly increasing")
        for name, width in (("feed_embeddings.f16", self.embedding_dim), ("feed_cat_logp.f16", FEED_CAT_CARDINALITY)):
            expected = n * width * np.dtype("<f2").itemsize
            actual = (self.split_dir / name).stat().st_size
            if actual != expected:
                raise ValueError(f"Feed-embedding cache {name} size mismatch: {actual:,} != {expected:,}")
        self.embeddings = np.memmap(self.split_dir / "feed_embeddings.f16", dtype="<f2", mode="r", shape=(n, self.embedding_dim))
        self.cat_logp = np.memmap(self.split_dir / "feed_cat_logp.f16", dtype="<f2", mode="r", shape=(n, FEED_CAT_CARDINALITY))

    def lookup_feed(self, feed_id: int) -> tuple[np.ndarray, np.ndarray]:
        pos = int(np.searchsorted(self.feed_ids, np.int64(feed_id)))
        if pos >= len(self.feed_ids) or int(self.feed_ids[pos]) != int(feed_id):
            raise KeyError(f"feed_id={feed_id} is absent from {self.split} feed-embedding cache {self.root}")
        row = int(self.rows[pos])
        return self.embeddings[row], self.cat_logp[row]
