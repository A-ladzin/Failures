from __future__ import annotations

import json
import math
import random
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterator, Sequence

from torch.utils.data import IterableDataset, get_worker_info

import numpy as np
import torch

EMBED_DIM = 128
CAT_CARDINALITY = 256
EVENT_CARDINALITY = 256
SOURCE_CARDINALITY = 256


# --------------------------------------------------------------------------------------
# Feature schema. Every feature belongs to exactly one *signal group*; the model builds one
# expert per group and learns (per feed / per candidate) how much to trust each expert.
#   rel  : raw f1..f5 and their feed-relative transforms (z, rank, feed stats, feed size)
#   ui   : user <-> item signals
#   hist : user-history <-> item signals (similarity, exact matches, per-event channels)
#   cat  : category popularity prior and category match
# --------------------------------------------------------------------------------------
N_EVENT_CODES = 8      # per-event-type similarity / exact-match channels (event codes 1..8)
N_EVENT_CAT_CODES = 10  # category x event decayed channels (event codes 1..10)
N_SOURCE_GROUPS = 6     # event sources 0..4 get their own channel, every other source is pooled into the last one
REL_SIGNALS = (        # signals that get feed_z / feed_rank companions
    "ui_cosine", "history_item_cosine_all", "history_item_cosine_recent10", "history_item_cosine_decay",
    "hist_sim_max_all", "hist_sim_decay_mean", "history_same_category_count_decay",
    "category_target_logit", "item_embedding_log_norm",
)
ITEM_REL_SIGNALS = ("item_log_cnt", "item_ctr_logit_all", "item_ctr_logit_deep")
HISTPOP_REL_SIGNALS = ("hist_pop_log_all", "hist_pop_log_mid", "hist_pop_engage_logit")
# Cross-user "future" popularity: counts of the item in the histories of ALL users of train+val+test (later feeds
# included) except the feed's own user fold (build_hist_stats.py --user-folds K). Same definition for every split.
FUTPOP_BASE = ("futpop_log_all", "futpop_log_view", "futpop_log_mid", "futpop_log_late", "futpop_engage_logit")
FUTPOP_REL_SIGNALS = ("futpop_log_all", "futpop_log_mid", "futpop_engage_logit")
HISTPOP_BASE = ("hist_pop_log_all", "hist_pop_log_view", "hist_pop_log_mid", "hist_pop_log_late", "hist_pop_engage_logit")

GROUP_NAMES = ("rel", "ui", "hist", "cat","pop")
_GROUP_FEATURES: dict[str, list[str]] = {
    "rel": [
        *(f"f{i}" for i in range(1, 6)),
        *(f"f{i}_feed_z" for i in range(1, 6)),
        *(f"f{i}_feed_rank" for i in range(1, 6)),
        "f_mean", "f_std", "f_min", "f_max", "f1_x_f2", "f3_x_f4",
        "feed_log_m", "feed_inv_m", "feed_category_count_log", "feed_category_share",
        # v7: rank aggregates over f1..f5, f-values relative to same-category candidates, candidate-set structure
        "f_rank_mean", "f_rank_std", "f_rank_min", "f_rank_max", "f_z_mean",
        *(f"f{i}_cat_{t}" for i in range(1, 6) for t in ("z", "rank")),
        "set_centrality", "set_nn_sim", "set_cos_centroid",
    ],
    "ui": [
        "item_embedding_present", "item_embedding_log_norm", "ui_cosine", "user_norm_log", "user_zero",
        "ui_cosine_feed_z", "ui_cosine_feed_rank", "item_embedding_log_norm_feed_z", "item_embedding_log_norm_feed_rank",
    ],
    "hist": [
        "history_len_norm", "history_embedding_coverage", "history_unique_item_count_log",
        "history_unique_category_count_log", "history_same_item_count_log", "history_same_item_last_age_norm",
        "history_same_category_count_log", "history_same_category_last_age_norm",
        "history_same_category_count_recent10_log", "history_same_category_count_recent50_log",
        "history_same_category_count_decay",
        "history_item_cosine_all", "history_item_cosine_recent10", "history_item_cosine_decay",
        "hist_sim_max_all", "hist_sim_top3", "hist_sim_max_recent20", "hist_sim_decay_mean",
        *(f"hist_sim_max_event_{k}" for k in range(1, N_EVENT_CODES + 1)),
        *(f"hist_same_item_event_{k}_log" for k in range(1, N_EVENT_CODES + 1)),
        *(f"history_same_category_event_type_{k}_decay" for k in range(1, N_EVENT_CAT_CODES + 1)),
        *(f"{s}_feed_{t}" for s in ("history_item_cosine_all", "history_item_cosine_recent10",
                                    "history_item_cosine_decay", "hist_sim_max_all", "hist_sim_decay_mean",
                                    "history_same_category_count_decay") for t in ("z", "rank")),
        # v7: category channels split by event SOURCE, category share/rank inside the history, history shape
        *(f"history_same_category_source_{k}_decay" for k in range(N_SOURCE_GROUPS)),
        "history_category_share", "history_category_rank_log", "history_category_entropy", "history_top_category_share",
        "history_last_category_match", "history_last3_category_match"
    ],
    "cat": [
        "category_target_logit", "category_target_support",
        "category_target_logit_feed_z", "category_target_logit_feed_rank",
        # item-level prior from train labels (time-causal, see ItemStats); all-position and deep-position (pos>=30) CTR
        "item_seen", "item_log_cnt", "item_ctr_logit_all", "item_deep_log_cnt", "item_ctr_logit_deep",
        "item_log_cnt_feed_z", "item_log_cnt_feed_rank", "item_ctr_logit_all_feed_z", "item_ctr_logit_all_feed_rank",
        "item_ctr_logit_deep_feed_z", "item_ctr_logit_deep_feed_rank",
        # item popularity / engagement counted in all users' histories (build_hist_stats.py)

        # cross-user counts over all histories incl. later feeds and val/test, own user fold excluded (user-fold table)
        # *FUTPOP_BASE, *(f"{s}_feed_{t}" for s in FUTPOP_REL_SIGNALS for t in ("z", "rank")),
    ],
    "pop":
    [        "hist_pop_log_all", "hist_pop_log_view", "hist_pop_log_mid", "hist_pop_log_late", "hist_pop_engage_logit",
        "hist_pop_log_all_feed_z", "hist_pop_log_all_feed_rank", "hist_pop_log_mid_feed_z", "hist_pop_log_mid_feed_rank",
        "hist_pop_engage_logit_feed_z", "hist_pop_engage_logit_feed_rank"]
}
NUMERIC_FEATURE_NAMES = tuple(n for g in GROUP_NAMES for n in _GROUP_FEATURES[g])
assert len(set(NUMERIC_FEATURE_NAMES)) == len(NUMERIC_FEATURE_NAMES), "duplicate feature names"
NUM_NUMERIC_FEATURES = len(NUMERIC_FEATURE_NAMES)
_NAME_TO_COL = {n: i for i, n in enumerate(NUMERIC_FEATURE_NAMES)}
FEATURE_GROUP_INDICES: dict[str, list[int]] = {g: [_NAME_TO_COL[n] for n in _GROUP_FEATURES[g]] for g in GROUP_NAMES}
# Small shared context given to every expert and to the gate (feed size / history richness).
CONTEXT_FEATURES = ("feed_log_m", "history_len_norm", "history_embedding_coverage", "user_zero", "user_norm_log")
CONTEXT_INDICES = [_NAME_TO_COL[n] for n in CONTEXT_FEATURES]

# History positions/lengths are log-normalised so that histories up to 1024 events (UserHistoryStore) stay in [0, 1]
# and short histories keep their resolution. Cache version 3 (feature_cache.CACHE_VERSION).
HIST_LOG_NORM = math.log1p(1024)

# Optional switches for suspicious features: groups of columns that can be neutralised (zeroed after standardisation,
# stored in the checkpoint) at launch with --drop-feature-groups / --drop-features. Nothing is dropped by default.
FEATURE_DROP_GROUPS: dict[str, tuple[str, ...]] = {
    # counters whose distribution depends on how many events the history extension added (train feeds are extended
    # much more often than val/test feeds)
    "len_counts": ("history_len_norm", "history_embedding_coverage", "history_unique_item_count_log",
                   "history_unique_category_count_log", "history_same_item_count_log", "history_same_category_count_log",
                   "history_category_share", "history_category_rank_log", "history_category_entropy",
                   "history_top_category_share"),
    # item CTR / exposure counters from (position-biased) train labels
    "item_stats": ("item_seen", "item_log_cnt", "item_ctr_logit_all", "item_deep_log_cnt", "item_ctr_logit_deep",
                   "item_log_cnt_feed_*", "item_ctr_logit_all_feed_*", "item_ctr_logit_deep_feed_*"),
    "category_prior": ("category_target_logit", "category_target_support", "category_target_logit_feed_*"),
    # item popularity counted in all users' histories
    "hist_pop": ("hist_pop_*",),
    "futpop": ("futpop_*",),
    # rank companions (z-scores stay)
    "feed_rank": ("*_feed_rank", "f?_cat_rank"),
    # per-event-type / per-source history channels
    "event_channels": ("hist_sim_max_event_*", "hist_same_item_event_*_log", "history_same_category_event_type_*_decay"),
    "source_channels": ("history_same_category_source_*_decay",),
    "set_structure": ("set_centrality", "set_nn_sim", "set_cos_centroid"),

    "rel": [
        *(f"f{i}_feed_z" for i in range(1, 6)),
        *(f"f{i}_feed_rank" for i in range(1, 6)),
        "f_mean", "f_std", "f_min", "f_max", "f1_x_f2", "f3_x_f4",
        "feed_log_m", "feed_inv_m", "feed_category_count_log", "feed_category_share",
        # v7: rank aggregates over f1..f5, f-values relative to same-category candidates, candidate-set structure
        "f_rank_mean", "f_rank_std", "f_rank_min", "f_rank_max", "f_z_mean",
        *(f"f{i}_cat_{t}" for i in range(1, 6) for t in ("z", "rank")),
        "set_centrality", "set_nn_sim", "set_cos_centroid",
    ],
    "ui": [
        "item_embedding_present", "item_embedding_log_norm", "ui_cosine", "user_norm_log", "user_zero",
        "ui_cosine_feed_z", "ui_cosine_feed_rank", "item_embedding_log_norm_feed_z", "item_embedding_log_norm_feed_rank",
    ],
    "hist": [
        "history_len_norm", "history_embedding_coverage", "history_unique_item_count_log",
        "history_unique_category_count_log", "history_same_item_count_log", "history_same_item_last_age_norm",
        "history_same_category_count_log", "history_same_category_last_age_norm",
        "history_same_category_count_recent10_log", "history_same_category_count_recent50_log",
        "history_same_category_count_decay",
        "history_item_cosine_all", "history_item_cosine_recent10", "history_item_cosine_decay",
        "hist_sim_max_all", "hist_sim_top3", "hist_sim_max_recent20", "hist_sim_decay_mean",
        *(f"hist_sim_max_event_{k}" for k in range(1, N_EVENT_CODES + 1)),
        *(f"hist_same_item_event_{k}_log" for k in range(1, N_EVENT_CODES + 1)),
        *(f"history_same_category_event_type_{k}_decay" for k in range(1, N_EVENT_CAT_CODES + 1)),
        *(f"{s}_feed_{t}" for s in ("history_item_cosine_all", "history_item_cosine_recent10",
                                    "history_item_cosine_decay", "hist_sim_max_all", "hist_sim_decay_mean",
                                    "history_same_category_count_decay") for t in ("z", "rank")),
        # v7: category channels split by event SOURCE, category share/rank inside the history, history shape
        *(f"history_same_category_source_{k}_decay" for k in range(N_SOURCE_GROUPS)),
        "history_category_share", "history_category_rank_log", "history_category_entropy", "history_top_category_share",
        "history_last_category_match", "history_last3_category_match",
    ],
    "cat": [
        "category_target_logit", "category_target_support",
        "category_target_logit_feed_z", "category_target_logit_feed_rank",
        # item-level prior from train labels (time-causal, see ItemStats); all-position and deep-position (pos>=30) CTR
        "item_seen", "item_log_cnt", "item_ctr_logit_all", "item_deep_log_cnt", "item_ctr_logit_deep",
        "item_log_cnt_feed_z", "item_log_cnt_feed_rank", "item_ctr_logit_all_feed_z", "item_ctr_logit_all_feed_rank",
        "item_ctr_logit_deep_feed_z", "item_ctr_logit_deep_feed_rank",
        # item popularity / engagement counted in all users' histories (build_hist_stats.py)

        # cross-user counts over all histories incl. later feeds and val/test, own user fold excluded (user-fold table)
        # *FUTPOP_BASE, *(f"{s}_feed_{t}" for s in FUTPOP_REL_SIGNALS for t in ("z", "rank")),
    ],
    "pop":
    [        "hist_pop_log_all", "hist_pop_log_view", "hist_pop_log_mid", "hist_pop_log_late", "hist_pop_engage_logit",
        "hist_pop_log_all_feed_z", "hist_pop_log_all_feed_rank", "hist_pop_log_mid_feed_z", "hist_pop_log_mid_feed_rank",
        "hist_pop_engage_logit_feed_z", "hist_pop_engage_logit_feed_rank"],
    "v7":[
            *(f"history_same_category_source_{k}_decay" for k in range(N_SOURCE_GROUPS)),
        "history_category_share", "history_category_rank_log", "history_category_entropy", "history_top_category_share",
        "history_last_category_match", "history_last3_category_match",
        
        "f_rank_mean", "f_rank_std", "f_rank_min", "f_rank_max", "f_z_mean",
        *(f"f{i}_cat_{t}" for i in range(1, 6) for t in ("z", "rank")),
        "set_centrality", "set_nn_sim", "set_cos_centroid"
    ]
    
}


def resolve_dropped_features(groups: Sequence[str] = (), names: Sequence[str] = ()) -> tuple[str, ...]:
    """Feature names selected by group names and/or names/fnmatch globs (e.g. 'item_ctr_*'), in column order."""
    import fnmatch
    patterns: list[str] = []
    for g in groups:
        if g not in FEATURE_DROP_GROUPS:
            raise ValueError(f"Unknown feature group {g!r}; choose from {sorted(FEATURE_DROP_GROUPS)}")
        patterns += FEATURE_DROP_GROUPS[g]
    patterns += list(names)
    hit = [n for n in NUMERIC_FEATURE_NAMES if any(fnmatch.fnmatchcase(n, p) for p in patterns)]
    for p in patterns:
        if not any(fnmatch.fnmatchcase(n, p) for n in NUMERIC_FEATURE_NAMES):
            raise ValueError(f"Feature pattern {p!r} matches no feature")
    return tuple(hit)


POS_UNKNOWN = 301     # 'pos' bucket for missing positions; valid positions are 0..300
POS_CARDINALITY = 302

BASE_COLUMNS = [
    "feed_id", "timestamp", "user_id", "category_id",
    "f1", "f2", "f3", "f4", "f5",
    "item_id__embedding_idx", "item_id", "user_embedding",
    "history__item_id", "history__category_id", "history__event_type",
    "history__event_source", "history__item_id__embedding_idx",
]


def safe_list(row: dict[str, Any], key: str) -> list[Any]:
    value = row.get(key)
    return [] if value is None else value


def _as_int_array(values: Sequence[Any], length: int | None = None) -> np.ndarray:
    out = np.asarray(values, dtype=np.int64)
    if length is not None and out.size != length:
        raise ValueError(f"Expected length {length}, got {out.size}")
    return out


def avg_rank_pct(values: np.ndarray) -> np.ndarray:
    """Average-tie percentile rank in [0, 1]; invariant to candidate order."""
    n = int(values.size)
    if n <= 1:
        return np.zeros(n, dtype=np.float32)
    order = np.argsort(values, kind="mergesort")
    sorted_values = values[order]
    out = np.empty(n, dtype=np.float32)
    start = 0
    while start < n:
        end = start + 1
        while end < n and sorted_values[end] == sorted_values[start]:
            end += 1
        out[order[start:end]] = np.float32(((start + end - 1) / 2.0) / (n - 1))
        start = end
    return out


def load_embedding_memmap(split_dir: Path) -> tuple[np.memmap, dict[str, Any]]:
    emb_dir = split_dir / "item_embeddings"
    meta_path = emb_dir / "data.meta"
    data_path = emb_dir / "data.memmap"
    if not meta_path.exists() or not data_path.exists():
        raise FileNotFoundError(f"Expected data.meta and data.memmap under {emb_dir}")
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    shape = tuple(int(v) for v in meta["shape"])
    dtype = np.dtype(meta["dtype"])
    order = meta.get("order", "C")
    if len(shape) != 2 or shape[1] != EMBED_DIM:
        raise ValueError(f"Expected item embedding shape (N, {EMBED_DIM}), got {shape}")
    expected = int(np.prod(shape)) * dtype.itemsize
    if data_path.stat().st_size < expected:
        raise ValueError(f"Embedding table truncated: {data_path.stat().st_size} < {expected} bytes")
    return np.memmap(data_path, dtype=dtype, mode="r", shape=shape, order=order), meta


def lookup_vectors(indices: np.ndarray, matrix: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    indices = np.asarray(indices, dtype=np.int64)
    vectors = np.zeros((indices.size, EMBED_DIM), dtype=np.float32)
    present = indices >= 0
    if present.any():
        bad = indices[present] >= matrix.shape[0]
        if bad.any():
            bad_idx = int(indices[present][np.flatnonzero(bad)[0]])
            raise IndexError(f"Embedding index {bad_idx} outside table of size {matrix.shape[0]}")
        vectors[present] = np.asarray(matrix[indices[present]], dtype=np.float32)
    return vectors, present


def _time_features(timestamp: int) -> tuple[float, float, float, float, float]:
    if timestamp <= 0:
        return 0.0, 1.0, 0.0, 1.0, 0.0
    dt = datetime.fromtimestamp(int(timestamp), tz=timezone.utc)
    hour = dt.hour + dt.minute / 60.0
    weekday = dt.weekday()
    unix_day = float(timestamp) / 86400.0
    # Stable, scaled absolute-time feature; the phase features model cyclical patterns.
    return (
        math.sin(2.0 * math.pi * hour / 24.0),
        math.cos(2.0 * math.pi * hour / 24.0),
        math.sin(2.0 * math.pi * weekday / 7.0),
        math.cos(2.0 * math.pi * weekday / 7.0),
        (unix_day - 20000.0) / 100.0,
    )


CAT_FOLDS = 5


def load_or_compute_category_stats(data_root: Path, cache_path: Path, disabled: bool = False) -> dict[str, Any] | None:
    """Category target statistics from train, kept per fold (feed_id % CAT_FOLDS).

    Train feeds use K-fold target encoding (totals minus their own fold), val/test use the full totals. Unlike
    leave-one-feed-out, this gives no feed-specific offset that depends on the feed's own labels, so
    tree models cannot decode labels from tiny feature differences.
    """
    if disabled:
        return None
    if cache_path.exists():
        stats = json.loads(cache_path.read_text(encoding="utf-8"))
        if stats.get("schema_version") == 2 and len(stats.get("counts", [])) == CAT_CARDINALITY:
            print(f"Loaded category target statistics from {cache_path}", flush=True)
            return stats
        print(f"Ignoring incompatible category stats cache: {cache_path}", flush=True)

    import pyarrow.parquet as pq
    parts = sorted((data_root / "train" / "impressions").glob("part-*.parquet"))
    if not parts:
        raise FileNotFoundError(f"No train Parquet parts under {data_root / 'train' / 'impressions'}")
    counts_f = np.zeros((CAT_FOLDS, CAT_CARDINALITY), dtype=np.int64)
    pos_f = np.zeros((CAT_FOLDS, CAT_CARDINALITY), dtype=np.int64)
    for part_i, part in enumerate(parts, 1):
        pf = pq.ParquetFile(part)
        for batch in pf.iter_batches(batch_size=512, columns=["feed_id", "category_id", "target"], use_threads=True):
            feed_ids = np.asarray(batch.column(0).to_numpy(zero_copy_only=False), dtype=np.int64)
            lengths = np.asarray(batch.column(1).value_lengths().to_numpy(zero_copy_only=False), dtype=np.int64)
            cats = np.asarray(batch.column(1).flatten().to_numpy(zero_copy_only=False), dtype=np.int64)
            ys = np.clip(np.asarray(batch.column(2).flatten().to_numpy(zero_copy_only=False), dtype=np.int64), 0, 1)
            if cats.size != ys.size:
                raise ValueError(f"category/target flattened length mismatch in {part}")
            fold = np.repeat(feed_ids % CAT_FOLDS, lengths)
            ok = (cats >= 0) & (cats < CAT_CARDINALITY)
            flat = fold[ok] * CAT_CARDINALITY + cats[ok]
            counts_f += np.bincount(flat, minlength=CAT_FOLDS * CAT_CARDINALITY).reshape(CAT_FOLDS, CAT_CARDINALITY)
            pos_f += np.bincount(flat, weights=ys[ok], minlength=CAT_FOLDS * CAT_CARDINALITY).astype(np.int64).reshape(CAT_FOLDS, CAT_CARDINALITY)
        print(f"Category stats: scanned {part_i}/{len(parts)} train parquet parts", flush=True)
    stats = {
        "schema_version": 2, "folds": CAT_FOLDS,
        "counts": counts_f.sum(0).tolist(), "positives": pos_f.sum(0).tolist(),
        "fold_counts": counts_f.tolist(), "fold_positives": pos_f.tolist(),
        "total_candidates": int(counts_f.sum()), "total_positives": int(pos_f.sum()), "smoothing_alpha": 500.0,
    }
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    cache_path.write_text(json.dumps(stats), encoding="utf-8")
    print(f"Saved category target statistics: {stats['total_candidates']:,} candidates -> {cache_path}", flush=True)
    return stats


def _category_prior_features(categories: np.ndarray, category_stats: dict[str, Any] | None,
                             fold: int | None) -> tuple[np.ndarray, np.ndarray]:
    m = int(categories.size)
    if not category_stats:
        return np.zeros(m, dtype=np.float32), np.zeros(m, dtype=np.float32)
    counts = np.asarray(category_stats["counts"], dtype=np.float64)
    positives = np.asarray(category_stats["positives"], dtype=np.float64)
    total = float(category_stats["total_candidates"]); total_pos = float(category_stats["total_positives"])
    if fold is not None:  # train feed: exclude its own fold (K-fold target encoding)
        fc = np.asarray(category_stats["fold_counts"][fold], dtype=np.float64)
        fp = np.asarray(category_stats["fold_positives"][fold], dtype=np.float64)
        counts, positives = np.maximum(counts - fc, 0.0), np.maximum(positives - fp, 0.0)
        total, total_pos = max(total - fc.sum(), 1.0), total_pos - fp.sum()
    base_rate = total_pos / max(total, 1.0)
    alpha = float(category_stats.get("smoothing_alpha", 500.0))
    rates = np.clip((positives + alpha * base_rate) / (counts + alpha), 1e-6, 1.0 - 1e-6)
    base_logit = np.log(base_rate / max(1.0 - base_rate, 1e-6))
    logits = np.log(rates / (1.0 - rates)) - base_logit
    support = np.log1p(counts) / max(np.log1p(counts.max()), 1.0)
    return logits[categories].astype(np.float32), support[categories].astype(np.float32)


_HASH_MULT = np.uint64(11400714819323198485)


def user_fold(user_ids: np.ndarray, k: int) -> np.ndarray:
    """Deterministic user -> fold in [0, k) (shared by build_hist_stats.py and the reader)."""
    with np.errstate(over="ignore"):
        h = np.asarray(user_ids, dtype=np.int64).astype(np.uint64) * _HASH_MULT
    return ((h >> np.uint64(20)) % np.uint64(k)).astype(np.int64)


def item_bucket(ids: np.ndarray, nb_bits: int) -> np.ndarray:
    """Deterministic multiplicative hash of item ids into 2**nb_bits buckets (shared by builder and reader)."""
    with np.errstate(over="ignore"):
        h = np.asarray(ids, dtype=np.int64).astype(np.uint64) * _HASH_MULT
    return (h >> np.uint64(64 - nb_bits)).astype(np.int64)


class ItemStats:
    """Item-level label statistics from train, split into time blocks (built by build_item_stats.py).

    Channels: 0 count(all positions), 1 positives(all), 2 count(deep positions), 3 positives(deep).
    * val/test feeds use the totals of all blocks (they come after train).
    * a train feed in time block b uses only blocks < b - time-causal like val/test and free of own-label leakage.
    Hash collisions (several items per bucket) just add noise; stats are smoothed towards the global base rate.
    """
    SMOOTH = 20.0

    def __init__(self, prefix: str | Path):
        prefix = Path(prefix)
        self.meta = json.loads(Path(str(prefix) + ".json").read_text(encoding="utf-8"))
        self.arr = np.load(str(prefix) + ".npy", mmap_mode="r")
        self.nb_bits = int(self.meta["nb_bits"]); self.blocks = int(self.meta["blocks"])
        self.edges = np.asarray(self.meta["edges"], dtype=np.int64)
        self.base_all = float(self.meta["base_all"]); self.base_deep = float(self.meta["base_deep"])

    def lookup(self, item_ids: np.ndarray, timestamp: int, causal: bool) -> np.ndarray:
        """Returns (4, M) float64: count_all, pos_all, count_deep, pos_deep."""
        buckets = item_bucket(item_ids, self.nb_bits)
        upto = int(np.searchsorted(self.edges, timestamp, side="right")) if causal else self.blocks
        if upto <= 0:
            return np.zeros((4, len(buckets)), dtype=np.float64)
        order = np.argsort(buckets)  # sorted gather is much friendlier to the memmap
        out = np.zeros((4, len(buckets)), dtype=np.float64)
        out[:, order] = np.asarray(self.arr[:, :upto, :][:, :, buckets[order]], dtype=np.float64).sum(axis=1)
        return out

    def features(self, item_ids: np.ndarray, timestamp: int, causal: bool) -> dict[str, np.ndarray]:
        c_a, p_a, c_d, p_d = self.lookup(item_ids, timestamp, causal)
        a = self.SMOOTH

        def logit_rate(p, c, base):
            r = np.clip((p + a * base) / (c + a), 1e-6, 1 - 1e-6)
            return np.log(r / (1 - r)) - math.log(base / (1 - base))
        return {
            "item_seen": (c_a > 0).astype(np.float32),
            "item_log_cnt": np.log1p(c_a).astype(np.float32),
            "item_ctr_logit_all": logit_rate(p_a, c_a, self.base_all).astype(np.float32),
            "item_deep_log_cnt": np.log1p(c_d).astype(np.float32),
            "item_ctr_logit_deep": logit_rate(p_d, c_d, self.base_deep).astype(np.float32),
        }


class ItemHistStats:
    """Item popularity in users' histories (see build_hist_stats.py for layout and causality rules)."""
    SMOOTH = 20.0

    def __init__(self, prefix: str | Path, split: str):
        prefix = Path(prefix)
        self.meta = json.loads(Path(str(prefix) + ".json").read_text(encoding="utf-8"))
        self.arr = np.load(str(prefix) + ".npy", mmap_mode="r")
        self.nb_bits = int(self.meta["nb_bits"]); self.blocks = int(self.meta["blocks"]); self.channels = int(self.meta["channels"])
        self.edges = np.asarray(self.meta["edges"], dtype=np.int64)
        self.base = float(self.meta["base_engage"]); self.split = split
        self.user_folds = int(self.meta.get("user_folds") or 0)
        fold_path = Path(str(prefix) + ".fold.npy")
        self.fold_arr = np.load(fold_path, mmap_mode="r") if self.user_folds and fold_path.is_file() else None
        self.fold_base = float(self.meta.get("fold_base_engage") or self.base)

    @property
    def has_fold_table(self) -> bool:
        return self.fold_arr is not None

    def fold_features(self, item_ids: np.ndarray, user_id: int) -> dict[str, np.ndarray]:
        """Cross-user popularity over ALL histories (train+val+test, any time) minus the feed user's own fold.

        Own fold removal also removes the user's own earlier/later snapshots in every split, so a train feed cannot see
        the clicks that its own user made after it (they sit in that user's later histories); val/test feeds get the same
        definition. The remaining folds are rescaled by K/(K-1)."""
        names = FUTPOP_BASE
        if self.fold_arr is None:
            return {n: np.zeros(len(item_ids), dtype=np.float32) for n in names}
        k = self.user_folds
        buckets = item_bucket(item_ids, self.nb_bits)
        order = np.argsort(buckets)
        rows = np.zeros((len(buckets), self.channels * k), dtype=np.float64)
        rows[order] = np.asarray(self.fold_arr[buckets[order]], dtype=np.float64)
        rows = rows.reshape(len(buckets), self.channels, k)
        own = int(user_fold(np.asarray([user_id]), k)[0])
        cnt = (rows.sum(-1) - rows[:, :, own]) * (k / (k - 1.0))
        c_all, c_view, c_mid, c_late = cnt[:, 0], cnt[:, 1], cnt[:, 2], cnt[:, 3]
        a = self.SMOOTH
        base = self.fold_base
        r = np.clip(((c_mid + c_late) + a * base) / (c_all + a), 1e-6, 1 - 1e-6)
        return {
            "futpop_log_all": np.log1p(c_all).astype(np.float32), "futpop_log_view": np.log1p(c_view).astype(np.float32),
            "futpop_log_mid": np.log1p(c_mid).astype(np.float32), "futpop_log_late": np.log1p(c_late).astype(np.float32),
            "futpop_engage_logit": (np.log(r / (1 - r)) - math.log(base / (1 - base))).astype(np.float32),
        }

    def features(self, item_ids: np.ndarray, timestamp: int) -> dict[str, np.ndarray]:
        buckets = item_bucket(item_ids, self.nb_bits)
        order = np.argsort(buckets)
        rows = np.zeros((len(buckets), self.channels * (self.blocks + 2)), dtype=np.float64)
        rows[order] = np.asarray(self.arr[buckets[order]], dtype=np.float64)
        rows = rows.reshape(len(buckets), self.channels, self.blocks + 2)
        if self.split == "train":
            upto = int(np.searchsorted(self.edges, timestamp, side="right"))
            cnt = rows[:, :, :upto].sum(-1)
        else:
            cnt = rows[:, :, :self.blocks].sum(-1) + rows[:, :, self.blocks + (self.split == "test")]
        c_all, c_view, c_mid, c_late = cnt[:, 0], cnt[:, 1], cnt[:, 2], cnt[:, 3]
        a = self.SMOOTH
        r = np.clip(((c_mid + c_late) + a * self.base) / (c_all + a), 1e-6, 1 - 1e-6)
        return {
            "hist_pop_log_all": np.log1p(c_all).astype(np.float32), "hist_pop_log_view": np.log1p(c_view).astype(np.float32),
            "hist_pop_log_mid": np.log1p(c_mid).astype(np.float32), "hist_pop_log_late": np.log1p(c_late).astype(np.float32),
            "hist_pop_engage_logit": (np.log(r / (1 - r)) - math.log(self.base / (1 - self.base))).astype(np.float32),
        }


def _feed_rel(v: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Feed-relative z-score and average-tie percentile rank (both invariant to candidate order)."""
    v = np.asarray(v, dtype=np.float64)
    if v.size <= 1:
        return np.zeros(v.size, dtype=np.float32), np.zeros(v.size, dtype=np.float32)
    z = (v - v.mean()) / max(float(v.std()), 1e-6)
    return np.clip(z, -8.0, 8.0).astype(np.float32), avg_rank_pct(v)


def prepare_feed(row: dict[str, Any], embeddings: np.ndarray, with_target: bool,
                 category_stats: dict[str, Any] | None = None, with_pos: bool = False,
                 loo: bool = False, item_stats: "ItemStats | None" = None,
                 hist_stats: "ItemHistStats | None" = None,
                 numeric_cache: Any = None, user_history_store: Any = None,
                 history_embedding_resolver: Any = None) -> dict[str, Any] | None:
    """Convert one raw impression row into an in-memory feed example.

    With `user_history_store`, all history-dependent signals use the causal expanded
    snapshot keyed by feed_id. Stored embedding indexes are resolved against the
    embedding table of the split that originally produced each history event.
    With `numeric_cache`, numeric features are loaded from a cache built with the
    same UserHistoryStore id; candidate and history vectors are still loaded online.
    """
    item_ids = np.asarray(safe_list(row, "item_id"), dtype=np.int64)
    m = int(item_ids.size)
    if m == 0:
        return None

    categories_raw = _as_int_array(safe_list(row, "category_id"), m)
    categories = np.clip(categories_raw, 0, CAT_CARDINALITY - 1)
    target = None
    if with_target:
        target = np.asarray(safe_list(row, "target"), dtype=np.int64)
        if target.size != m:
            raise ValueError(f"feed_id={row.get('feed_id')}: expected target length {m}, got {target.size}")
        target = np.clip(target, 0, 1).astype(np.float32)
    positions = None
    if with_pos:
        pos_raw = row.get("pos")
        if pos_raw is None:
            positions = np.full(m, POS_UNKNOWN, dtype=np.int64)
        else:
            positions = np.asarray([POS_UNKNOWN if p is None else p for p in pos_raw], dtype=np.int64)
            if positions.size != m:
                raise ValueError(f"feed_id={row.get('feed_id')}: pos length {positions.size} != M={m}")
            positions = np.where((positions < 0) | (positions > 300), POS_UNKNOWN, positions)

    raw_numeric = []
    for j in range(1, 6):
        vals = np.asarray(safe_list(row, f"f{j}"), dtype=np.float32)
        if vals.size != m:
            raise ValueError(f"feed_id={row.get('feed_id')}: f{j} length {vals.size} != M={m}")
        raw_numeric.append(np.nan_to_num(vals, nan=0.0, posinf=0.0, neginf=0.0))
    raw_matrix = np.stack(raw_numeric, axis=1).astype(np.float32, copy=False)

    item_emb_idx = _as_int_array(safe_list(row, "item_id__embedding_idx"), m)
    item_vecs, item_emb_present = lookup_vectors(item_emb_idx, embeddings)

    user_id = int(row.get("user_id") or 0)
    user_vec = np.asarray(safe_list(row, "user_embedding"), dtype=np.float32)
    if user_vec.size != EMBED_DIM:
        raise ValueError(f"feed_id={row.get('feed_id')}: expected 128 user embedding values, got {user_vec.size}")
    user_vec = np.nan_to_num(user_vec, nan=0.0, posinf=0.0, neginf=0.0)

    feed_id = int(row.get("feed_id") or 0)
    expanded_history = user_history_store.lookup_feed(feed_id) if user_history_store is not None else None
    if expanded_history is not None:
        hist_item_ids = np.asarray(expanded_history["item_id"], dtype=np.int64)
        hist_categories_raw = np.asarray(expanded_history["category"], dtype=np.int64)
        hist_events_raw = np.asarray(expanded_history["event_type"], dtype=np.int64)
        hist_sources_raw = np.asarray(expanded_history["event_source"], dtype=np.int64)
        hist_indices = np.asarray(expanded_history["embedding_idx"], dtype=np.int64)
        # 0 = event of the feed's own snapshot, 1/2 = older event added by the store (see user_history_store).
        hist_extension_raw = np.asarray(expanded_history["extension_type"], dtype=np.int64)
        if history_embedding_resolver is None:
            raise ValueError("UserHistoryStore requires a SplitEmbeddingResolver")
        hist_vecs, hist_emb_present = history_embedding_resolver.lookup(
            hist_indices, np.asarray(expanded_history["embedding_split"], dtype=np.int64)
        )
        history_was_expanded = True
    else:
        hist_item_ids = np.asarray(safe_list(row, "history__item_id"), dtype=np.int64)
        hist_categories_raw = np.asarray(safe_list(row, "history__category_id"), dtype=np.int64)
        hist_events_raw = np.asarray(safe_list(row, "history__event_type"), dtype=np.int64)
        hist_sources_raw = np.asarray(safe_list(row, "history__event_source"), dtype=np.int64)
        hist_indices = np.asarray(safe_list(row, "history__item_id__embedding_idx"), dtype=np.int64)
        hist_vecs, hist_emb_present = lookup_vectors(hist_indices, embeddings)
        hist_extension_raw = np.zeros(hist_indices.size, dtype=np.int64)   # raw snapshot: all own events
        history_was_expanded = False
    hist_sizes = [a.size for a in (hist_item_ids, hist_categories_raw, hist_events_raw, hist_sources_raw, hist_indices,
                                   hist_extension_raw)]
    if len(set(hist_sizes)) != 1:
        raise ValueError(f"feed_id={feed_id}: inconsistent history lengths {hist_sizes}")
    h = hist_sizes[0]
    if hist_vecs.shape != (h, EMBED_DIM) or hist_emb_present.shape != (h,):
        raise ValueError(f"feed_id={feed_id}: resolved history embedding shapes do not match history length {h}")
    hist_categories = np.clip(hist_categories_raw, 0, CAT_CARDINALITY - 1)
    hist_events = np.clip(hist_events_raw, 0, EVENT_CARDINALITY - 1)
    hist_sources = np.clip(hist_sources_raw, 0, SOURCE_CARDINALITY - 1)
    hist_extension = np.clip(hist_extension_raw, 0, 2)

    def pack(numeric: np.ndarray) -> dict[str, Any]:
        result: dict[str, Any] = {
            "feed_id": int(row.get("feed_id") or 0),
            "timestamp": int(row.get("timestamp") or 0),
            "user_id": user_id,
            "user_vec": user_vec.astype(np.float32, copy=False),
            "item_ids": item_ids,
            "categories": categories.astype(np.int64, copy=False),
            "item_vecs": item_vecs,
            "item_emb_present": item_emb_present.astype(np.bool_, copy=False),
            "numeric": numeric,
            "hist_item_ids": hist_item_ids,
            "hist_categories": hist_categories.astype(np.int64, copy=False),
            "hist_events": hist_events.astype(np.int64, copy=False),
            "hist_sources": hist_sources.astype(np.int64, copy=False),
            "hist_extension": hist_extension.astype(np.int64, copy=False),
            "hist_vecs": hist_vecs,
            "hist_emb_present": hist_emb_present.astype(np.bool_, copy=False),
            "history_was_expanded": bool(history_was_expanded),
        }
        if with_target:
            result["target"] = target
        if with_pos:
            result["positions"] = positions
        return result

    if numeric_cache is not None:
        return pack(numeric_cache.get(int(row.get("feed_id") or 0), m))

    feats: dict[str, np.ndarray] = {}

    def put(name: str, value: Any) -> None:
        arr = np.asarray(value, dtype=np.float32)
        if arr.ndim == 0:
            arr = np.full(m, float(arr), dtype=np.float32)
        feats[name] = np.nan_to_num(arr, nan=0.0, posinf=0.0, neginf=0.0)

    # ---- rel group -------------------------------------------------------------------
    for j in range(5):
        put(f"f{j + 1}", raw_numeric[j])
        z, r = _feed_rel(raw_numeric[j])
        put(f"f{j + 1}_feed_z", z)
        put(f"f{j + 1}_feed_rank", r)
    put("f_mean", raw_matrix.mean(axis=1)); put("f_std", raw_matrix.std(axis=1))
    put("f_min", raw_matrix.min(axis=1)); put("f_max", raw_matrix.max(axis=1))
    put("f1_x_f2", raw_numeric[0] * raw_numeric[1]); put("f3_x_f4", raw_numeric[2] * raw_numeric[3])
    put("feed_log_m", math.log1p(m) / math.log(301.0)); put("feed_inv_m", 1.0 / m)
    category_counts = Counter(int(c) for c in categories if int(c) > 0)
    feed_cat_counts = np.asarray([category_counts.get(int(c), 0) if int(c) > 0 else 0 for c in categories], dtype=np.float32)
    put("feed_category_count_log", np.log1p(feed_cat_counts)); put("feed_category_share", feed_cat_counts / float(max(m, 1)))

    # v7 rank aggregates (rank/z are already computed above for every f)
    rank_mat = np.stack([feats[f"f{j + 1}_feed_rank"] for j in range(5)], axis=1)
    put("f_rank_mean", rank_mat.mean(axis=1)); put("f_rank_std", rank_mat.std(axis=1))
    put("f_rank_min", rank_mat.min(axis=1)); put("f_rank_max", rank_mat.max(axis=1))
    put("f_z_mean", np.stack([feats[f"f{j + 1}_feed_z"] for j in range(5)], axis=1).mean(axis=1))
    # v7 f-values relative to the candidates of the same category (scales differ strongly between categories)
    for j in range(5):
        zc = np.zeros(m, dtype=np.float32); rc = np.full(m, 0.5, dtype=np.float32)
        for c in category_counts:
            idx = np.flatnonzero(categories == c)
            if idx.size > 1:
                zz, rr = _feed_rel(raw_numeric[j][idx]); zc[idx] = zz; rc[idx] = rr
        put(f"f{j + 1}_cat_z", zc); put(f"f{j + 1}_cat_rank", rc)

    # ---- ui group --------------------------------------------------------------------
    item_norm = np.linalg.norm(item_vecs, axis=1).astype(np.float32)
    user_norm = float(np.linalg.norm(user_vec))
    ui_cosine = (item_vecs @ user_vec) / np.maximum(item_norm * user_norm, 1e-6)
    put("item_embedding_present", item_emb_present.astype(np.float32))
    put("item_embedding_log_norm", np.log1p(item_norm))
    put("ui_cosine", ui_cosine)
    # v7 candidate-set structure from the item embeddings: how central / duplicated is each candidate in this feed
    _u = item_vecs / np.maximum(item_norm, 1e-6)[:, None]
    _pres = item_emb_present
    set_central = np.zeros(m, dtype=np.float32); set_nn = np.zeros(m, dtype=np.float32); set_cen = np.zeros(m, dtype=np.float32)
    if int(_pres.sum()) >= 3:
        _ps = np.flatnonzero(_pres)
        _S = _u[_ps] @ _u[_ps].T
        np.fill_diagonal(_S, np.nan)
        set_central[_ps] = np.nanmean(_S, axis=1); set_nn[_ps] = np.nanmax(_S, axis=1)
        _c = _u[_ps].mean(axis=0); set_cen[_ps] = (_u[_ps] @ _c) / max(float(np.linalg.norm(_c)), 1e-6)
    put("set_centrality", set_central); put("set_nn_sim", set_nn); put("set_cos_centroid", set_cen)
    put("user_norm_log", math.log1p(user_norm)); put("user_zero", float(user_norm < 1e-6))

    # ---- hist group: similarity between each candidate and every history item ---------
    item_unit = item_vecs / np.maximum(item_norm, 1e-6)[:, None]
    decay = np.exp(-np.arange(h, dtype=np.float32) / 40.0) if h else np.zeros(0, dtype=np.float32)
    if h and hist_emb_present.any():
        hist_norm = np.linalg.norm(hist_vecs, axis=1)
        hist_unit = hist_vecs / np.maximum(hist_norm, 1e-6)[:, None]
        sim = item_unit @ hist_unit.T                      # (M, H)
        sim_valid = sim.copy()
        sim_valid[:, ~hist_emb_present] = -1.0
        sim_valid[~item_emb_present, :] = -1.0
        w = decay * hist_emb_present.astype(np.float32)
        sim_max_all = sim_valid.max(axis=1)
        k3 = max(1, min(3, int(hist_emb_present.sum())))
        sim_top3 = np.sort(sim_valid, axis=1)[:, -k3:].mean(axis=1)
        sim_max_recent = sim_valid[:, :20].max(axis=1)
        sim_decay_mean = (sim * w[None, :]).sum(axis=1) / max(float(w.sum()), 1e-6)
        no_item = ~item_emb_present
        sim_max_all = np.where(no_item, 0.0, sim_max_all); sim_top3 = np.where(no_item, 0.0, sim_top3)
        sim_max_recent = np.where(no_item, 0.0, sim_max_recent); sim_decay_mean = np.where(no_item, 0.0, sim_decay_mean)
        event_sim = []
        for e in range(1, N_EVENT_CODES + 1):
            em = (hist_events == e) & hist_emb_present
            if em.any():
                event_sim.append(np.where(no_item, 0.0, sim_valid[:, em].max(axis=1)).astype(np.float32))
            else:
                event_sim.append(np.zeros(m, dtype=np.float32))
        all_mean = hist_vecs[hist_emb_present].mean(axis=0)
        recent_vecs = hist_vecs[:min(10, h)][hist_emb_present[:min(10, h)]]
        recent_mean = recent_vecs.mean(axis=0) if recent_vecs.size else np.zeros(EMBED_DIM, dtype=np.float32)
        decay_mean_vec = (w[:, None] * hist_vecs).sum(axis=0) / max(float(w.sum()), 1e-6)
        history_coverage = float(hist_emb_present.mean())
    else:
        sim_max_all = sim_top3 = sim_max_recent = sim_decay_mean = np.zeros(m, dtype=np.float32)
        event_sim = [np.zeros(m, dtype=np.float32) for _ in range(N_EVENT_CODES)]
        all_mean = recent_mean = decay_mean_vec = np.zeros(EMBED_DIM, dtype=np.float32)
        history_coverage = 0.0
    def cos_with(vec: np.ndarray) -> np.ndarray:
        return (item_vecs @ vec) / np.maximum(item_norm * float(np.linalg.norm(vec)), 1e-6)
    put("history_item_cosine_all", cos_with(all_mean))
    put("history_item_cosine_recent10", cos_with(recent_mean))
    put("history_item_cosine_decay", cos_with(decay_mean_vec))
    put("hist_sim_max_all", sim_max_all); put("hist_sim_top3", sim_top3)
    put("hist_sim_max_recent20", sim_max_recent); put("hist_sim_decay_mean", sim_decay_mean)
    for e in range(N_EVENT_CODES):
        put(f"hist_sim_max_event_{e + 1}", event_sim[e])

    # ---- hist group: exact matches and category channels -------------------------------
    item_pos: dict[int, list[int]] = defaultdict(list)
    cat_pos: dict[int, list[int]] = defaultdict(list)
    item_event_counts: Counter = Counter()
    for idx, iid in enumerate(hist_item_ids):
        if int(iid) > 0:
            item_pos[int(iid)].append(idx)
            item_event_counts[(int(iid), int(hist_events[idx]))] += 1
    for idx, cat in enumerate(hist_categories):
        if int(cat) > 0:
            cat_pos[int(cat)].append(idx)
    same_item_count = np.asarray([len(item_pos.get(int(i), ())) if int(i) > 0 else 0 for i in item_ids], dtype=np.float32)
    same_item_age = np.asarray([item_pos[int(i)][0] if int(i) in item_pos else h + 1 for i in item_ids], dtype=np.float32)
    # age of the latest occurrence on a log scale; "never seen" is 1.0 for every history length (previously (h+1)/256)
    def _age_norm(age: np.ndarray) -> np.ndarray:
        return np.where(age >= h, 1.0, np.log1p(np.minimum(age, 1024.0)) / HIST_LOG_NORM).astype(np.float32)
    same_cat_count = np.asarray([len(cat_pos.get(int(c), ())) if int(c) > 0 else 0 for c in categories], dtype=np.float32)
    same_cat_age = np.asarray([cat_pos[int(c)][0] if int(c) in cat_pos else h + 1 for c in categories], dtype=np.float32)
    recent10_counts = Counter(int(c) for c in hist_categories[:min(10, h)] if int(c) > 0)
    recent50_counts = Counter(int(c) for c in hist_categories[:min(50, h)] if int(c) > 0)
    same_cat_recent10 = np.asarray([recent10_counts.get(int(c), 0) if int(c) > 0 else 0 for c in categories], dtype=np.float32)
    same_cat_recent50 = np.asarray([recent50_counts.get(int(c), 0) if int(c) > 0 else 0 for c in categories], dtype=np.float32)
    weighted_cat_counts = np.zeros(m, dtype=np.float32)
    if h:
        valid_hist = hist_categories > 0
        cat_decay_all = np.bincount(hist_categories[valid_hist], weights=decay[valid_hist], minlength=CAT_CARDINALITY)
        weighted_cat_counts = cat_decay_all[categories].astype(np.float32)
        weighted_cat_counts[categories == 0] = 0.0
    put("history_len_norm", math.log1p(h) / HIST_LOG_NORM)
    put("history_embedding_coverage", history_coverage)
    put("history_unique_item_count_log", math.log1p(len(item_pos)))
    put("history_unique_category_count_log", math.log1p(len(cat_pos)))
    put("history_same_item_count_log", np.log1p(same_item_count))
    put("history_same_item_last_age_norm", _age_norm(same_item_age))
    put("history_same_category_count_log", np.log1p(same_cat_count))
    put("history_same_category_last_age_norm", _age_norm(same_cat_age))
    put("history_same_category_count_recent10_log", np.log1p(same_cat_recent10))
    put("history_same_category_count_recent50_log", np.log1p(same_cat_recent50))
    put("history_same_category_count_decay", np.log1p(weighted_cat_counts))
    for e in range(1, N_EVENT_CODES + 1):
        put(f"hist_same_item_event_{e}_log",
            np.log1p(np.asarray([item_event_counts.get((int(i), e), 0) if int(i) > 0 else 0 for i in item_ids], dtype=np.float32)))
    for e in range(1, N_EVENT_CAT_CODES + 1):
        if h:
            mask = (hist_categories > 0) & (hist_events == e)
            cd = np.bincount(hist_categories[mask], weights=decay[mask], minlength=CAT_CARDINALITY).astype(np.float32)
            put(f"history_same_category_event_type_{e}_decay", np.log1p(cd[categories]))
        else:
            put(f"history_same_category_event_type_{e}_decay", np.zeros(m, dtype=np.float32))

    # v7 category channels per event source, category share / rank inside the history, history shape
    src_group = np.minimum(hist_sources, N_SOURCE_GROUPS - 1) if h else hist_sources
    for k in range(N_SOURCE_GROUPS):
        if h:
            mk = (hist_categories > 0) & (src_group == k)
            cdk = np.bincount(hist_categories[mk], weights=decay[mk], minlength=CAT_CARDINALITY).astype(np.float32)
            put(f"history_same_category_source_{k}_decay", np.log1p(cdk[categories]))
        else:
            put(f"history_same_category_source_{k}_decay", np.zeros(m, dtype=np.float32))
    if h and (hist_categories > 0).any():
        cat_cnt = np.bincount(hist_categories[hist_categories > 0], minlength=CAT_CARDINALITY).astype(np.float64)
        tot_c = cat_cnt.sum(); p_c = cat_cnt[cat_cnt > 0] / tot_c
        order_rank = np.empty(CAT_CARDINALITY, dtype=np.float64); order_rank[:] = float(len(p_c))
        order_rank[np.argsort(-cat_cnt, kind="mergesort")[:len(p_c)]] = np.arange(len(p_c))
        put("history_category_share", (cat_cnt[categories] / tot_c).astype(np.float32))
        put("history_category_rank_log", np.log1p(order_rank[categories]).astype(np.float32) / math.log(CAT_CARDINALITY))
        put("history_category_entropy", float(-(p_c * np.log(p_c)).sum()))
        put("history_top_category_share", float(p_c.max()))
        put("history_last_category_match", (categories == int(hist_categories[0])).astype(np.float32))
        put("history_last3_category_match", np.isin(categories, hist_categories[:3]).astype(np.float32))
    else:
        for n_ in ("history_category_share", "history_category_rank_log", "history_category_entropy", "history_top_category_share",
                   "history_last_category_match", "history_last3_category_match"):
            put(n_, np.zeros(m, dtype=np.float32))

    # ---- cat group -------------------------------------------------------------------
    category_target_logit, category_target_support = _category_prior_features(categories, category_stats, (int(row.get('feed_id') or 0) % CAT_FOLDS) if loo else None)
    put("category_target_logit", category_target_logit); put("category_target_support", category_target_support)

    # ---- item-level prior from train labels (time-causal for train feeds) ------------------
    if item_stats is not None:
        for name, vals in item_stats.features(item_ids, int(row.get("timestamp") or 0), causal=loo).items():
            put(name, vals)
    else:
        for name in ("item_seen", "item_log_cnt", "item_ctr_logit_all", "item_deep_log_cnt", "item_ctr_logit_deep"):
            put(name, np.zeros(m, dtype=np.float32))
    for name in ITEM_REL_SIGNALS:
        z, r = _feed_rel(feats[name])
        feats[f"{name}_feed_z"] = z
        feats[f"{name}_feed_rank"] = r

    # ---- item popularity in users' histories -------------------------------------------------
    if hist_stats is not None:
        for name, vals in hist_stats.features(item_ids, int(row.get("timestamp") or 0)).items():
            put(name, vals)
        for name, vals in hist_stats.fold_features(item_ids, user_id).items():
            put(name, vals)
    else:
        for name in (*HISTPOP_BASE, *FUTPOP_BASE):
            put(name, np.zeros(m, dtype=np.float32))
    for name in FUTPOP_REL_SIGNALS:
        z, r = _feed_rel(feats[name])
        feats[f"{name}_feed_z"] = z
        feats[f"{name}_feed_rank"] = r
    for name in HISTPOP_REL_SIGNALS:
        z, r = _feed_rel(feats[name])
        feats[f"{name}_feed_z"] = z
        feats[f"{name}_feed_rank"] = r

    # ---- feed-relative companions of the key signals ------------------------------------
    for name in REL_SIGNALS:
        z, r = _feed_rel(feats[name])
        feats[f"{name}_feed_z"] = z
        feats[f"{name}_feed_rank"] = r

    numeric = np.stack([feats[n] for n in NUMERIC_FEATURE_NAMES], axis=1).astype(np.float32, copy=False)
    numeric = np.nan_to_num(numeric, nan=0.0, posinf=0.0, neginf=0.0)

    return pack(numeric)


def _required_columns(with_target: bool, with_pos: bool = False) -> list[str]:
    return BASE_COLUMNS + (["target"] if with_target else []) + (["pos"] if with_pos else [])


def split_has_pos(data_root: Path, split: str) -> bool:
    import pyarrow.parquet as pq
    parts = sorted((data_root / split / "impressions").glob("part-*.parquet"))
    return bool(parts) and "pos" in pq.ParquetFile(parts[0]).schema_arrow.names


def _in_sorted(sorted_ids: np.ndarray, feed_id: int) -> bool:
    i = int(np.searchsorted(sorted_ids, feed_id))
    return i < sorted_ids.size and int(sorted_ids[i]) == int(feed_id)


def fold_ok(feed_id: int, fold_mod: int, fold_keep: tuple[int, ...] | None) -> bool:
    """Deterministic feed-level fold: keep feeds with feed_id % fold_mod in fold_keep."""
    if not fold_mod or fold_keep is None:
        return True
    return int(feed_id) % fold_mod in fold_keep


def compute_last_feed_ids(data_root: Path, split: str) -> tuple[np.ndarray, dict[str, int]]:
    """Sorted feed_ids of every user's NEWEST feed in `split` (ties on timestamp -> larger feed_id).

    The test score is computed only on the last feed of each user, so validation can be restricted the same way.
    Returns (feed_ids, stats) with stats = feeds / users / dropped feeds / max feeds of one user."""
    import pyarrow.parquet as pq
    parts = sorted((Path(data_root) / split / "impressions").glob("part-*.parquet"))
    if not parts:
        raise FileNotFoundError(f"No part-*.parquet under {Path(data_root) / split / 'impressions'}")
    cols = {"user_id": [], "feed_id": [], "timestamp": []}
    for p in parts:
        t = pq.read_table(p, columns=list(cols))
        for c in cols:
            cols[c].append(np.asarray(t.column(c).to_numpy(), dtype=np.int64))
    user, feed, ts = (np.concatenate(cols[c]) for c in ("user_id", "feed_id", "timestamp"))
    order = np.lexsort((feed, ts, user))              # by user, then timestamp, then feed_id
    user_s = user[order]
    is_last = np.ones(user_s.size, dtype=bool)
    is_last[:-1] = user_s[1:] != user_s[:-1]
    last = np.sort(feed[order][is_last])
    _, counts = np.unique(user_s, return_counts=True)
    return last, {"feeds": int(feed.size), "users": int(counts.size), "dropped": int(feed.size - last.size),
                  "max_feeds_per_user": int(counts.max()) if counts.size else 0}


def iter_raw_rows(data_root: Path, split: str, with_target: bool, shuffle_files: bool = False,
                  seed: int = 0, max_feeds: int = 0, worker_id: int = 0, num_workers: int = 1,
                  with_pos: bool = False, fold_mod: int = 0,
                  fold_keep: tuple[int, ...] | None = None,
                  feed_keep_ids: np.ndarray | None = None) -> Iterator[dict[str, Any]]:
    """Stream individual feed rows from Parquet row groups; never collects a whole split."""
    try:
        import pyarrow.parquet as pq
    except ImportError as exc:
        raise ImportError("pyarrow is required; install requirements.txt") from exc

    split_dir = data_root / split
    parts = sorted((split_dir / "impressions").glob("part-*.parquet"))
    if not parts:
        raise FileNotFoundError(f"No part-*.parquet under {split_dir / 'impressions'}")
    file_rng = random.Random(seed)
    tasks: list[tuple[Path, int]] = []
    required = _required_columns(with_target, with_pos)
    for part in parts:
        pf = pq.ParquetFile(part)
        available = set(pf.schema_arrow.names)
        missing = [c for c in required if c not in available]
        if missing:
            raise ValueError(f"{part} missing columns {missing}; top-level Arrow columns: {sorted(available)}")
        for row_group in range(pf.metadata.num_row_groups):
            tasks.append((part, row_group))
    if shuffle_files:
        file_rng.shuffle(tasks)
    tasks = tasks[worker_id::max(1, num_workers)]
    row_rng = random.Random(seed + 104729 * (worker_id + 1))
    n_yielded = 0
    for part, row_group in tasks:
        pf = pq.ParquetFile(part)
        for record_batch in pf.iter_batches(batch_size=256, row_groups=[row_group], columns=required, use_threads=True):
            rows = record_batch.to_pylist()
            if shuffle_files:
                row_rng.shuffle(rows)
            for row in rows:
                if not fold_ok(row["feed_id"], fold_mod, fold_keep):
                    continue
                if feed_keep_ids is not None and not _in_sorted(feed_keep_ids, row["feed_id"]):
                    continue
                if max_feeds and n_yielded >= max_feeds:
                    return
                n_yielded += 1
                yield row


def _shape_key(row: dict[str, Any], history_store=None) -> tuple[int, int]:
    m = len(row.get("item_id") or [])
    raw_h = len(row.get("history__item_id") or [])
    h = (history_store.lookup_length(int(row.get("feed_id") or 0), raw_h)
         if history_store is not None else raw_h)
    return (max(m, int(h * 0.65)), m + h // 4)


def iter_feed_batches(data_root: Path, split: str, embeddings: np.ndarray, with_target: bool,
                      batch_size: int, shuffle: bool, seed: int = 0, max_feeds: int = 0,
                      bucket_size: int = 512, worker_id: int = 0, num_workers: int = 1,
                      category_stats: dict[str, Any] | None = None, with_pos: bool = False,
                      fold_mod: int = 0, fold_keep: tuple[int, ...] | None = None,
                      feed_keep_ids: np.ndarray | None = None,
                      item_stats: "ItemStats | None" = None,
                      hist_stats: "ItemHistStats | None" = None,
                      numeric_cache: Any = None,
                      continuation_store: Any = None, user_history_store: Any = None,
                      history_embedding_resolver: Any = None, future_label_store: Any = None) -> Iterator[list[dict[str, Any]]]:
    # K-fold category prior ONLY for train feeds (their labels are inside the train statistics); val/test use totals.
    loo = split == "train"
    """Batch feed rows by similar shape while shuffling short windows across the raw stream."""
    rows = iter_raw_rows(data_root, split, with_target, shuffle_files=shuffle, seed=seed,
                         max_feeds=max_feeds, worker_id=worker_id, num_workers=num_workers,
                         with_pos=with_pos, fold_mod=fold_mod, fold_keep=fold_keep, feed_keep_ids=feed_keep_ids)
    rng = random.Random(seed + 17)
    buffer: list[dict[str, Any]] = []

    def convert_chunk(chunk: list[dict[str, Any]]) -> Iterator[list[dict[str, Any]]]:
        if shuffle:
            rng.shuffle(chunk)
        chunk.sort(key=lambda row: _shape_key(row, user_history_store))
        batches = [chunk[i:i + batch_size] for i in range(0, len(chunk), batch_size)]
        if shuffle:
            rng.shuffle(batches)
        for batch_rows in batches:
            prepared = [prepare_feed(row, embeddings, with_target, category_stats=category_stats, with_pos=with_pos, loo=loo, item_stats=item_stats, hist_stats=hist_stats,
                                    numeric_cache=numeric_cache, user_history_store=user_history_store,
                                    history_embedding_resolver=history_embedding_resolver)
                        for row in batch_rows]
            prepared = [x for x in prepared if x is not None]
            if prepared and continuation_store is not None:
                for feed in prepared:
                    feed["continuation_targets"] = continuation_store.lookup_feed(
                        int(feed["feed_id"]), len(feed["item_ids"])
                    )
            if prepared and future_label_store is not None:
                # training-only auxiliary labels (event_type / event_source of the positive, recovered from later
                # histories); -1 = no label. They are never model inputs.
                for feed in prepared:
                    feed["aux_event"], feed["aux_source"] = future_label_store.lookup_feed(
                        int(feed["feed_id"]), feed["item_ids"])
            if prepared:
                yield prepared

    for row in rows:
        buffer.append(row)
        if len(buffer) >= bucket_size:
            yield from convert_chunk(buffer)
            buffer = []
    if buffer:
        yield from convert_chunk(buffer)


def collate_feeds(feeds: Sequence[dict[str, Any]]) -> dict[str, torch.Tensor]:
    if not feeds:
        raise ValueError("Cannot collate an empty feed batch")
    batch_size = len(feeds)
    max_m = max(len(f["item_ids"]) for f in feeds)
    max_h = max(1, max(len(f["hist_item_ids"]) for f in feeds))

    item_vecs = np.zeros((batch_size, max_m, EMBED_DIM), dtype=np.float32)
    item_emb_present = np.zeros((batch_size, max_m), dtype=np.bool_)
    categories = np.zeros((batch_size, max_m), dtype=np.int64)
    numeric = np.zeros((batch_size, max_m, NUM_NUMERIC_FEATURES), dtype=np.float32)
    candidate_mask = np.zeros((batch_size, max_m), dtype=np.bool_)
    targets = np.zeros((batch_size, max_m), dtype=np.float32)
    positions = np.full((batch_size, max_m), POS_UNKNOWN, dtype=np.int64)
    user_vecs = np.zeros((batch_size, EMBED_DIM), dtype=np.float32)

    hist_vecs = np.zeros((batch_size, max_h, EMBED_DIM), dtype=np.float32)
    hist_categories = np.zeros((batch_size, max_h), dtype=np.int64)
    hist_events = np.zeros((batch_size, max_h), dtype=np.int64)
    hist_sources = np.zeros((batch_size, max_h), dtype=np.int64)
    hist_extension = np.zeros((batch_size, max_h), dtype=np.int64)
    hist_emb_present = np.zeros((batch_size, max_h), dtype=np.bool_)
    history_mask = np.zeros((batch_size, max_h), dtype=np.bool_)

    has_target = all("target" in f for f in feeds)
    has_pos = all("positions" in f for f in feeds)
    has_continuation_targets = any("continuation_targets" in f for f in feeds)
    continuation_len = max((f["continuation_targets"].shape[1] for f in feeds if "continuation_targets" in f), default=0)
    continuation_targets = (np.zeros((batch_size, max_m, continuation_len), dtype=np.int64)
                            if has_continuation_targets else None)
    has_future_labels = any("aux_event" in f for f in feeds)
    aux_event = np.full((batch_size, max_m), -1, dtype=np.int64) if has_future_labels else None
    aux_source = np.full((batch_size, max_m), -1, dtype=np.int64) if has_future_labels else None
    has_history_event = any("history_event_embeddings" in f for f in feeds)
    history_event_dim = max((f["history_event_embeddings"].shape[1] for f in feeds if "history_event_embeddings" in f), default=0)
    history_event_embeddings = (np.zeros((batch_size, max_m, history_event_dim), dtype=np.float16)
                                if has_history_event else None)
    has_history_source = any("history_source_embeddings" in f for f in feeds)
    history_source_dim = max((f["history_source_embeddings"].shape[1] for f in feeds if "history_source_embeddings" in f), default=0)
    history_source_embeddings = (np.zeros((batch_size, max_m, history_source_dim), dtype=np.float16)
                                 if has_history_source else None)
    has_feed_emb = any("feed_embedding" in f for f in feeds)
    feed_emb_dim = max((f["feed_embedding"].shape[0] for f in feeds if "feed_embedding" in f), default=0)
    feed_embeddings = np.zeros((batch_size, feed_emb_dim), dtype=np.float16) if has_feed_emb else None
    feed_cat_logp = np.zeros((batch_size, 256), dtype=np.float16) if has_feed_emb else None
    has_continuation_embeddings = any("continuation_embeddings" in f for f in feeds)
    continuation_dim = max((f["continuation_embeddings"].shape[1] for f in feeds if "continuation_embeddings" in f), default=0)
    continuation_embeddings = (np.zeros((batch_size, max_m, continuation_dim), dtype=np.float16)
                               if has_continuation_embeddings else None)
    for b, feed in enumerate(feeds):
        m = len(feed["item_ids"])
        h = len(feed["hist_item_ids"])
        item_vecs[b, :m] = feed["item_vecs"]
        if "item_emb_present" in feed:
            item_emb_present[b, :m] = np.asarray(feed["item_emb_present"], dtype=np.bool_)
        categories[b, :m] = feed["categories"]
        numeric[b, :m] = feed["numeric"]
        candidate_mask[b, :m] = True
        if has_target:
            targets[b, :m] = feed["target"]
        if has_pos:
            positions[b, :m] = feed["positions"]
        if has_continuation_targets and "continuation_targets" in feed:
            continuation_targets[b, :m] = feed["continuation_targets"]
        if has_future_labels and "aux_event" in feed:
            aux_event[b, :m] = feed["aux_event"]
            aux_source[b, :m] = feed["aux_source"]
        if has_history_source:
            if "history_source_embeddings" not in feed:
                raise ValueError(f"Mixed batch: feed_id={feed['feed_id']} has no history-source cache vectors")
            zs = np.asarray(feed["history_source_embeddings"], dtype=np.float16)
            if zs.shape != (m, history_source_dim):
                raise ValueError(f"feed_id={feed['feed_id']}: bad history-source cache shape {zs.shape}")
            history_source_embeddings[b, :m] = zs
        if has_feed_emb:
            if "feed_embedding" not in feed:
                raise ValueError(f"Mixed batch: feed_id={feed['feed_id']} has no feed-embedding cache vector")
            fz = np.asarray(feed["feed_embedding"], dtype=np.float16)
            fp = np.asarray(feed["feed_cat_logp"], dtype=np.float16)
            if fz.shape != (feed_emb_dim,) or fp.shape != (256,):
                raise ValueError(f"feed_id={feed['feed_id']}: bad feed-embedding cache shapes {fz.shape}, {fp.shape}")
            feed_embeddings[b], feed_cat_logp[b] = fz, fp
        if has_history_event:
            if "history_event_embeddings" not in feed:
                raise ValueError(f"Mixed batch: feed_id={feed['feed_id']} has no history-event cache vectors")
            z = np.asarray(feed["history_event_embeddings"], dtype=np.float16)
            if z.shape != (m, history_event_dim):
                raise ValueError(f"feed_id={feed['feed_id']}: bad history-event cache shape {z.shape}")
            history_event_embeddings[b, :m] = z
        if has_continuation_embeddings:
            if "continuation_embeddings" not in feed:
                raise ValueError(f"Mixed batch: feed_id={feed['feed_id']} has no continuation cache vectors")
            z = np.asarray(feed["continuation_embeddings"], dtype=np.float16)
            if z.shape != (m, continuation_dim):
                raise ValueError(f"feed_id={feed['feed_id']}: bad continuation cache shape {z.shape}")
            continuation_embeddings[b, :m] = z
        user_vecs[b] = feed["user_vec"]
        if h:
            hist_vecs[b, :h] = feed["hist_vecs"]
            hist_categories[b, :h] = feed["hist_categories"]
            hist_events[b, :h] = feed["hist_events"]
            hist_sources[b, :h] = feed["hist_sources"]
            if "hist_extension" in feed:   # absent => own events (extension_type 0)
                hist_extension[b, :h] = feed["hist_extension"]
            if "hist_emb_present" in feed:
                hist_emb_present[b, :h] = np.asarray(feed["hist_emb_present"], dtype=np.bool_)
            history_mask[b, :h] = True

    out = {
        "item_vecs": torch.from_numpy(item_vecs),
        "item_emb_present": torch.from_numpy(item_emb_present),
        "categories": torch.from_numpy(categories),
        "numeric": torch.from_numpy(numeric),
        "candidate_mask": torch.from_numpy(candidate_mask),
        "user_vecs": torch.from_numpy(user_vecs),
        "hist_vecs": torch.from_numpy(hist_vecs),
        "hist_categories": torch.from_numpy(hist_categories),
        "hist_events": torch.from_numpy(hist_events),
        "hist_sources": torch.from_numpy(hist_sources),
        "hist_extension": torch.from_numpy(hist_extension),
        "hist_emb_present": torch.from_numpy(hist_emb_present),
        "history_mask": torch.from_numpy(history_mask),
    }
    if has_target:
        out["targets"] = torch.from_numpy(targets)
    if has_pos:
        out["positions"] = torch.from_numpy(positions)
    if has_continuation_targets:
        out["continuation_targets"] = torch.from_numpy(continuation_targets.astype(np.int64, copy=False))
    if has_future_labels:
        out["aux_event"] = torch.from_numpy(aux_event)
        out["aux_source"] = torch.from_numpy(aux_source)
    if has_history_event:
        out["history_event_embeddings"] = torch.from_numpy(history_event_embeddings)
    if has_history_source:
        out["history_source_embeddings"] = torch.from_numpy(history_source_embeddings)
    if has_feed_emb:
        out["feed_embeddings"] = torch.from_numpy(feed_embeddings)
        out["feed_cat_logp"] = torch.from_numpy(feed_cat_logp)
    if has_continuation_embeddings:
        out["continuation_embeddings"] = torch.from_numpy(continuation_embeddings)
    return out


def move_batch_to_device(batch: dict[str, torch.Tensor], device: torch.device) -> dict[str, torch.Tensor]:
    return {k: v.to(device=device, non_blocking=True) for k, v in batch.items()}


def count_feeds(data_root: Path, split: str, fold_mod: int = 0, fold_keep: tuple[int, ...] | None = None,
                feed_keep_ids: np.ndarray | None = None) -> int:
    try:
        import pyarrow.parquet as pq
    except ImportError as exc:
        raise ImportError("pyarrow is required; install requirements.txt") from exc
    parts = sorted((data_root / split / "impressions").glob("part-*.parquet"))
    if not parts:
        raise FileNotFoundError(f"No Parquet input files for {split}")
    if (not fold_mod or fold_keep is None) and feed_keep_ids is None:
        return sum(pq.ParquetFile(p).metadata.num_rows for p in parts)
    n = 0
    for p in parts:
        ids = pq.read_table(p, columns=["feed_id"]).column(0).to_numpy()
        ok = np.ones(ids.shape, dtype=bool)
        if fold_mod and fold_keep is not None:
            ok &= np.isin(ids % fold_mod, np.asarray(fold_keep))
        if feed_keep_ids is not None:
            ok &= np.isin(ids, feed_keep_ids)
        n += int(ok.sum())
    return n


class StreamingFeedBatchDataset(IterableDataset):
    """Iterable dataset that prepares mini-batches in worker processes from raw parquet.

    Each worker owns disjoint parquet row groups and opens its own read-only memmap.
    An item is (collated CPU tensors, small per-feed metadata needed for metrics/output).
    """
    def __init__(self, data_root: str | Path, split: str, with_target: bool,
                 batch_size: int, shuffle: bool, seed: int = 0, max_feeds: int = 0,
                 bucket_size: int = 512, category_stats: dict[str, Any] | None = None,
                 with_pos: bool = False, fold_mod: int = 0, fold_keep: tuple[int, ...] | None = None,
                 item_stats: str | None = None, hist_stats: str | None = None,
                 feature_cache: str | None = None, continuation_targets: str | None = None,
                 history_event_cache: str | None = None, continuation_cache: str | None = None,
                 history_source_cache: str | None = None, history_store: str | None = None, future_event_labels: str | None = None,
                 history_max_events: int = 0, feed_keep_ids: np.ndarray | None = None, feed_cache: str | None = None):
        super().__init__()
        self.data_root = Path(data_root)
        self.split = split
        self.with_target = with_target
        self.batch_size = int(batch_size)
        self.shuffle = bool(shuffle)
        self.seed = int(seed)
        self.max_feeds = int(max_feeds)
        self.bucket_size = int(bucket_size)
        self.category_stats = category_stats
        self.with_pos = bool(with_pos)
        self.item_stats = str(item_stats) if item_stats else None
        self.hist_stats = str(hist_stats) if hist_stats else None
        self.feature_cache = str(feature_cache) if feature_cache else None
        self.continuation_targets = str(continuation_targets) if continuation_targets else None
        self.history_event_cache = str(history_event_cache) if history_event_cache else None
        self.continuation_cache = str(continuation_cache) if continuation_cache else None
        self.history_source_cache = str(history_source_cache) if history_source_cache else None
        self.feed_cache = str(feed_cache) if feed_cache else None      # extract_feed_embeddings.py root (expert "feedcat")
        self.history_store = str(history_store) if history_store else None
        self.feed_keep_ids = None if feed_keep_ids is None else np.sort(np.asarray(feed_keep_ids, dtype=np.int64))
        self.history_max_events = int(history_max_events or 0)   # newest N events of the store history (0 = all)
        self.future_event_labels = str(future_event_labels) if future_event_labels else None
        self.fold_mod = int(fold_mod)
        self.fold_keep = None if fold_keep is None else tuple(int(k) for k in fold_keep)

    def __iter__(self):
        info = get_worker_info()
        worker_id = info.id if info is not None else 0
        num_workers = info.num_workers if info is not None else 1
        worker_max = self.max_feeds
        if worker_max and num_workers > 1:
            worker_max = max(0, worker_max // num_workers + (1 if worker_id < (self.max_feeds % num_workers) else 0))
        embeddings, _ = load_embedding_memmap(self.data_root / self.split)
        user_history_store = None
        history_embedding_resolver = None
        if self.history_store:
            from user_history_store import UserHistoryStore, SplitEmbeddingResolver
            user_history_store = UserHistoryStore(self.history_store, self.split, source_data_root=self.data_root,
                                                max_events=self.history_max_events)
            history_embedding_resolver = SplitEmbeddingResolver(self.data_root, self.split, embeddings)
        if self.feature_cache:   # numeric features come from the cache: the big stats files are never touched
            from feature_cache import FeatureCache
            fcache, istats, hstats = FeatureCache(self.feature_cache), None, None
        else:
            fcache = None
            istats = ItemStats(self.item_stats) if self.item_stats else None
            hstats = ItemHistStats(self.hist_stats, self.split) if self.hist_stats else None
        history_event_store = None
        if self.history_event_cache:
            from history_event_cache import HistoryEventEmbeddingStore
            history_event_store = HistoryEventEmbeddingStore(self.history_event_cache, self.split, require_complete=True,
                                                             source_data_root=self.data_root)
        history_source_store = None
        if self.history_source_cache:
            from history_event_cache import HistoryEventEmbeddingStore
            history_source_store = HistoryEventEmbeddingStore(self.history_source_cache, self.split, require_complete=True,
                                                              source_data_root=self.data_root)
        feed_store = None
        if self.feed_cache:
            from history_event_cache import FeedEmbeddingStore
            feed_store = FeedEmbeddingStore(self.feed_cache, self.split, require_complete=True, source_data_root=self.data_root)
        continuation_feature_store = None
        if self.continuation_cache:
            from continuation_cache import ContinuationEmbeddingStore
            continuation_feature_store = ContinuationEmbeddingStore(self.continuation_cache, self.split, require_complete=True,
                                                                     source_data_root=self.data_root)
        continuation_store = None
        if self.continuation_targets and self.split == "train":
            from continuation_targets import ContinuationTargetStore
            continuation_store = ContinuationTargetStore(self.continuation_targets)
        future_label_store = None
        if self.future_event_labels and self.split == "train":
            from future_event_labels import FutureEventLabelStore
            future_label_store = FutureEventLabelStore(self.future_event_labels)
        batches = iter_feed_batches(
            data_root=self.data_root, split=self.split, embeddings=embeddings, with_target=self.with_target,
            batch_size=self.batch_size, shuffle=self.shuffle, seed=self.seed, max_feeds=worker_max,
            bucket_size=max(self.bucket_size, self.batch_size), worker_id=worker_id, num_workers=num_workers,
            category_stats=self.category_stats, with_pos=self.with_pos,
            fold_mod=self.fold_mod, fold_keep=self.fold_keep, feed_keep_ids=self.feed_keep_ids,
            item_stats=istats, hist_stats=hstats,
            numeric_cache=fcache, continuation_store=continuation_store, future_label_store=future_label_store,
            user_history_store=user_history_store, history_embedding_resolver=history_embedding_resolver,
        )
        for feeds in batches:
            metadata = []
            for feed in feeds:
                if history_event_store is not None:
                    feed["history_event_embeddings"] = history_event_store.lookup_feed(
                        int(feed["feed_id"]), len(feed["item_ids"])
                    )
                if history_source_store is not None:
                    feed["history_source_embeddings"] = history_source_store.lookup_feed(
                        int(feed["feed_id"]), len(feed["item_ids"])
                    )
                if feed_store is not None:
                    feed["feed_embedding"], feed["feed_cat_logp"] = feed_store.lookup_feed(int(feed["feed_id"]))
                if continuation_feature_store is not None:
                    feed["continuation_embeddings"] = continuation_feature_store.lookup_feed(
                        int(feed["feed_id"]), len(feed["item_ids"])
                    )
                item = {"feed_id": int(feed["feed_id"]), "item_ids": np.asarray(feed["item_ids"], dtype=np.int32)}
                if self.with_target:
                    item["target"] = np.asarray(feed["target"], dtype=np.int8)
                metadata.append(item)
            yield collate_feeds(feeds), metadata


def identity_collate(item):
    """Picklable no-op collate function for batch items prepared in workers."""
    return item
