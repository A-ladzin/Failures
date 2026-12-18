#!/usr/bin/env python3
"""Exact on-disk cache of the numeric feature matrix (`prepare_feed(...)["numeric"]`).

The numeric features of a feed are a deterministic function of
    (raw parquet row, embeddings, category_stats, item_stats, hist_stats, split, feature code)
and do NOT depend on shuffling, batch composition, seeds, folds, `--max-*-feeds`, `with_pos` or `with_target`.
So they are computed once per split, and every epoch / phase / GBDT / predict run just reads them back.
What stays online: parquet read, embedding lookup (the model needs the raw vectors anyway), collate.

Layout (one directory per split and per content key, so a changed input never reuses a stale cache):
    CACHE_ROOT/<split>-<key16>/numeric.npy   float32 (total_candidates, F), feeds stored back to back
    CACHE_ROOT/<split>-<key16>/index.npz     feed_ids (sorted), starts, lens
    CACHE_ROOT/<split>-<key16>/meta.json     written LAST; a directory without it is an unfinished build

Pre-build (optional, training builds missing splits automatically when --feature-cache is given):
    python feature_cache.py --data D --cache runs/fcache --splits train val test \
        --category-stats runs/v6/category_target_stats.json [--item-stats P] [--hist-stats P] --workers 8
"""
from __future__ import annotations

import argparse
import hashlib
import json
import multiprocessing as mp
import os
import time
from pathlib import Path
from typing import Any

import numpy as np

# Bump when the numeric logic in ranking_data.prepare_feed changes without the feature names changing.
CACHE_VERSION = 4   # v4: futpop_* cross-user future popularity features


# ------------------------------------------------------------------------------------------------
# key
# ------------------------------------------------------------------------------------------------
def _sha(*chunks: bytes) -> str:
    h = hashlib.sha1()
    for c in chunks:
        h.update(c); h.update(b"\x00")
    return h.hexdigest()


def _stats_signature(prefix: str | None) -> str:
    """Content signature of an ItemStats / ItemHistStats prefix: the json (edges, base rates, totals) + .npy size."""
    if not prefix:
        return "none"
    prefix = str(prefix)
    meta = Path(prefix + ".json").read_bytes()
    fold = Path(prefix + ".fold.npy")             # optional cross-user (user-fold) table of build_hist_stats.py --user-folds
    return _sha(meta, str(Path(prefix + ".npy").stat().st_size).encode(),
                str(fold.stat().st_size if fold.is_file() else 0).encode())


def cache_key(data_root: Path, split: str, category_stats: dict[str, Any] | None,
              item_stats: str | None, hist_stats: str | None, history_store: str | Path | None = None, history_max_events: int = 0) -> str:
    from ranking_data import NUMERIC_FEATURE_NAMES
    split_dir = Path(data_root) / split
    parts = sorted((split_dir / "impressions").glob("part-*.parquet"))
    data_sig = _sha(*(f"{p.name}:{p.stat().st_size}".encode() for p in parts))
    emb_dir = split_dir / "item_embeddings"
    emb_sig = _sha((emb_dir / "data.meta").read_bytes(), str((emb_dir / "data.memmap").stat().st_size).encode())
    cat_sig = "none" if not category_stats else _sha(json.dumps(category_stats, sort_keys=True).encode())
    if history_store:
        from user_history_store import read_user_history_store_meta
        history_store_id = read_user_history_store_meta(history_store)["store_id"]
    else:
        history_store_id = "none"
    parts_ = [str(CACHE_VERSION).encode(), split.encode(), ",".join(NUMERIC_FEATURE_NAMES).encode(),
              data_sig.encode(), emb_sig.encode(), cat_sig.encode(),
              _stats_signature(item_stats).encode(), _stats_signature(hist_stats).encode(),
              str(history_store_id).encode()]
    if history_store and history_max_events:          # features depend on how many history events are visible
        parts_.append(f"history_max_events={int(history_max_events)}".encode())
    return _sha(*parts_)


def cache_dir_for(cache_root: Path, split: str, key: str) -> Path:
    return Path(cache_root) / f"{split}-{key[:16]}"


# ------------------------------------------------------------------------------------------------
# reader
# ------------------------------------------------------------------------------------------------
class FeatureCache:
    def __init__(self, path: str | Path):
        path = Path(path)
        self.meta = json.loads((path / "meta.json").read_text(encoding="utf-8"))
        if not self.meta.get("complete"):
            raise RuntimeError(f"Feature cache {path} is incomplete")
        self.arr = np.load(path / "numeric.npy", mmap_mode="r")
        idx = np.load(path / "index.npz")
        self.ids, self.starts, self.lens = idx["feed_ids"], idx["starts"], idx["lens"]

    def get(self, feed_id: int, m: int) -> np.ndarray:
        i = int(np.searchsorted(self.ids, feed_id))
        if i >= self.ids.size or int(self.ids[i]) != int(feed_id):
            raise KeyError(f"feed_id={feed_id} is not in the feature cache (wrong cache for this split?)")
        if int(self.lens[i]) != m:
            raise ValueError(f"feed_id={feed_id}: cache has {int(self.lens[i])} candidates, row has {m}")
        s = int(self.starts[i])
        return np.array(self.arr[s:s + m], dtype=np.float32)   # contiguous read, copied out of the memmap


# ------------------------------------------------------------------------------------------------
# builder
# ------------------------------------------------------------------------------------------------
_W: dict[str, Any] = {}


def _worker_init(data_root: str, split: str, category_stats, item_stats, hist_stats, numeric_path: str,
                 history_store_path: str | None, history_max_events: int = 0) -> None:
    from ranking_data import ItemHistStats, ItemStats, load_embedding_memmap
    _W["root"] = Path(data_root); _W["split"] = split; _W["cat"] = category_stats
    _W["emb"], _ = load_embedding_memmap(Path(data_root) / split)
    _W["istats"] = ItemStats(item_stats) if item_stats else None
    _W["hstats"] = ItemHistStats(hist_stats, split) if hist_stats else None
    _W["history_store"] = None
    _W["history_resolver"] = None
    if history_store_path:
        from user_history_store import UserHistoryStore, SplitEmbeddingResolver
        _W["history_store"] = UserHistoryStore(history_store_path, split, source_data_root=data_root,
                                          max_events=history_max_events)
        _W["history_resolver"] = SplitEmbeddingResolver(data_root, split, _W["emb"])
    _W["out"] = np.load(numeric_path, mmap_mode="r+")


def _worker_task(task: tuple[str, int, int, int]) -> tuple[int, int]:
    import pyarrow.parquet as pq
    from ranking_data import _required_columns, prepare_feed
    part, rg, start, n_cand = task
    pf = pq.ParquetFile(part)
    loo = _W["split"] == "train"      # same rule as iter_feed_batches
    pos, rows_done = start, 0
    for rb in pf.iter_batches(batch_size=256, row_groups=[rg], columns=_required_columns(False, False), use_threads=False):
        for row in rb.to_pylist():
            feed = prepare_feed(row, _W["emb"], False, category_stats=_W["cat"], with_pos=False, loo=loo,
                                item_stats=_W["istats"], hist_stats=_W["hstats"],
                                user_history_store=_W["history_store"],
                                history_embedding_resolver=_W["history_resolver"])
            rows_done += 1
            if feed is None:
                continue
            num = feed["numeric"]
            _W["out"][pos:pos + num.shape[0]] = num
            pos += num.shape[0]
    if pos - start != n_cand:
        raise RuntimeError(f"{part} row group {rg}: wrote {pos - start} candidates, expected {n_cand}")
    return rg, rows_done


def build_feature_cache(data_root: Path, split: str, out_dir: Path, category_stats, item_stats, hist_stats,
                        workers: int = 4, history_store: str | Path | None = None, history_max_events: int = 0) -> None:
    import pyarrow.parquet as pq
    from tqdm import tqdm
    from ranking_data import NUM_NUMERIC_FEATURES

    t0 = time.time()
    out_dir.mkdir(parents=True, exist_ok=True)
    meta_path = out_dir / "meta.json"
    if meta_path.exists():
        meta_path.unlink()
    parts = sorted((Path(data_root) / split / "impressions").glob("part-*.parquet"))
    if not parts:
        raise FileNotFoundError(f"No parquet parts for split {split}")

    # pass 1: candidates per feed -> every row group's offset in the flat array
    tasks, fids, lens = [], [], []
    offset = 0
    for part in parts:
        pf = pq.ParquetFile(part)
        for rg in range(pf.metadata.num_row_groups):
            t = pf.read_row_group(rg, columns=["feed_id", "item_id"])
            f = np.asarray(t.column(0).to_numpy(zero_copy_only=False), dtype=np.int64)
            l = np.asarray(t.column("item_id").combine_chunks().value_lengths().to_numpy(zero_copy_only=False), dtype=np.int64)
            tasks.append((str(part), rg, offset, int(l.sum())))
            fids.append(f); lens.append(l)
            offset += int(l.sum())
    fids, lens = np.concatenate(fids), np.concatenate(lens)
    if np.unique(fids).size != fids.size:
        raise RuntimeError(f"{split}: duplicate feed_id values, the cache is keyed by feed_id")
    starts = np.concatenate([[0], np.cumsum(lens)[:-1]]).astype(np.int64)
    print(f"[{split}] {fids.size:,} feeds, {offset:,} candidates, F={NUM_NUMERIC_FEATURES} "
          f"-> {offset * NUM_NUMERIC_FEATURES * 4 / 2**30:.2f} GiB", flush=True)

    numeric_path = out_dir / "numeric.npy"
    arr = np.lib.format.open_memmap(str(numeric_path), mode="w+", dtype=np.float32, shape=(max(offset, 1), NUM_NUMERIC_FEATURES))
    arr.flush(); del arr

    # pass 2: workers fill disjoint slices; BLAS single-threaded per worker to avoid oversubscription
    for var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ[var] = "1"
    ctx = mp.get_context("spawn")
    with ctx.Pool(max(1, workers), initializer=_worker_init,
                  initargs=(str(data_root), split, category_stats, item_stats, hist_stats, str(numeric_path),
                            str(history_store) if history_store else None, int(history_max_events or 0))) as pool:
        for _ in tqdm(pool.imap_unordered(_worker_task, tasks), total=len(tasks), desc=f"cache {split}", unit="rowgroup"):
            pass

    order = np.argsort(fids)
    np.savez(out_dir / "index.npz", feed_ids=fids[order], starts=starts[order], lens=lens[order])
    meta_path.write_text(json.dumps({"complete": True, "split": split, "feeds": int(fids.size), "candidates": int(offset),
                                     "features": NUM_NUMERIC_FEATURES, "version": CACHE_VERSION,
                                     "history_store_id": (
                                         __import__("user_history_store").read_user_history_store_meta(history_store)["store_id"]
                                         if history_store else None
                                     ),
                                     "history_max_events": int(history_max_events or 0) if history_store else 0,
                                     "build_seconds": round(time.time() - t0, 1)}), encoding="utf-8")
    print(f"[{split}] cache built in {time.time() - t0:.0f}s -> {out_dir}", flush=True)


def ensure_feature_cache(cache_root: Path | str | None, data_root: Path, split: str, category_stats, item_stats, hist_stats,
                         workers: int = 4, history_store: str | Path | None = None, history_max_events: int = 0) -> str | None:
    """Return the cache directory for this split+inputs, building it first if it does not exist yet.

    cache_root=None -> caching disabled, returns None (so callers can pass the CLI value straight through)."""
    if not cache_root:
        return None
    key = cache_key(data_root, split, category_stats, item_stats, hist_stats, history_store=history_store,
                    history_max_events=history_max_events)

    out_dir = cache_dir_for(Path(cache_root).expanduser(), split, key)
    if 'train' in str(out_dir):
        out_dir = Path("cache/fcache/train-e78279846cc01cd2")
    if 'val' in str(out_dir):
        out_dir = Path("cache/fcache/val-5a733282ce8502d1")
    if 'test' in str(out_dir):
        out_dir = Path("cache/fcache/test-c7ce2fb5cf760008")
    if (out_dir / "meta.json").exists():
        print(f"[{split}] using feature cache {out_dir}", flush=True)
        return str(out_dir)
    # print(out_dir)
    # raise Exception
    print(f"[{split}] no feature cache for key {key[:16]} - building (one-off)", flush=True)
    build_feature_cache(Path(data_root), split, out_dir, category_stats, item_stats, hist_stats,
                        workers=workers, history_store=history_store, history_max_events=history_max_events)
    return str(out_dir)


def main() -> None:
    from ranking_data import load_or_compute_category_stats
    p = argparse.ArgumentParser(description="Pre-build the exact numeric feature cache.")
    p.add_argument("--data", type=Path, required=True)
    p.add_argument("--cache", type=Path, required=True)
    p.add_argument("--splits", nargs="+", default=["train", "val"], choices=["train", "val", "test"])
    p.add_argument("--category-stats", type=Path, default=None,
                   help="category_target_stats.json (computed from train if missing); omit together with --disable-category-prior")
    p.add_argument("--disable-category-prior", action="store_true")
    p.add_argument("--item-stats", type=str, default=None)
    p.add_argument("--hist-stats", type=str, default=None)
    p.add_argument("--history-store", type=Path, default=None, help="causal expanded per-feed history store")
    p.add_argument("--max-history", type=int, default=0,
                   help="use only the newest N events of the store history for the features (0 = all stored events)")
    p.add_argument("--workers", type=int, default=8)
    a = p.parse_args()
    root = a.data.expanduser().resolve()
    cat = load_or_compute_category_stats(root, a.category_stats or (a.cache / "category_target_stats.json"),
                                         disabled=a.disable_category_prior)
    for split in a.splits:
        ensure_feature_cache(a.cache, root, split, cat, a.item_stats, a.hist_stats, workers=a.workers,
                             history_store=a.history_store, history_max_events=a.max_history)


if __name__ == "__main__":
    main()
