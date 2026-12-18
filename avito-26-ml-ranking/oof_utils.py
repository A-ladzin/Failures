"""Torch-free helpers for out-of-fold (OOF) training on train+val (used by train_transformer.py --oof-folds).

* fold assignment of every labelled feed (train and val share ONE assignment, grouped by user by default),
* interleaving of train / val batch streams into a single training stream,
* a streaming parquet writer for per-candidate scores.
"""
from __future__ import annotations

import math
import random
from pathlib import Path
from typing import Callable, Iterator

import numpy as np

_GOLDEN = np.uint64(11400714819323198485)


def fold_of(feed_id: np.ndarray, user_id: np.ndarray, k: int, group: str = "user", salt: int = 0) -> np.ndarray:
    """Fold of every feed. group='feed' -> feed_id % k (same convention as --val-holdout-mod);
    group='user' -> a hash of user_id, so every feed of a user (in train AND val) lands in the same fold.
    Feeds with user_id == 0 (absent id) fall back to feed_id % k instead of forming one giant group."""
    feed = np.asarray(feed_id, dtype=np.int64)
    if group == "feed":
        return (feed % k).astype(np.int64)
    if group != "user":
        raise ValueError(group)
    u = np.asarray(user_id, dtype=np.int64).astype(np.uint64)
    h = ((u + np.uint64(salt)) * _GOLDEN) >> np.uint64(33)
    return np.where(user_id == 0, feed % k, (h % np.uint64(k)).astype(np.int64)).astype(np.int64)


def feed_fold_table(data_root: Path, split: str, k: int, group: str = "user", salt: int = 0) -> tuple[np.ndarray, np.ndarray]:
    """(sorted feed_ids, fold of each feed) of one split; reads only feed_id/user_id from the impression parquets."""
    import pyarrow.parquet as pq
    parts = sorted((Path(data_root) / split / "impressions").glob("part-*.parquet"))
    if not parts:
        raise FileNotFoundError(f"No part-*.parquet under {Path(data_root) / split / 'impressions'}")
    feeds, users = [], []
    for p in parts:
        t = pq.read_table(p, columns=["feed_id", "user_id"])
        feeds.append(np.asarray(t.column("feed_id").to_numpy(), dtype=np.int64))
        users.append(np.asarray(t.column("user_id").to_numpy(), dtype=np.int64))
    feed, user = np.concatenate(feeds), np.concatenate(users)
    order = np.argsort(feed, kind="stable")
    feed, user = feed[order], user[order]
    if feed.size and np.any(feed[1:] == feed[:-1]):
        raise ValueError(f"duplicate feed_id in split {split!r}")
    return feed, fold_of(feed, user, k, group, salt)


def split_ids(feeds: np.ndarray, fold: np.ndarray, held: int) -> tuple[np.ndarray, np.ndarray]:
    """(training ids, held-out ids): both sorted int64 arrays usable as feed_keep_ids."""
    return feeds[fold != held], feeds[fold == held]


def interleave(factories: dict[str, Callable[[], Iterator]], expected: dict[str, int], seed: int) -> Iterator[tuple[str, object]]:
    """Randomly interleave several batch streams, each picked with probability proportional to its remaining expected
    number of batches; a stream that ends early/late is simply dropped/continued. Yields (stream_name, item)."""
    rng = random.Random(seed)
    its = {k: iter(f()) for k, f in factories.items()}
    rem = dict(expected)
    while its:
        keys = list(its)
        k = rng.choices(keys, weights=[max(rem.get(x, 0), 1) for x in keys])[0]
        try:
            item = next(its[k])
        except StopIteration:
            del its[k]
            continue
        rem[k] = rem.get(k, 0) - 1
        yield k, item


def steps_for(n_feeds: int, batch_size: int) -> int:
    return int(math.ceil(n_feeds / max(batch_size, 1)))


class ScoreWriter:
    """Streams per-candidate scores into one parquet file (atomic: written as .tmp, renamed on close())."""
    def __init__(self, path: Path, with_target: bool, with_last: bool = False):
        self.path, self.with_target, self.with_last = Path(path), with_target, with_last
        self.tmp = self.path.with_suffix(self.path.suffix + ".tmp")
        self.writer = None
        self.rows = 0
        self.path.parent.mkdir(parents=True, exist_ok=True)

    def write(self, feed_id: np.ndarray, item_id: np.ndarray, score: np.ndarray,
              target: np.ndarray | None = None, is_last: np.ndarray | None = None) -> None:
        import pyarrow as pa
        import pyarrow.parquet as pq
        cols = {"feed_id": pa.array(np.asarray(feed_id, dtype=np.int32)), "item_id": pa.array(np.asarray(item_id, dtype=np.int32)),
                "score": pa.array(np.asarray(score, dtype=np.float32))}
        if self.with_target:
            cols["target"] = pa.array(np.asarray(target, dtype=np.int8))
        if self.with_last:
            cols["is_last"] = pa.array(np.asarray(is_last, dtype=bool))
        table = pa.table(cols)
        if self.writer is None:
            self.writer = pq.ParquetWriter(self.tmp, table.schema, compression="zstd")
        self.writer.write_table(table)
        self.rows += table.num_rows

    def close(self) -> int:
        if self.writer is None:          # nothing was written: still produce a valid (empty) file
            import pyarrow as pa
            import pyarrow.parquet as pq
            fields = [("feed_id", pa.int32()), ("item_id", pa.int32()), ("score", pa.float32())]
            if self.with_target:
                fields.append(("target", pa.int8()))
            if self.with_last:
                fields.append(("is_last", pa.bool_()))
            self.writer = pq.ParquetWriter(self.tmp, pa.schema(fields), compression="zstd")
        self.writer.close()
        self.tmp.replace(self.path)
        return self.rows
