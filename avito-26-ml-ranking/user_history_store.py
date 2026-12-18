#!/usr/bin/env python3
"""Build and read causal, per-feed expanded user histories.

The source parquet history is newest-first. This builder walks each repeated
user's feeds in timestamp order. A feed always keeps its OWN snapshot; when the
newest suffix of the previous canonical history aligns with it, the snapshot is
extended into the past with older events of the canonical history. It never uses
later feeds to rewrite an earlier feed.

Without per-event timestamps the merge is deliberately conservative: the
latest events of the previous canonical history must be found, in order, in the
new snapshot. Older canonical events are prepended only if the start of the new
snapshot is itself aligned to a canonical event (so they are provably older).

The store contains discrete event fields plus the embedding-table split/index
that produced each event. Runtime readers resolve vectors from the correct
split-specific memmap; an old train index is never interpreted against the val
or test embedding table.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import sqlite3
import time
import zlib
from bisect import bisect_left, bisect_right
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Iterable

import numpy as np

STORE_VERSION = 6
SPLIT_CODES = {"train": 0, "val": 1, "test": 2}
CODE_SPLITS = {v: k for k, v in SPLIT_CODES.items()}
SPLIT_RANK = {"train": 0, "val": 1, "test": 2}


def _source_split_visible_to_target(source_split: str, target_split: str) -> bool:
    """Enforce train -> val -> test visibility; later splits never enrich earlier ones."""
    if source_split not in SPLIT_RANK or target_split not in SPLIT_RANK:
        raise ValueError(f"Unknown split visibility pair: {source_split!r} -> {target_split!r}")
    return SPLIT_RANK[source_split] <= SPLIT_RANK[target_split]
HISTORY_TS_COLUMNS = (
    "history__timestamp", "history__event_timestamp", "history__event_ts",
    "history__ts", "history_timestamp", "history_ts",
)

# 18 bytes/event without timestamps, 26 bytes/event when history timestamps are available (packed, no padding).
# int32 is sufficient for the current <82M-row embedding maps.
EVENT_DTYPE = np.dtype([
    ("item_id", "<i8"),
    ("category", "u1"),
    ("event_type", "u1"),
    ("event_source", "u1"),
    ("embedding_idx", "<i4"),
    ("embedding_split", "u1"),
    # 0 = event of the feed's own snapshot, 1 = older event prepended after an aligned overlap,
    # 2 = older event concatenated from a disjoint earlier snapshot.
    ("extension_type", "u1"),
    # 1 = the event's item was a CANDIDATE of an earlier feed of the same user (strictly earlier feed timestamp,
    # same split visibility as the history itself). Such an event can carry the label of that earlier feed
    # (clicked/contacted after being shown), so it stays in the context but must not be an event_type target.
    ("prior_candidate", "u1"),
])
EVENT_DTYPE_TS = np.dtype(EVENT_DTYPE.descr + [("event_ts", "<i8")])


def _sha256_json(obj: Any) -> str:
    payload = json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def _source_parts(data_root: Path, splits: Iterable[str]) -> dict[str, list[dict[str, Any]]]:
    result: dict[str, list[dict[str, Any]]] = {}
    for split in splits:
        parts = sorted((data_root / split / "impressions").glob("part-*.parquet"))
        if not parts:
            raise FileNotFoundError(f"No parquet parts for {split}: {data_root / split / 'impressions'}")
        result[split] = [
            {"name": p.name, "size_bytes": p.stat().st_size, "mtime_ns": p.stat().st_mtime_ns}
            for p in parts
        ]
    return result


def read_user_history_store_meta(root: str | Path) -> dict[str, Any]:
    path = Path(root).expanduser().resolve() / "meta.json"
    if not path.is_file():
        raise FileNotFoundError(f"User-history store metadata not found: {path}")
    meta = json.loads(path.read_text(encoding="utf-8"))
    if int(meta.get("store_version", -1)) != STORE_VERSION:
        raise ValueError(f"Unsupported user-history store version: {meta.get('store_version')}")
    if not meta.get("complete", False):
        raise RuntimeError(f"User-history store is incomplete: {path}")
    return meta


def _int_list(value: Any, *, default: int = -1) -> np.ndarray:
    if value is None:
        return np.empty(0, dtype=np.int64)
    # Arrow list values are converted from Python lists here; null elements are
    # represented by the invalid sentinel, not by an object array.
    return np.asarray([default if x is None else int(x) for x in value], dtype=np.int64)


def _safe_int(value: Any, default: int = 0) -> int:
    if value is None:
        return default
    try:
        return int(value)
    except (TypeError, ValueError, OverflowError):
        return default


def _detect_history_ts_col(parts_by_split: dict[str, list[Path]]) -> str | None:
    try:
        import pyarrow.parquet as pq
    except ImportError as exc:
        raise ImportError("pyarrow is required to build UserHistoryStore") from exc
    schemas = [set(pq.ParquetFile(p).schema_arrow.names) for ps in parts_by_split.values() for p in ps]
    if not schemas:
        return None
    for name in HISTORY_TS_COLUMNS:
        if all(name in s for s in schemas):
            return name
    partial = [n for n in HISTORY_TS_COLUMNS if any(n in s for s in schemas)]
    if partial:
        print(f"WARNING: partial history timestamp columns {partial}; using conservative overlap merge", flush=True)
    return None


def _make_snapshot(row: dict[str, Any], split_code: int, history_order: str,
                   has_timestamps: bool) -> np.ndarray:
    fields = (
        _int_list(row.get("history__item_id")),
        _int_list(row.get("history__category_id")),
        _int_list(row.get("history__event_type")),
        _int_list(row.get("history__event_source")),
        _int_list(row.get("history__item_id__embedding_idx")),
    )
    lengths = [x.size for x in fields]
    if len(set(lengths)) != 1:
        raise ValueError(f"feed_id={row.get('feed_id')}: history lengths disagree: {lengths}")
    n = lengths[0]
    dtype = EVENT_DTYPE_TS if has_timestamps else EVENT_DTYPE
    out = np.empty(n, dtype=dtype)
    out["item_id"] = fields[0]
    out["category"] = np.clip(fields[1], 0, 255).astype(np.uint8)
    out["event_type"] = np.clip(fields[2], 0, 255).astype(np.uint8)
    out["event_source"] = np.clip(fields[3], 0, 255).astype(np.uint8)
    emb = fields[4]
    emb = np.where((emb >= 0) & (emb <= np.iinfo(np.int32).max), emb, -1)
    out["embedding_idx"] = emb.astype(np.int32)
    out["embedding_split"] = np.uint8(split_code)
    out["extension_type"] = np.uint8(0)
    out["prior_candidate"] = np.uint8(0)
    if has_timestamps:
        raw_ts = row.get("__history_event_timestamps")
        ts = np.full(n, -1, dtype=np.int64) if raw_ts is None else _int_list(raw_ts, default=-1)
        if ts.size != n:
            raise ValueError(f"feed_id={row.get('feed_id')}: history timestamp length {ts.size} != {n}")
        out["event_ts"] = ts
    if history_order == "newest_first":
        out = out[::-1].copy()  # internal representation is always chronological
    return out


def _event_key(event: np.void) -> tuple[int, int]:
    # The continuity audit found item_id + event_type to be the most reliable
    # cross-snapshot identity. Source/category are retained but not required as
    # anchors because source can be coarsened or recoded between exports.
    return int(event["item_id"]), int(event["event_type"])


def _suffix_subsequence_anchor(old: np.ndarray, new: np.ndarray) -> tuple[int, int | None, int, int]:
    """Align the newest suffix of old as a subsequence in new (both chronological).

    Returns (matched, newest_anchor_in_new, oldest_matched_index_in_old, oldest_matched_index_in_new).
    The last two describe where the matched region STARTS in each list: old[i_min] <-> new[j_min].
    """
    if len(old) == 0 or len(new) == 0:
        return 0, None, 0, 0
    j = len(new) - 1
    matched = 0
    anchor: int | None = None
    i_min, j_min = len(old), len(new)
    for i in range(len(old) - 1, -1, -1):
        wanted = _event_key(old[i])
        found = None
        while j >= 0:
            if _event_key(new[j]) == wanted:
                found = j
                break
            j -= 1
        if found is None:
            break
        if anchor is None:
            anchor = found
        matched += 1
        i_min, j_min = i, found
        j = found - 1
    return matched, anchor, i_min, j_min


def _leading_alignment(old: np.ndarray, new: np.ndarray, max_candidates: int = 32) -> int | None:
    """Index i0 in `old` such that new[0] <-> old[i0] and ALL of old[i0:] embeds in `new` in order; else None.

    Used to decide how much of the past `new` is missing. Repeated events (re-views) make the "rightmost" suffix match
    unreliable for this: it can bind old's events to later re-views inside `new` and report that new starts later than it
    really does. Here the alignment is anchored at the first event of `new` and the SMALLEST valid i0 is taken, i.e. the
    maximal embedding: every old event from i0 on is represented in `new`, so old[:i0] are exactly the events not in `new`.
    """
    if len(old) == 0 or len(new) == 0:
        return None
    ok_ = (old["item_id"].astype(np.int64) * 256 + old["event_type"].astype(np.int64)).tolist()
    nk = (new["item_id"].astype(np.int64) * 256 + new["event_type"].astype(np.int64)).tolist()
    cands = [i for i, k in enumerate(ok_) if k == nk[0]][:max_candidates]
    if not cands:
        return None
    pos: dict[int, list[int]] = defaultdict(list)
    for j, k in enumerate(nk):
        pos[k].append(j)
    for i0 in cands:  # ascending: the first valid one is the smallest
        j, good = 0, True
        for i in range(i0 + 1, len(ok_)):
            lst = pos.get(ok_[i])
            if not lst:
                good = False; break
            t = bisect_right(lst, j)
            if t == len(lst):
                good = False; break
            j = lst[t]
        if good:
            return i0
    return None


def _is_disjoint(old: np.ndarray, new: np.ndarray, probe: int = 32, max_shared_frac: float = 0.35) -> bool:
    """True if few of the newest `probe` events of `old` occur in `new` (by item_id).

    Histories contain many repeated items (~30% of events), so a user revisiting items makes some overlap normal; a
    duplicated block, in contrast, would share nearly everything. The threshold is a fraction of the probe window.
    """
    tail = old[-probe:]
    if len(tail) == 0:
        return True
    shared = int(np.isin(tail["item_id"], new["item_id"]).sum())
    return shared <= max_shared_frac * len(tail)


def _lcs_pairs(ol: list[int], nl: list[int]) -> list[tuple[int, int]]:
    """Longest common subsequence of two key lists as (i_old, j_new) pairs, strictly increasing in both (Hunt-Szymanski).

    Unlike a contiguous / suffix match this tolerates events that disappeared from the newer snapshot (deleted ads) and
    events that appeared inside it. Complexity ~ O(r log n), r = number of equal-key pairs.
    """
    pos: dict[int, list[int]] = defaultdict(list)
    for j, k in enumerate(nl):
        pos[k].append(j)
    tails: list[int] = []
    tail_node: list[int] = []
    node_i: list[int] = []
    node_j: list[int] = []
    parent: list[int] = []
    for i, k in enumerate(ol):
        lst = pos.get(k)
        if not lst:
            continue
        for j in reversed(lst):  # descending: one old event is used at most once per chain
            t = bisect_left(tails, j)
            nid = len(node_i)
            node_i.append(i); node_j.append(j); parent.append(tail_node[t - 1] if t > 0 else -1)
            if t == len(tails):
                tails.append(j); tail_node.append(nid)
            else:
                tails[t] = j; tail_node[t] = nid
    out: list[tuple[int, int]] = []
    nid = tail_node[-1] if tail_node else -1
    while nid != -1:
        out.append((node_i[nid], node_j[nid]))
        nid = parent[nid]
    out.reverse()
    return out


def _tolerant_alignment(old: np.ndarray, new: np.ndarray, *, min_overlap: int, min_density: float,
                        min_density_old: float, max_tail_slack: int) -> dict | None:
    """Tolerant alignment of `old` into `new` via LCS. Returns None if they are not the same history window.

    The first matched pairs of an LCS can be chance matches (repeated events cost nothing in an LCS), so the start of the
    overlap is taken at the first window of w consecutive matched pairs that is dense on BOTH sides.
    Accepted when: enough matched events, dense in `new` (insertions are fine, but not scattered) and in `old`
    (deleted events are fine), and the NEWEST old events are present in `new` (old's tail slack is small).
    """
    ol = (old["item_id"].astype(np.int64) * 256 + old["event_type"].astype(np.int64)).tolist()
    nl = (new["item_id"].astype(np.int64) * 256 + new["event_type"].astype(np.int64)).tolist()
    pairs = _lcs_pairs(ol, nl)
    required = max(2, min(int(min_overlap), len(ol)))
    if len(pairs) < required:
        return None
    w = min(8, len(pairs))
    k0 = None
    for k in range(len(pairs) - w + 1):
        dj = pairs[k + w - 1][1] - pairs[k][1] + 1
        di = pairs[k + w - 1][0] - pairs[k][0] + 1
        if w / dj >= 0.5 and w / di >= 0.5:
            k0 = k
            break
    if k0 is None:
        return None
    pairs = pairs[k0:]
    n = len(pairs)
    i_first, j_first = pairs[0]
    i_last, j_last = pairs[-1]
    dens_new = n / float(j_last - j_first + 1)
    dens_old = n / float(i_last - i_first + 1)
    tail_slack = len(ol) - 1 - i_last
    if n < required or dens_new < min_density or dens_old < min_density_old or tail_slack > max_tail_slack:
        return None
    return dict(matched=n, i_first=i_first, j_first=j_first, i_last=i_last, j_last=j_last, dens_new=dens_new, dens_old=dens_old, tail_slack=tail_slack)


def _merge_without_event_timestamps(old: np.ndarray | None, new: np.ndarray,
                                    max_events: int, min_overlap: int,
                                    source_cap: int = 0, min_density: float = 0.6,
                                    max_shared_frac: float = 0.35, min_density_old: float = 0.5,
                                    max_tail_slack: int = 16, max_lead_gap: int = 3) -> tuple[np.ndarray, int, bool]:
    """The NEW snapshot is authoritative; it is only extended into the past with older events of `old`.

    Snapshots of one user are NOT exact slices of one log: between exports events disappear (deleted ads) and appear, so
    suffix/prefix or "all of old embeds in new" tests fail on most real pairs. Alignment is therefore an LCS
    (see _tolerant_alignment). The overlap region and everything newer is taken from `new` unchanged.
    old[:i_first] (old events before the first aligned event) are prepended when the start of `new` is aligned to old,
    i.e. at most `max_lead_gap` new events precede the first aligned one; more unmatched events at the start of `new`
    would make the order against old[:i_first] unprovable, and `new` is then returned as is.
    Repeated events are legitimate: they are never removed, and a re-view inside `new` is just another event.

    Disjoint snapshots (source_cap > 0): the source exports at most `source_cap` newest events per feed. If `new` is full
    (len(new) >= source_cap) it is a window over the newest events only, so everything the user did before it is missing;
    when `old` shares (almost) no items with `new`, all of `old` is older than all of `new` and the result is old + new.
    A non-full `new` would have to contain old's events if they were really earlier, so there no concatenation is done.
    """
    if old is None or len(old) == 0:
        return new[-max_events:].copy(), 0, True
    if len(new) == 0:
        return old[-max_events:].copy(), 0, True
    al = _tolerant_alignment(old, new, min_overlap=min_overlap, min_density=min_density,
                             min_density_old=min_density_old, max_tail_slack=max_tail_slack)
    if al is None:
        if source_cap > 0 and len(new) >= source_cap and _is_disjoint(old, new, max_shared_frac=max_shared_frac):
            old_ext = old.copy()
            old_ext["extension_type"] = 2
            return np.concatenate([old_ext, new])[-max_events:].copy(), 0, True
        return new[-max_events:].copy(), 0, False
    if al["i_first"] > 0 and al["j_first"] <= max_lead_gap:
        head = old[:al["i_first"]].copy()
        head["extension_type"] = np.maximum(head["extension_type"], 1)  # keeps 2 for already concatenated events
        merged = np.concatenate([head, new])
    else:
        merged = new
    return merged[-max_events:].copy(), al["matched"], True


def _normalize_event_timestamp_unit(events: np.ndarray, feed_ts: int) -> np.ndarray:
    """Normalize event timestamps to the unit used by the feed timestamp.

    Avito exports commonly use either Unix seconds or milliseconds. The
    magnitude boundary is sufficient to distinguish these two units for
    modern epoch timestamps and avoids silently discarding every event when
    the two columns differ by exactly 1000x.
    """
    if events.size == 0 or not np.any(events["event_ts"] >= 0) or feed_ts <= 0:
        return events
    valid = events["event_ts"] >= 0
    max_event_ts = int(events["event_ts"][valid].max(initial=0))
    feed_is_ms = abs(int(feed_ts)) >= 100_000_000_000
    event_is_ms = abs(max_event_ts) >= 100_000_000_000
    if feed_is_ms == event_is_ms:
        return events
    normalized = events.copy()
    if feed_is_ms:
        normalized["event_ts"][valid] *= 1000
    else:
        normalized["event_ts"][valid] //= 1000
    return normalized


def _merge_with_event_timestamps(old: np.ndarray | None, new: np.ndarray,
                                 feed_ts: int, max_events: int) -> tuple[np.ndarray, int, bool]:
    # Timestamp-anchored reconstruction is exact when both snapshots carry
    # valid event timestamps. Normalize seconds/ms, then apply the as-of cutoff.
    new = _normalize_event_timestamp_unit(new, feed_ts)
    if old is not None and len(old):
        old = _normalize_event_timestamp_unit(old, feed_ts)
    if old is None or len(old) == 0:
        merged = new[(new["event_ts"] >= 0) & (new["event_ts"] <= feed_ts)]
        return merged[-max_events:].copy(), 0, True
    if len(new) == 0:
        return old[-max_events:].copy(), 0, True
    if np.any(old["event_ts"] < 0) or np.any(new["event_ts"] < 0):
        # Unknown event timestamps fall back to sequence evidence.
        return _merge_without_event_timestamps(old, new, max_events, 8)
    new = new[new["event_ts"] <= feed_ts]
    # Exact duplicate records from overlapping snapshots are collapsed. The
    # timestamp plus item/type/source tuple is intentionally stricter than an
    # item-only key; distinct events with different timestamps remain distinct.
    # On a duplicate the NEW snapshot's copy wins (its embedding index / split code are the current ones).
    def _k(event):
        return (int(event["event_ts"]), int(event["item_id"]), int(event["event_type"]), int(event["event_source"]))
    new_keys = {_k(e) for e in new}
    seen: set[tuple[int, int, int, int]] = set()
    merged_list: list[np.void] = []
    for event in old:
        key = _k(event)
        if key not in new_keys and key not in seen:
            # An old event that is not in the new snapshot is an extension of it (extension_type >= 1).
            ext_event = event.copy()
            ext_event["extension_type"] = max(int(ext_event["extension_type"]), 1)
            seen.add(key); merged_list.append(ext_event)
    for event in new:
        key = _k(event)
        if key not in seen:
            seen.add(key); merged_list.append(event)
    if not merged_list:
        return np.empty(0, dtype=EVENT_DTYPE_TS), 0, True
    merged_list.sort(key=lambda e: int(e["event_ts"]))  # stable for equal timestamps
    return np.asarray(merged_list, dtype=EVENT_DTYPE_TS)[-max_events:].copy(), 0, True


def _load_count_users(data_root: Path, splits: list[str], batch_rows: int) -> tuple[Counter[int], dict[str, list[Path]]]:
    import pyarrow.parquet as pq
    counts: Counter[int] = Counter()
    part_map: dict[str, list[Path]] = {}
    for split in splits:
        parts = sorted((data_root / split / "impressions").glob("part-*.parquet"))
        if not parts:
            raise FileNotFoundError(f"No parquet parts in {data_root / split / 'impressions'}")
        part_map[split] = parts
        for pi, part in enumerate(parts, 1):
            pf = pq.ParquetFile(part)
            if "user_id" not in pf.schema_arrow.names:
                raise ValueError(f"{part} has no user_id")
            for rb in pf.iter_batches(batch_size=batch_rows, columns=["user_id"], use_threads=True):
                arr = rb.column(0).to_numpy(zero_copy_only=False)
                counts.update(int(x) for x in arr if x is not None and int(x) > 0)
            print(f"count users [{split}] {pi}/{len(parts)}: {part.name}", flush=True)
    return counts, part_map


def _payload(events: np.ndarray) -> bytes:
    return zlib.compress(events.tobytes(order="C"), level=1)


def _cand_payload(item_ids: Any) -> bytes:
    arr = np.unique(_int_list(item_ids, default=-1))
    return zlib.compress(arr[arr >= 0].astype("<i8").tobytes(), level=1)


def _cand_unpayload(blob: bytes | None) -> np.ndarray:
    return np.empty(0, dtype=np.int64) if not blob else np.frombuffer(zlib.decompress(blob), dtype="<i8")


def _unpayload(blob: bytes, dtype: np.dtype) -> np.ndarray:
    raw = zlib.decompress(blob)
    if len(raw) % dtype.itemsize:
        raise ValueError("Corrupt compressed event snapshot payload")
    return np.frombuffer(raw, dtype=dtype).copy()


def build_user_history_store(data_root: Path, output: Path, *, splits: list[str],
                             max_events: int = 256, min_overlap: int = 8, source_cap: int = 256,
                             min_density: float = 0.6, max_shared_frac: float = 0.35,
                             min_density_old: float = 0.5, max_tail_slack: int = 16, max_lead_gap: int = 3,
                             anon_feeds: int = 50, batch_rows: int = 2048,
                             history_order: str = "newest_first", overwrite: bool = False) -> dict[str, Any]:
    import pyarrow.parquet as pq
    data_root = data_root.expanduser().resolve()
    output = output.expanduser().resolve()
    if max_events <= 0 or min_overlap < 2:
        raise ValueError("max_events must be >0 and min_overlap must be >=2")
    if history_order not in ("newest_first", "oldest_first"):
        raise ValueError(history_order)
    if output.exists() and not overwrite:
        raise FileExistsError(f"Output already exists: {output}; use --overwrite or a fresh path")
    output.parent.mkdir(parents=True, exist_ok=True)
    build_dir = output.with_name(output.name + ".building")
    if build_dir.exists():
        shutil.rmtree(build_dir)
    build_dir.mkdir(parents=True)
    started = time.time()

    source_sig = _source_parts(data_root, splits)
    parts_by_split = {s: sorted((data_root / s / "impressions").glob("part-*.parquet")) for s in splits}
    history_ts_col = _detect_history_ts_col(parts_by_split)
    has_timestamps = history_ts_col is not None
    dtype = EVENT_DTYPE_TS if has_timestamps else EVENT_DTYPE
    print(f"[1/4] Counting user feeds; history event timestamps={history_ts_col or 'not available'}", flush=True)
    user_counts, part_map = _load_count_users(data_root, splits, batch_rows)
    if anon_feeds > 0:
        eligible = {u for u, n in user_counts.items() if 2 <= n <= anon_feeds}
        skipped = sum(n > anon_feeds for n in user_counts.values())
    else:
        eligible = {u for u, n in user_counts.items() if n >= 2}
        skipped = 0
    print(f"eligible repeated users={len(eligible):,}; skipped placeholder-like users={skipped:,}", flush=True)

    db_path = build_dir / "snapshots.sqlite"
    conn = sqlite3.connect(db_path)
    conn.execute("PRAGMA journal_mode=OFF")
    conn.execute("PRAGMA synchronous=OFF")
    conn.execute("PRAGMA temp_store=FILE")
    conn.execute("PRAGMA cache_size=-65536")  # ~64 MiB
    conn.execute("CREATE TABLE snapshots (user_id INTEGER NOT NULL, ts INTEGER NOT NULL, split_code INTEGER NOT NULL, feed_id INTEGER NOT NULL, payload BLOB NOT NULL, cands BLOB)")
    insert_sql = "INSERT INTO snapshots(user_id,ts,split_code,feed_id,payload,cands) VALUES(?,?,?,?,?,?)"
    print("[2/4] Collecting history snapshots for repeated users...", flush=True)
    batch: list[tuple[int, int, int, int, bytes, bytes]] = []
    n_rows = 0
    for split in splits:
        code = SPLIT_CODES[split]
        for pi, part in enumerate(part_map[split], 1):
            pf = pq.ParquetFile(part)
            names = set(pf.schema_arrow.names)
            required = ["user_id", "feed_id", "timestamp", "history__item_id", "history__category_id",
                        "history__event_type", "history__event_source", "history__item_id__embedding_idx", "item_id"]
            missing = [x for x in required if x not in names]
            if missing:
                raise ValueError(f"{part} missing required columns: {missing}")
            cols = required + ([history_ts_col] if history_ts_col else [])
            for rb in pf.iter_batches(batch_size=batch_rows, columns=cols, use_threads=True):
                rows = rb.to_pylist()
                for row in rows:
                    user_id = _safe_int(row.get("user_id"), -1)
                    if user_id not in eligible:
                        continue
                    feed_id = _safe_int(row.get("feed_id"), -1)
                    if feed_id < 0:
                        raise ValueError(f"Invalid feed_id in {part}: {feed_id}")
                    if history_ts_col:
                        row["__history_event_timestamps"] = row.get(history_ts_col)
                    events = _make_snapshot(row, code, history_order, has_timestamps)
                    ts = _safe_int(row.get("timestamp"), 0)
                    batch.append((user_id, ts, code, feed_id, _payload(events), _cand_payload(row.get("item_id"))))
                    n_rows += 1
                    if len(batch) >= 4096:
                        conn.executemany(insert_sql, batch); conn.commit(); batch.clear()
            print(f"collect [{split}] {pi}/{len(part_map[split])}: {part.name}; stored={n_rows:,}", flush=True)
    if batch:
        conn.executemany(insert_sql, batch); conn.commit(); batch.clear()
    conn.execute("CREATE INDEX idx_user_ts ON snapshots(user_id, ts, split_code, feed_id)")
    conn.commit()

    print("[3/4] Reconstructing causal snapshots and writing memory-mapped store...", flush=True)
    writers = {}
    indexes: dict[str, list[tuple[int, int, int]]] = {s: [] for s in splits}
    event_counts: Counter[str] = Counter()
    feed_counts: Counter[str] = Counter()
    merge_counts: Counter[str] = Counter()
    added_events: Counter[str] = Counter()
    for split in splits:
        split_dir = build_dir / split
        split_dir.mkdir(parents=True, exist_ok=True)
        writers[split] = (split_dir / "events.bin").open("wb", buffering=8 << 20)

    cursor = conn.execute("SELECT user_id,ts,split_code,feed_id,payload,cands FROM snapshots ORDER BY user_id,ts,split_code,feed_id")
    current_user: int | None = None
    user_rows: list[tuple[int, int, int, bytes, bytes]] = []
    prior_flagged: Counter[str] = Counter()

    def flush_user(rows: list[tuple[int, int, int, bytes, bytes]]) -> None:
        if not rows:
            return
        # Each target split has its own causal state. Training histories may
        # only be extended by train snapshots; val may use train+val; test may
        # use train+val+test. This prevents an earlier-timestamp val/test row
        # from changing a training example's features.
        canonical_by_target: dict[str, np.ndarray | None] = {s: None for s in splits}
        # Candidate items of strictly earlier feeds, per target split (same visibility rule as the histories).
        seen_cands: dict[str, set[int]] = {s: set() for s in splits}
        k = 0
        while k < len(rows):
            ts = rows[k][0]
            j = k + 1
            while j < len(rows) and rows[j][0] == ts:
                j += 1
            group = rows[k:j]
            candidates_by_target: dict[str, list[tuple[tuple[int, int, int, int, int], np.ndarray]]] = {
                s: [] for s in splits
            }
            # All feeds at the same timestamp see only state from strictly
            # earlier timestamps. Snapshots in this group update states only
            # after every same-time feed has been written.
            for feed_ts, split_code, feed_id, blob, _cblob in group:
                source_split = CODE_SPLITS[split_code]
                snap = _unpayload(blob, dtype)
                merged_by_target: dict[str, tuple[np.ndarray, int, bool]] = {}
                for target_split in splits:
                    if not _source_split_visible_to_target(source_split, target_split):
                        continue
                    canonical = canonical_by_target[target_split]
                    if ts <= 0:
                        merged, matches, ok = snap[-max_events:].copy(), 0, False
                    elif has_timestamps:
                        merged, matches, ok = _merge_with_event_timestamps(canonical, snap, ts, max_events)
                    elif canonical is None:
                        merged, matches, ok = snap[-max_events:].copy(), 0, True
                    else:
                        merged, matches, ok = _merge_without_event_timestamps(
                            canonical, snap, max_events, min_overlap, source_cap, min_density, max_shared_frac,
                            min_density_old, max_tail_slack, max_lead_gap
                        )
                    merged_by_target[target_split] = (merged, matches, ok)
                    if ts > 0:
                        # Prefer alignment confidence before raw length. If
                        # all snapshots fail alignment, the longest raw
                        # snapshot is the least-worst next anchor.
                        candidates_by_target[target_split].append((
                            (int(ok), matches, len(merged), len(snap), int(feed_id)), merged
                        ))

                # This feed receives the state for its own split, never the
                # more permissive state used by later splits.
                merged, matches, ok = merged_by_target[source_split]
                newest = merged[::-1].copy()
                prior = seen_cands[source_split]
                if ts > 0 and prior and newest.size:
                    newest["prior_candidate"] = np.fromiter(
                        (int(x) in prior for x in newest["item_id"]), dtype=np.uint8, count=newest.size)
                else:
                    newest["prior_candidate"] = 0
                prior_flagged[source_split] += int(newest["prior_candidate"].sum())
                offset = event_counts[source_split]
                if newest.size:
                    writers[source_split].write(newest.tobytes(order="C"))
                indexes[source_split].append((int(feed_id), int(offset), int(newest.size)))
                event_counts[source_split] += int(newest.size)
                feed_counts[source_split] += 1
                if ok and matches > 0:
                    merge_counts[source_split] += 1
                previous = canonical_by_target[source_split]
                if previous is not None and ok and len(merged) > len(previous):
                    added_events[source_split] += len(merged) - len(previous)

            # Advance each split's state only after the timestamp group is
            # complete, so ties cannot leak one another's history.
            if ts > 0:
                for _fts, split_code, _fid, _blob, cblob in group:
                    cands = _cand_unpayload(cblob).tolist()
                    for target_split in splits:
                        if _source_split_visible_to_target(CODE_SPLITS[split_code], target_split):
                            seen_cands[target_split].update(cands)
            for target_split, candidates in candidates_by_target.items():
                if candidates:
                    candidates.sort(key=lambda x: x[0])
                    canonical_by_target[target_split] = candidates[-1][1].copy()
            k = j

    for row in cursor:
        user_id, ts, split_code, feed_id, blob, cblob = row
        if current_user is None:
            current_user = int(user_id)
        if int(user_id) != current_user:
            flush_user(user_rows)
            user_rows.clear()
            current_user = int(user_id)
        user_rows.append((int(ts), int(split_code), int(feed_id), blob, cblob))
    flush_user(user_rows)

    for f in writers.values():
        f.flush(); os.fsync(f.fileno()); f.close()
    conn.close()
    db_path.unlink(missing_ok=True)

    print("[4/4] Finalizing indexes and metadata...", flush=True)
    for split in splits:
        entries = indexes[split]
        if entries:
            arr = np.asarray(entries, dtype=np.uint64)
            fids = arr[:, 0].astype(np.int64)
            offsets = arr[:, 1].astype(np.uint64)
            lengths = arr[:, 2].astype(np.uint32)
            order = np.argsort(fids, kind="stable")
            fids, offsets, lengths = fids[order], offsets[order], lengths[order]
            if fids.size > 1 and np.any(fids[1:] == fids[:-1]):
                duplicate = int(fids[np.flatnonzero(fids[1:] == fids[:-1])[0]])
                raise ValueError(f"Duplicate feed_id={duplicate} in split={split}")
        else:
            fids = np.empty(0, dtype=np.int64)
            offsets = np.empty(0, dtype=np.uint64)
            lengths = np.empty(0, dtype=np.uint32)
        split_dir = build_dir / split
        np.save(split_dir / "feed_ids.npy", fids, allow_pickle=False)
        np.save(split_dir / "offsets.npy", offsets, allow_pickle=False)
        np.save(split_dir / "lengths.npy", lengths, allow_pickle=False)
        (split_dir / "index_meta.json").write_text(json.dumps({
            "num_feeds": int(fids.size), "num_events": int(event_counts[split]),
            "events_bytes": int(event_counts[split] * dtype.itemsize),
        }, indent=2), encoding="utf-8")

    source_fingerprint = _sha256_json(source_sig)
    store_config = {
        "store_version": STORE_VERSION,
        "source_parts": source_sig,
        "history_order": history_order,
        "history_timestamp_column": history_ts_col,
        "max_events": int(max_events),
        "min_overlap": int(min_overlap),
        "source_cap": int(source_cap),
        "min_density": float(min_density),
        "max_shared_frac": float(max_shared_frac),
        "min_density_old": float(min_density_old),
        "max_tail_slack": int(max_tail_slack),
        "max_lead_gap": int(max_lead_gap),
        "anon_feeds_threshold": int(anon_feeds),
        "merge_key": "(item_id,event_type), newest old suffix matched as subsequence; new snapshot kept; tolerant LCS alignment (deletions/insertions allowed, dense start window, tail slack); old[:i_first] prepended if lead gap small; disjoint full snapshots concatenated; extension_type flag 0/1/2",
        "prior_candidate_policy": "event flagged when its item_id was a candidate (item_id list) of a strictly earlier feed of the same user within the split-visible feeds; flag recomputed per feed",
        "same_timestamp_policy": "all feeds in timestamp group use prior canonical; best snapshot is carried forward after group",
        "split_visibility_policy": "train<-train; val<-train+val; test<-train+val+test",
        "embedding_index_policy": "store source split code with each event embedding index",
        "source_fingerprint": source_fingerprint,
    }
    store_id = _sha256_json(store_config)
    meta = {
        **store_config,
        "store_id": store_id,
        "complete": True,
        "splits": {
            s: {"num_feeds": int(feed_counts[s]), "num_events": int(event_counts[s]),
                "merged_feeds": int(merge_counts[s]), "added_events": int(added_events[s]),
                "prior_candidate_events": int(prior_flagged[s]),
                "events_bytes": int(event_counts[s] * dtype.itemsize)}
            for s in splits
        },
        "eligible_repeated_users": int(len(eligible)),
        "skipped_placeholder_like_users": int(skipped),
        "stored_feed_rows": int(n_rows),
        "elapsed_seconds": round(time.time() - started, 2),
    }
    (build_dir / "meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    if output.exists():
        if not overwrite:
            raise FileExistsError(output)
        shutil.rmtree(output)
    build_dir.replace(output)
    print(json.dumps({"store": str(output), "store_id": store_id, "splits": meta["splits"],
                      "elapsed_seconds": meta["elapsed_seconds"]}, indent=2), flush=True)
    return meta


class UserHistoryStore:
    """Read-only per-feed expanded histories, newest-first, backed by memmaps."""
    def __init__(self, root: str | Path, split: str, *, source_data_root: str | Path | None = None,
                 max_events: int | None = None):
        if split not in SPLIT_CODES:
            raise ValueError(f"Unknown split {split!r}")
        # Reader-side view cap: every lookup returns only the newest `max_events` events (None/0 = all stored ones).
        # The store itself is not changed, so one 1024-event store can feed consumers that use 512/500/400.
        self.view_max_events = int(max_events) if max_events else 0
        if self.view_max_events < 0:
            raise ValueError("max_events must be >= 0")
        self.root = Path(root).expanduser().resolve()
        self.split = split
        self.meta = read_user_history_store_meta(self.root)
        if split not in self.meta.get("splits", {}):
            raise ValueError(f"Split {split!r} is not present in UserHistoryStore {self.root}")
        if source_data_root is not None:
            source = _source_parts(Path(source_data_root).expanduser().resolve(), [split])[split]
            expected = self.meta.get("source_parts", {}).get(split)
            if expected != source:
                raise ValueError(
                    f"Source parquet parts for {split} differ from UserHistoryStore. "
                    "Rebuild the store from the current data files."
                )
        self.split_dir = self.root / split
        self.feed_ids = np.load(self.split_dir / "feed_ids.npy", mmap_mode="r")
        self.offsets = np.load(self.split_dir / "offsets.npy", mmap_mode="r")
        self.lengths = np.load(self.split_dir / "lengths.npy", mmap_mode="r")
        info = json.loads((self.split_dir / "index_meta.json").read_text(encoding="utf-8"))
        if not (len(self.feed_ids) == len(self.offsets) == len(self.lengths) == int(info["num_feeds"])):
            raise ValueError("UserHistoryStore index lengths disagree with metadata")
        if len(self.feed_ids) > 1 and np.any(self.feed_ids[1:] <= self.feed_ids[:-1]):
            raise ValueError("UserHistoryStore feed_ids must be strictly increasing")
        self.num_events = int(info["num_events"])
        self.dtype = EVENT_DTYPE_TS if self.meta.get("history_timestamp_column") else EVENT_DTYPE
        expected_bytes = self.num_events * self.dtype.itemsize
        events_path = self.split_dir / "events.bin"
        if events_path.stat().st_size != expected_bytes:
            raise ValueError(f"UserHistoryStore events.bin size mismatch: {events_path.stat().st_size} != {expected_bytes}")
        self.events = (np.memmap(events_path, dtype=self.dtype, mode="r", shape=(self.num_events,))
                       if self.num_events else np.empty(0, dtype=self.dtype))

    @property
    def store_id(self) -> str:
        return str(self.meta["store_id"])

    def _position(self, feed_id: int) -> int:
        pos = int(np.searchsorted(self.feed_ids, np.int64(feed_id)))
        if pos >= len(self.feed_ids) or int(self.feed_ids[pos]) != int(feed_id):
            return -1
        return pos

    def lookup_feed(self, feed_id: int) -> np.ndarray | None:
        pos = self._position(feed_id)
        if pos < 0:
            return None
        start = int(self.offsets[pos]); length = int(self.lengths[pos])
        if self.view_max_events:
            length = min(length, self.view_max_events)      # events are newest-first: keep the head
        return self.events[start:start + length]

    def lookup_length(self, feed_id: int, fallback: int = 0) -> int:
        pos = self._position(feed_id)
        if pos < 0:
            return int(fallback)
        length = int(self.lengths[pos])
        return min(length, self.view_max_events) if self.view_max_events else length

    def lookup_lengths(self, feed_ids: np.ndarray, fallback: np.ndarray | None = None) -> np.ndarray:
        ids = np.asarray(feed_ids, dtype=np.int64)
        out = np.zeros(ids.shape, dtype=np.int64) if fallback is None else np.asarray(fallback, dtype=np.int64).copy()
        if out.shape != ids.shape:
            raise ValueError("fallback history lengths must match feed_ids shape")
        if self.feed_ids.size == 0 or ids.size == 0:
            return out
        pos = np.searchsorted(self.feed_ids, ids)
        valid = pos < self.feed_ids.size
        valid &= self.feed_ids[np.minimum(pos, self.feed_ids.size - 1)] == ids
        out[valid] = self.lengths[pos[valid]]
        if self.view_max_events:
            out[valid] = np.minimum(out[valid], self.view_max_events)
        return out


class SplitEmbeddingResolver:
    """Resolve stored event embedding indexes against their original split maps."""
    def __init__(self, data_root: str | Path, current_split: str, current_embeddings: np.ndarray):
        if current_split not in SPLIT_CODES:
            raise ValueError(current_split)
        self.data_root = Path(data_root).expanduser().resolve()
        self.current_split = current_split
        self.tables: dict[str, np.ndarray] = {current_split: current_embeddings}

    def _table(self, split: str) -> np.ndarray:
        if split not in self.tables:
            from ranking_data import load_embedding_memmap
            matrix, _ = load_embedding_memmap(self.data_root / split)
            self.tables[split] = matrix
        return self.tables[split]

    def lookup(self, indices: np.ndarray, split_codes: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Resolve flat or batched indices; return vectors with shape ``indices.shape + (128,)``."""
        indices = np.asarray(indices, dtype=np.int64)
        split_codes = np.asarray(split_codes, dtype=np.int64)
        if indices.shape != split_codes.shape:
            raise ValueError("embedding indices and source split codes must have equal shape")
        from ranking_data import EMBED_DIM
        original_shape = indices.shape
        flat_indices = indices.reshape(-1)
        flat_codes = split_codes.reshape(-1)
        vectors = np.zeros((flat_indices.size, EMBED_DIM), dtype=np.float32)
        present = np.zeros(flat_indices.size, dtype=np.bool_)
        for code in np.unique(flat_codes[flat_indices >= 0]):
            if int(code) not in CODE_SPLITS:
                raise ValueError(f"Unknown embedding source split code {int(code)}")
            split = CODE_SPLITS[int(code)]
            mask = (flat_indices >= 0) & (flat_codes == int(code))
            if not mask.any():
                continue
            table = self._table(split)
            idx = flat_indices[mask]
            bad = idx >= table.shape[0]
            if bad.any():
                raise IndexError(
                    f"Stored history embedding index {int(idx[np.flatnonzero(bad)[0]])} "
                    f"outside {split} embedding table of size {table.shape[0]}"
                )
            vectors[mask] = np.asarray(table[idx], dtype=np.float32)
            present[mask] = True
        return vectors.reshape(*original_shape, EMBED_DIM), present.reshape(original_shape)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--splits", nargs="+", choices=("train", "val", "test"), default=["train", "val", "test"])
    p.add_argument("--max-events", type=int, default=256,
                   help="per-feed maximum; keep <=256 for the current ranker and history-event checkpoint")
    p.add_argument("--min-overlap", type=int, default=8,
                   help="minimum recent (item_id,event_type) suffix events needed to align snapshots")
    p.add_argument("--source-cap", type=int, default=256,
                   help="max events per feed in the source parquet; a FULL snapshot that shares no items with the previous canonical history "
                        "is appended after it (old + new). 0 disables. Only matters when --max-events > --source-cap")
    p.add_argument("--min-density", type=float, default=0.6,
                   help="alignment must be dense: matched / span of the matched region in the new snapshot (guards against chance matches "
                        "with repeated events)")
    p.add_argument("--max-shared-frac", type=float, default=0.35,
                   help="disjoint test: max share of old's newest 32 events whose item_id also occurs in the new snapshot")
    p.add_argument("--min-density-old", type=float, default=0.5,
                   help="alignment must be dense in the OLD snapshot too (deleted events are allowed)")
    p.add_argument("--max-tail-slack", type=int, default=16,
                   help="max number of the newest OLD events that may be absent from NEW (deleted) at the end of the alignment")
    p.add_argument("--max-lead-gap", type=int, default=3,
                   help="max unmatched NEW events before the first aligned one for old[:i_first] to be prepended")
    p.add_argument("--anon-feeds", type=int, default=50,
                   help="users with >N feeds are treated as anonymous placeholders; 0 disables this filter")
    p.add_argument("--batch-rows", type=int, default=2048)
    p.add_argument("--history-order", choices=("newest_first", "oldest_first"), default="newest_first")
    p.add_argument("--overwrite", action="store_true")
    a = p.parse_args()
    # if a.max_events > 256:
    #     p.error("--max-events must be <=256 for the supplied ranker and history-event checkpoint")
    build_user_history_store(a.data, a.output, splits=list(a.splits), max_events=a.max_events,
                             min_overlap=a.min_overlap, source_cap=a.source_cap, min_density=a.min_density,
                             max_shared_frac=a.max_shared_frac, min_density_old=a.min_density_old,
                             max_tail_slack=a.max_tail_slack, max_lead_gap=a.max_lead_gap, anon_feeds=a.anon_feeds,
                             batch_rows=a.batch_rows, history_order=a.history_order, overwrite=a.overwrite)


if __name__ == "__main__":
    main()
