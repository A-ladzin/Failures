from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from user_history_store import (
    EVENT_DTYPE,
    EVENT_DTYPE_TS,
    STORE_VERSION,
    _source_split_visible_to_target,
    SplitEmbeddingResolver,
    UserHistoryStore,
    _merge_with_event_timestamps,
    _merge_without_event_timestamps,
)
from ranking_data import EMBED_DIM, NUMERIC_FEATURE_NAMES, prepare_feed


def _events(items, *, types=None, timestamps=None, split=0, emb_start=0):
    n = len(items)
    dtype = EVENT_DTYPE_TS if timestamps is not None else EVENT_DTYPE
    out = np.zeros(n, dtype=dtype)
    out["item_id"] = np.asarray(items, dtype=np.int64)
    out["category"] = 2
    out["event_type"] = np.asarray(types if types is not None else [1] * n, dtype=np.uint8)
    out["event_source"] = 3
    out["embedding_idx"] = np.arange(emb_start, emb_start + n, dtype=np.int32)
    out["embedding_split"] = split
    if timestamps is not None:
        out["event_ts"] = np.asarray(timestamps, dtype=np.int64)
    return out


def test_merge_without_timestamps_keeps_new_snapshot_and_extends_into_the_past():
    # new snapshot is a shifted window: it lost the oldest events 1..4 and gained 11, 12.
    old = _events(list(range(1, 11)))
    new = _events(list(range(5, 11)) + [11, 12])
    merged, matches, ok = _merge_without_event_timestamps(old, new, 256, 6)
    assert ok and matches == 6
    assert merged["item_id"].tolist() == list(range(1, 13))
    # the part that exists in `new` comes from `new` (its embedding indices), the older part from `old`
    assert merged["embedding_idx"][:4].tolist() == old["embedding_idx"][:4].tolist()
    assert merged["embedding_idx"][4:].tolist() == new["embedding_idx"].tolist()

    # new covers all of old and more: nothing to add, new is returned as is.
    new = _events(list(range(1, 11)) + [11, 12])
    merged, matches, ok = _merge_without_event_timestamps(old, new, 256, 8)
    assert ok and matches == 10
    assert merged["item_id"].tolist() == list(range(1, 13))

    # 99 is interleaved among old events: the NEW snapshot keeps it (and its order).
    interleaved = _events(list(range(1, 10)) + [99, 10, 11])
    merged, matches, ok = _merge_without_event_timestamps(old, interleaved, 256, 8)
    assert ok and matches == 10
    assert merged["item_id"].tolist() == list(range(1, 10)) + [99, 10, 11]


def test_merge_marks_extension_type():
    # aligned extension: old[:4] prepended -> 1, own snapshot events -> 0
    old = _events(list(range(1, 11)))
    new = _events(list(range(5, 11)) + [11, 12])
    merged, _, ok = _merge_without_event_timestamps(old, new, 256, 6)
    assert ok and merged["extension_type"].tolist() == [1] * 4 + [0] * 8
    # a second extension keeps the already concatenated block at 2 and the aligned one at 1
    old2 = _events([1, 2, 3, 4, 5])
    old2["extension_type"] = [2, 2, 1, 0, 0]
    new2 = _events([4, 5, 6, 7, 8, 9, 10, 11, 12])
    merged, _, ok = _merge_without_event_timestamps(old2, new2, 256, 2)
    assert ok and merged["item_id"].tolist() == list(range(1, 13))
    assert merged["extension_type"].tolist() == [2, 2, 1] + [0] * 9
    # disjoint concat -> every old event is 2
    merged, _, ok = _merge_without_event_timestamps(_events([1, 2, 3, 4, 5]), _events([11, 12, 13, 14]), 512, 8, source_cap=4)
    assert ok and merged["extension_type"].tolist() == [2] * 5 + [0] * 4
    # new covers old: nothing is flagged
    merged, _, _ = _merge_without_event_timestamps(old, _events(list(range(1, 13))), 256, 8)
    assert merged["extension_type"].tolist() == [0] * 12


def test_merge_without_timestamps_does_not_duplicate_when_new_starts_with_unmatched_events():
    # new starts with 5 events (> max_lead_gap=3) that old never saw: order vs old[:i_first] is unprovable -> new as is.
    old = _events(list(range(1, 11)))
    new = _events([77, 78, 79, 80, 81] + list(range(5, 11)) + [11])
    merged, matches, ok = _merge_without_event_timestamps(old, new, 256, 6)
    assert ok
    assert merged["item_id"].tolist() == [77, 78, 79, 80, 81, 5, 6, 7, 8, 9, 10, 11]
    # a couple of unmatched events at the very start are tolerated (noise), old[:4] is still prepended
    new = _events([77, 78] + list(range(5, 11)) + [11])
    merged, _, ok = _merge_without_event_timestamps(old, new, 256, 6)
    assert ok and merged["item_id"].tolist() == [1, 2, 3, 4, 77, 78, 5, 6, 7, 8, 9, 10, 11]


def test_merge_tolerates_deleted_and_inserted_events():
    # real snapshots are not exact slices: ads disappear (7 and the NEWEST old event 12 are gone), others appear.
    old = _events(list(range(1, 13)))
    new = _events([4, 5, 6, 8, 9, 10, 11, 13, 14])
    merged, matches, ok = _merge_without_event_timestamps(old, new, 512, 6)
    assert ok and merged["item_id"].tolist() == [1, 2, 3, 4, 5, 6, 8, 9, 10, 11, 13, 14]
    # insertion inside the overlap
    new = _events([4, 5, 6, 90, 8, 9, 10, 11, 13])
    merged, _, ok = _merge_without_event_timestamps(old, new, 512, 6)
    assert ok and merged["item_id"].tolist() == [1, 2, 3, 4, 5, 6, 90, 8, 9, 10, 11, 13]
    # too many of the NEWEST old events missing from new (tail slack) -> not the same window, no merge
    old = _events(list(range(1, 31)))
    new = _events(list(range(10, 16)) + [40])
    merged, _, ok = _merge_without_event_timestamps(old, new, 512, 5, max_tail_slack=5)
    assert not ok and merged["item_id"].tolist() == list(range(10, 16)) + [40]
    merged, _, ok = _merge_without_event_timestamps(old, new, 512, 5, max_tail_slack=16)
    assert ok and merged["item_id"].tolist() == list(range(1, 16)) + [40]


def test_merge_ignores_chance_match_at_the_start_of_the_lcs():
    old = _events([7] + list(range(20, 41)))
    new = _events([7] + list(range(30, 41)) + [51])
    merged, _, ok = _merge_without_event_timestamps(old, new, 512, 8)
    assert ok and merged["item_id"].tolist() == [7] + list(range(20, 30)) + [7] + list(range(30, 41)) + [51]


def test_merge_without_timestamps_concatenates_disjoint_full_snapshots():
    old = _events([1, 2, 3, 4, 5])
    new = _events([11, 12, 13, 14])            # full window (cap 4), no shared items
    merged, matches, ok = _merge_without_event_timestamps(old, new, 512, 8, source_cap=4)
    assert ok and merged["item_id"].tolist() == [1, 2, 3, 4, 5, 11, 12, 13, 14]
    # capped: oldest dropped
    merged, _, _ = _merge_without_event_timestamps(old, new, 6, 8, source_cap=4)
    assert merged["item_id"].tolist() == [4, 5, 11, 12, 13, 14]
    # a non-full snapshot (len < cap) is not concatenated: old's events should have been inside it
    merged, _, ok = _merge_without_event_timestamps(old, _events([11, 12, 13]), 512, 8, source_cap=4)
    assert not ok and merged["item_id"].tolist() == [11, 12, 13]
    # many shared items but broken alignment -> no concatenation (would duplicate a block)
    shared = _events([5, 99, 4, 98, 3, 97, 2, 96])
    merged, _, ok = _merge_without_event_timestamps(old, shared, 512, 8, source_cap=8)
    assert not ok and merged["item_id"].tolist() == shared["item_id"].tolist()
    # disabled by default
    merged, _, ok = _merge_without_event_timestamps(old, new, 512, 8)
    assert not ok and merged["item_id"].tolist() == [11, 12, 13, 14]


def test_merge_rejects_scattered_chance_match_with_repeated_events():
    # old tail 1,2,3,4 can be found in order inside `new`, but scattered over a long snapshot of repeats: not a real overlap.
    old = _events([7, 8, 1, 2, 3, 4])
    new = _events([1, 50, 51, 52, 2, 53, 54, 55, 3, 56, 57, 58, 4, 59, 60, 61])
    merged, matches, ok = _merge_without_event_timestamps(old, new, 512, 4)
    assert not ok and merged["item_id"].tolist() == new["item_id"].tolist()   # no extension, no concat (cap disabled)
    # a dense match is still accepted
    new = _events([1, 2, 3, 4, 20])
    merged, _, ok = _merge_without_event_timestamps(old, new, 512, 4)
    assert ok and merged["item_id"].tolist() == [7, 8, 1, 2, 3, 4, 20]


def test_merge_extension_is_not_fooled_by_reviewed_events_in_new_snapshot():
    # the window start (3,4,5,6) is repeated later as re-views: the rightmost suffix match binds to the re-views,
    # but the real alignment is new[0] <-> old[2]; events 1, 2 are missing from new and must be prepended.
    old = _events([1, 2, 3, 4, 5, 6])
    new = _events([3, 4, 5, 6, 3, 4, 5, 6])
    merged, _, ok = _merge_without_event_timestamps(old, new, 512, 4)
    assert ok and merged["item_id"].tolist() == [1, 2, 3, 4, 5, 6, 3, 4, 5, 6]
    # a re-view of an old event as the newest event of `new`
    old = _events(list(range(1, 11)))
    new = _events(list(range(5, 11)) + [11, 5, 12])
    merged, _, ok = _merge_without_event_timestamps(old, new, 512, 6)
    assert ok and merged["item_id"].tolist() == list(range(1, 5)) + list(range(5, 11)) + [11, 5, 12]


def test_merge_without_timestamps_respects_max_events():
    old = _events(list(range(1, 11)))
    new = _events(list(range(5, 11)) + [11, 12])
    merged, _, ok = _merge_without_event_timestamps(old, new, 8, 6)
    assert ok and merged["item_id"].tolist() == list(range(5, 13))


def test_merge_without_timestamps_rejects_weak_alignment():
    old = _events(list(range(1, 11)))
    new = _events([101, 102, 10, 103])
    merged, matches, ok = _merge_without_event_timestamps(old, new, 256, 8)
    assert not ok
    assert merged["item_id"].tolist() == [101, 102, 10, 103]


def test_merge_with_event_timestamps_has_asof_cutoff_and_deduplicates():
    first = _events([1, 2, 3], timestamps=[10, 20, 30])
    merged, _, ok = _merge_with_event_timestamps(None, first, feed_ts=20, max_events=256)
    assert ok and merged["item_id"].tolist() == [1, 2]

    second = _events([1, 2, 3, 4], timestamps=[10, 20, 30, 40])
    merged, _, ok = _merge_with_event_timestamps(merged, second, feed_ts=35, max_events=256)
    assert ok
    assert merged["item_id"].tolist() == [1, 2, 3]
    assert np.all(merged["event_ts"] <= 35)


def test_store_lookup_lengths_and_embedding_resolver(tmp_path):
    root = tmp_path / "history_store"
    split_dir = root / "train"
    split_dir.mkdir(parents=True)
    events = _events([30, 20, 10])  # stored newest-first
    events.tofile(split_dir / "events.bin")
    np.save(split_dir / "feed_ids.npy", np.asarray([100, 200], dtype=np.int64))
    np.save(split_dir / "offsets.npy", np.asarray([0, 3], dtype=np.uint64))
    np.save(split_dir / "lengths.npy", np.asarray([3, 0], dtype=np.uint32))
    (split_dir / "index_meta.json").write_text(json.dumps({"num_feeds": 2, "num_events": 3}))
    meta = {
        "store_version": STORE_VERSION,
        "complete": True,
        "store_id": "test-store-id",
        "history_timestamp_column": None,
        "max_events": 256,
        "splits": {"train": {"num_feeds": 2, "num_events": 3}},
    }
    (root / "meta.json").write_text(json.dumps(meta))

    store = UserHistoryStore(root, "train")
    assert store.lookup_feed(100)["item_id"].tolist() == [30, 20, 10]
    assert store.lookup_feed(200).size == 0
    assert store.lookup_feed(999) is None
    assert store.lookup_length(100) == 3
    assert store.lookup_lengths(np.asarray([100, 200, 999]), np.asarray([1, 2, 7])).tolist() == [3, 0, 7]

    # The same embedding index is resolved in the table that originally owned it.
    table = np.zeros((4, EMBED_DIM), dtype=np.int8)
    table[0] = 1
    table[1] = 2
    table[2] = 3
    resolver = SplitEmbeddingResolver(tmp_path, "train", table)
    vecs, present = resolver.lookup(np.asarray([2, 0, -1]), np.asarray([0, 0, 0]))
    assert present.tolist() == [True, True, False]
    assert vecs[:, 0].tolist() == [3.0, 1.0, 0.0]


def test_prepare_feed_uses_expanded_history_for_tensors_and_numeric_features():
    table = np.zeros((4, EMBED_DIM), dtype=np.int8)
    table[0] = 1
    table[1] = 2
    table[2] = 3
    resolver = SplitEmbeddingResolver(".", "train", table)

    stored = _events([13, 12, 11])  # newest-first

    class FakeStore:
        def lookup_feed(self, feed_id):
            assert feed_id == 777
            return stored

    row = {
        "feed_id": 777,
        "timestamp": 1_700_000_000,
        "user_id": 42,
        "category_id": [2, 3],
        "f1": [0.1, 0.2], "f2": [0.2, 0.3], "f3": [0.3, 0.4],
        "f4": [0.4, 0.5], "f5": [0.5, 0.6],
        "item_id__embedding_idx": [0, 1],
        "item_id": [501, 502],
        "user_embedding": [0.0] * EMBED_DIM,
        # Deliberately empty raw history. The returned sample must use the store.
        "history__item_id": [], "history__category_id": [], "history__event_type": [],
        "history__event_source": [], "history__item_id__embedding_idx": [],
    }
    feed = prepare_feed(row, table, False, user_history_store=FakeStore(),
                        history_embedding_resolver=resolver)
    assert feed is not None
    assert feed["hist_item_ids"].tolist() == [13, 12, 11]
    assert feed["hist_events"].tolist() == [1, 1, 1]
    assert feed["hist_vecs"].shape == (3, EMBED_DIM)
    assert feed["history_was_expanded"] is True
    idx = NUMERIC_FEATURE_NAMES.index("history_len_norm")
    assert np.allclose(feed["numeric"][:, idx], 3 / 256.0)


def test_history_event_pretraining_batch_resolves_cross_split_indices(tmp_path):
    from pretrain_history_events import make_batch

    train_table = np.zeros((3, EMBED_DIM), dtype=np.int8)
    train_table[0] = 64
    val_table = np.zeros((2, EMBED_DIM), dtype=np.int8)
    val_table[1] = 96
    for split, table in (("train", train_table), ("val", val_table)):
        d = tmp_path / split / "item_embeddings"
        d.mkdir(parents=True)
        (d / "data.meta").write_text(json.dumps({"shape": list(table.shape), "dtype": "int8", "order": "C"}))
        table.tofile(d / "data.memmap")
    resolver = SplitEmbeddingResolver(tmp_path, "train", train_table)

    # Eight-array format: cat, type, source, embedding index, source split, extension_type, prior_candidate, length.
    arrs = [
        np.asarray([[1, 2]], dtype=np.int16),
        np.asarray([[3, 4]], dtype=np.int16),
        np.asarray([[5, 6]], dtype=np.int16),
        np.asarray([[0, 1]], dtype=np.int32),
        np.asarray([[0, 1]], dtype=np.uint8),
        np.asarray([[2, 0]], dtype=np.uint8),
        np.asarray([[0, 1]], dtype=np.uint8),
        np.asarray([2], dtype=np.int16),
    ]
    batch = make_batch(arrs, np.asarray([0]), train_table, __import__("torch").device("cpu"),
                       history_embedding_resolver=resolver)
    vec, cat, typ, src, present, ext, prior_cand, lengths = batch
    assert vec.shape == (1, 2, EMBED_DIM)
    assert np.allclose(vec.numpy()[0, :, 0], [1.0, 1.5])
    assert cat.tolist() == [[1, 2]]
    assert typ.tolist() == [[3, 4]]
    assert src.tolist() == [[5, 6]]
    assert present.tolist() == [[True, True]]
    assert ext.tolist() == [[2, 0]]
    assert prior_cand.tolist() == [[0, 1]]
    assert lengths.tolist() == [2]


def test_split_visibility_prevents_validation_and_test_from_enriching_train():
    assert _source_split_visible_to_target("train", "train")
    assert _source_split_visible_to_target("train", "val")
    assert _source_split_visible_to_target("val", "val")
    assert _source_split_visible_to_target("train", "test")
    assert _source_split_visible_to_target("val", "test")
    assert _source_split_visible_to_target("test", "test")
    assert not _source_split_visible_to_target("val", "train")
    assert not _source_split_visible_to_target("test", "train")
    assert not _source_split_visible_to_target("test", "val")


def test_merge_with_event_timestamps_normalizes_seconds_and_milliseconds():
    # Feed timestamp is Unix seconds; history event timestamps are milliseconds.
    raw = _events([1, 2, 3], timestamps=[1_700_000_000_000, 1_700_000_001_000, 1_700_000_003_000])
    merged, _, ok = _merge_with_event_timestamps(None, raw, feed_ts=1_700_000_002, max_events=256)
    assert ok
    assert merged["item_id"].tolist() == [1, 2]
    assert merged["event_ts"].tolist() == [1_700_000_000, 1_700_000_001]


def test_builder_flags_events_whose_item_was_a_candidate_of_an_earlier_feed(tmp_path):
    import pyarrow as pa
    import pyarrow.parquet as pq
    from user_history_store import build_user_history_store

    def row(feed_id, ts, cands, hist_newest_first):
        n = len(hist_newest_first)
        return {"user_id": 1, "feed_id": feed_id, "timestamp": ts, "item_id": cands,
                "history__item_id": hist_newest_first, "history__category_id": [1] * n,
                "history__event_type": [2] * n, "history__event_source": [1] * n,
                "history__item_id__embedding_idx": list(range(n))}

    base = list(range(100, 112))
    rows = [
        row(10, 100, [1, 2, 3], base),                    # first feed: nothing earlier
        row(11, 200, [7, 8], [3, 2, 50] + base),          # 3 and 2 were candidates of feed 10; 50 is new
        row(12, 200, [3, 9], [7, 60] + base),             # same timestamp as feed 11: must NOT see feed 11
        row(13, 300, [4], [7, 9, 3] + base),              # sees candidates of 10, 11 and 12
    ]
    d = tmp_path / "data" / "train" / "impressions"
    d.mkdir(parents=True)
    pq.write_table(pa.Table.from_pylist(rows), d / "part-00000.parquet")
    out = tmp_path / "store"
    meta = build_user_history_store(tmp_path / "data", out, splits=["train"], max_events=64, min_overlap=8,
                                    anon_feeds=50)
    store = UserHistoryStore(out, "train")

    def flagged(fid):
        ev = store.lookup_feed(fid)
        return {int(i) for i, f in zip(ev["item_id"], ev["prior_candidate"]) if f}

    assert flagged(10) == set()
    assert flagged(11) == {3, 2}
    assert flagged(12) == set()          # 7 is a candidate of feed 11, but 11 has the same timestamp
    assert flagged(13) == {7, 9, 3}
    assert meta["splits"]["train"]["prior_candidate_events"] == 5


def test_reader_side_history_cap_returns_newest_events(tmp_path):
    import pyarrow as pa
    import pyarrow.parquet as pq
    from user_history_store import build_user_history_store

    base = list(range(100, 120))

    def row(feed_id, ts, hist):
        n = len(hist)
        return {"user_id": 1, "feed_id": feed_id, "timestamp": ts, "item_id": [1],
                "history__item_id": hist, "history__category_id": [1] * n, "history__event_type": [2] * n,
                "history__event_source": [1] * n, "history__item_id__embedding_idx": list(range(n))}

    d = tmp_path / "data" / "train" / "impressions"
    d.mkdir(parents=True)
    pq.write_table(pa.Table.from_pylist([row(10, 100, base), row(11, 200, [7, 8] + base)]), d / "part-00000.parquet")
    out = tmp_path / "store"
    build_user_history_store(tmp_path / "data", out, splits=["train"], max_events=64, min_overlap=8, anon_feeds=50)
    full = UserHistoryStore(out, "train")
    capped = UserHistoryStore(out, "train", max_events=5)
    assert full.lookup_length(11) == 22 and capped.lookup_length(11) == 5
    assert capped.lookup_feed(11)["item_id"].tolist() == full.lookup_feed(11)["item_id"].tolist()[:5] == [7, 8, 100, 101, 102]
    assert capped.lookup_lengths(np.array([10, 11, 99]), fallback=np.array([3, 3, 3])).tolist() == [5, 5, 3]
    assert UserHistoryStore(out, "train", max_events=100).lookup_length(11) == 22     # cap above length: unchanged
    assert capped.lookup_feed(12345) is None
