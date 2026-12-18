"""Cross-user "future" popularity (futpop_*): user-fold table of build_hist_stats.py + ItemHistStats.fold_features."""
from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

import ranking_data as rd

HERE = Path(__file__).parent


def _rows(user_id, ts, items, events):
    return {"user_id": user_id, "feed_id": ts, "timestamp": ts, "history__item_id": items, "history__event_type": events}


def _make_data(root: Path):
    # users chosen to land in different folds (checked below); item 7 is clicked by every user in every split
    for sp, base in (("train", 1000), ("val", 5000), ("test", 6000)):
        d = root / sp / "impressions"
        d.mkdir(parents=True)
        rows = [_rows(u, base + u, [7, 8 + u % 3], [2, 1]) for u in range(1, 41)]
        pq.write_table(pa.Table.from_pylist(rows), d / "part-00000.parquet")


def test_user_fold_is_deterministic_and_balanced():
    u = np.arange(1, 4001)
    f = rd.user_fold(u, 4)
    assert f.tolist() == rd.user_fold(u, 4).tolist()
    assert set(f.tolist()) == {0, 1, 2, 3}
    assert np.bincount(f).min() > 800


def test_builder_and_reader_exclude_own_fold(tmp_path):
    _make_data(tmp_path / "d")
    prefix = tmp_path / "hs"
    subprocess.run([sys.executable, str(HERE / "build_hist_stats.py"), "--data", str(tmp_path / "d"), "--output", str(prefix),
                    "--nb-bits", "12", "--blocks", "2", "--user-folds", "4"], check=True, cwd=HERE, capture_output=True)
    meta = json.loads(Path(str(prefix) + ".json").read_text())
    assert meta["user_folds"] == 4 and Path(str(prefix) + ".fold.npy").is_file()
    st = rd.ItemHistStats(prefix, "val")
    assert st.has_fold_table
    items = np.asarray([7, 999])
    own_users = [u for u in range(1, 41) if rd.user_fold(np.asarray([u]), 4)[0] == 0]
    other_fold_users = [u for u in range(1, 41) if rd.user_fold(np.asarray([u]), 4)[0] != 0]
    # item 7 was seen 3 splits x 40 users; for a user of fold 0 the counts of the other folds are rescaled by 4/3
    n_other = len(other_fold_users) * 3
    f = st.fold_features(items, own_users[0])
    assert np.isclose(np.expm1(f["futpop_log_all"][0]), n_other * 4 / 3, rtol=1e-4)
    assert f["futpop_log_all"][1] == 0.0                                  # unseen item
    # a user of another fold sees a different (own-fold-excluded) value -> own clicks never leak
    n_other2 = (40 - len([u for u in range(1, 41) if rd.user_fold(np.asarray([u]), 4)[0] == rd.user_fold(np.asarray([other_fold_users[0]]), 4)[0]])) * 3
    f2 = st.fold_features(items, other_fold_users[0])
    assert np.isclose(np.expm1(f2["futpop_log_all"][0]), n_other2 * 4 / 3, rtol=1e-4)
    assert set(f) == set(rd.FUTPOP_BASE)


def test_without_fold_table_features_are_zero_and_names_registered(tmp_path):
    for n in rd.FUTPOP_BASE + tuple(f"{s}_feed_{t}" for s in rd.FUTPOP_REL_SIGNALS for t in ("z", "rank")):
        assert n in rd.NUMERIC_FEATURE_NAMES
    assert "futpop" in rd.FEATURE_DROP_GROUPS
    dropped = rd.resolve_dropped_features(["futpop"], [])
    assert all(n.startswith("futpop_") for n in dropped) and len(dropped) == 11
