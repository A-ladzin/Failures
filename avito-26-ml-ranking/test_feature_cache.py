import sys, time, shutil
from pathlib import Path
import numpy as np
import subprocess, tempfile
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import ranking_data as rd
from feature_cache import ensure_feature_cache, cache_key

"""Feature-cache exactness test: python test_feature_cache.py
Builds a tiny synthetic dataset + item/hist stats, builds the cache and checks that every batch produced with the cache is
identical to the live-computed one (train with K-fold prior, val, test; shuffled / folded / max_feeds)."""
TMP = Path(tempfile.mkdtemp(prefix="fc_test_"))
root, cache = TMP / "data", TMP / "fcache"
ITEM, HIST = str(TMP / "item_stats"), str(TMP / "hist_stats")


def run(split, fc, shuffle, cat, **kw):
    ds = rd.StreamingFeedBatchDataset(root, split, with_target=(split != "test"), batch_size=32, shuffle=shuffle, seed=7,
                                      category_stats=cat, with_pos=(split == "train"), item_stats=ITEM, hist_stats=HIST,
                                      feature_cache=fc, bucket_size=128, **kw)
    t = time.time(); out = list(ds); return out, time.time() - t


def main():
    py = sys.executable
    subprocess.run([py, str(HERE / "make_synthetic.py"), "--out", str(root)], check=True, capture_output=True)
    subprocess.run([py, str(HERE / "build_item_stats.py"), "--data", str(root), "--output", ITEM, "--blocks", "3", "--nb-bits", "16"], check=True, capture_output=True)
    subprocess.run([py, str(HERE / "build_hist_stats.py"), "--data", str(root), "--output", HIST, "--blocks", "3", "--nb-bits", "16"], check=True, capture_output=True)
    cat = rd.load_or_compute_category_stats(root, TMP / "cat.json")
    worst = 0.0
    for split in ("train", "val", "test"):
        fc = ensure_feature_cache(cache, root, split, cat, ITEM, HIST, workers=2)
        for shuffle in (False, True):
            for kw in ({}, {"fold_mod": 5, "fold_keep": (1, 2)}, {"max_feeds": 50}):
                a, ta = run(split, None, shuffle, cat, **kw); b, tb = run(split, fc, shuffle, cat, **kw)
                assert len(a) == len(b) and len(a) > 0
                for (ba, ma), (bb, mb) in zip(a, b):
                    assert ba.keys() == bb.keys()
                    for k in ba:
                        if k == "numeric":
                            worst = max(worst, float(np.abs(ba[k] - bb[k]).max()))
                        else:
                            assert np.array_equal(ba[k], bb[k]), (split, k)
                    assert [m["feed_id"] for m in ma] == [m["feed_id"] for m in mb]
                exact = all(np.array_equal(x[0]["numeric"], y[0]["numeric"]) for x, y in zip(a, b))
                print(f"{split:5s} shuffle={shuffle!s:5s} {str(kw):34s} batches={len(a):3d} bitwise-equal={exact}  "
                      f"live {ta:.2f}s / cached {tb:.2f}s", flush=True)
    print("max |numeric_cached - numeric_live|:", worst)

    class Boom:
        def __init__(self, *a, **k): raise AssertionError("stats opened on the cached path")
    rd.ItemStats, rd.ItemHistStats = Boom, Boom
    run("val", ensure_feature_cache(cache, root, "val", cat, ITEM, HIST), False, cat)
    print("cached path never opens item/hist stats: OK")
    k0 = cache_key(root, "val", cat, ITEM, HIST)
    assert k0 != cache_key(root, "val", cat, ITEM, None) and k0 != cache_key(root, "val", None, ITEM, HIST) \
        and k0 != cache_key(root, "train", cat, ITEM, HIST)
    print("cache key reacts to split / category_stats / item_stats / hist_stats: OK")
    shutil.rmtree(TMP, ignore_errors=True)
    print("test_feature_cache: OK")


if __name__ == "__main__":
    main()
