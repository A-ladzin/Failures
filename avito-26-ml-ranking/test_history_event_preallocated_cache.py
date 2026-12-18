from __future__ import annotations

import numpy as np

from extract_history_event_embeddings import _bucketed_physical_order


def test_bucket_order_matches_python_shape_sort():
    # Includes ties and zero-candidate rows; Python's list.sort is stable.
    m = np.asarray([4, 2, 0, 9, 3, 3, 1, 8, 5, 0, 7], dtype=np.int64)
    h = np.asarray([8, 10, 0, 2, 5, 5, 12, 1, 6, 20, 3], dtype=np.int64)
    for bucket_size in (1, 3, 4, 7, 32):
        got = _bucketed_physical_order(m, h, bucket_size).tolist()
        expected = []
        for start in range(0, len(m), bucket_size):
            stop = min(len(m), start + bucket_size)
            expected.extend(sorted(range(start, stop),
                                   key=lambda i: (max(int(m[i]), int(h[i] * 0.65)),
                                                  int(m[i]) + int(h[i]) // 4)))
        assert got == expected, (bucket_size, got, expected)


def test_preallocated_memmap_has_exact_raw_fp16_size(tmp_path):
    n, d = 17, 32
    path = tmp_path / "embeddings.f16.tmp"
    out = np.memmap(path, mode="w+", dtype="<f2", shape=(n, d))
    out[3:8] = np.ones((5, d), dtype=np.float16)
    out.flush()
    del out
    assert path.stat().st_size == n * d * 2
    loaded = np.memmap(path, mode="r", dtype="<f2", shape=(n, d))
    assert np.all(loaded[3:8] == 1)


if __name__ == "__main__":
    test_bucket_order_matches_python_shape_sort()
    test_preallocated_memmap_has_exact_raw_fp16_size(__import__("tempfile").TemporaryDirectory())
    print("preallocated history-event cache tests passed")
