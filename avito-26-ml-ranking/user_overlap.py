#!/usr/bin/env python3
"""Сколько тестовых юзеров встречается в train / val.

  python user_overlap.py --data DATA [--anon-threshold 50] [--json out.json]

Считает по user_id из impressions/part-*.parquet. Выводит:
  - юзеры: сколько уникальных test-юзеров есть в train, в val, в train или val, и сколько новых (cold);
  - фиды: то же, взвешенное по числу test-фидов (доля фидов, у которых юзер уже виден);
  - то же для val относительно train (чтобы сравнить: насколько val похож на test по холодным юзерам);
  - разрез по числу фидов юзера в test (1, 2-5, 6+) и по «плейсхолдерным» id (> anon-threshold фидов, user_id <= 0).
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq


def load_users(data: Path, split: str) -> np.ndarray:
    parts = sorted((data / split / "impressions").glob("part-*.parquet"))
    if not parts:
        raise FileNotFoundError(f"нет part-*.parquet в {data / split / 'impressions'}")
    chunks = []
    for p in parts:
        col = pq.read_table(p, columns=["user_id"]).column(0)
        chunks.append(np.nan_to_num(col.to_numpy(zero_copy_only=False).astype(np.float64), nan=0).astype(np.int64))
        print(f"  {split}: {p.name}", flush=True)
    return np.concatenate(chunks)


def isin_sorted(x: np.ndarray, uniq_sorted: np.ndarray) -> np.ndarray:
    if uniq_sorted.size == 0:
        return np.zeros(x.size, bool)
    pos = np.minimum(np.searchsorted(uniq_sorted, x), uniq_sorted.size - 1)
    return uniq_sorted[pos] == x


def overlap(target_feeds: np.ndarray, ref_sets: dict[str, np.ndarray], anon: int) -> dict:
    u, cnt = np.unique(target_feeds, return_counts=True)  # user -> feeds in target
    real = u > 0
    placeholder = real & (cnt > anon) if anon > 0 else np.zeros(u.size, bool)
    groups = {
        "все": np.ones(u.size, bool),
        "user_id<=0": ~real,
        f"плейсхолдер (>{anon} фидов)": placeholder,
        "обычные": real & ~placeholder,
        "обычные, 1 фид": real & ~placeholder & (cnt == 1),
        "обычные, 2-5 фидов": real & ~placeholder & (cnt >= 2) & (cnt <= 5),
        "обычные, 6+ фидов": real & ~placeholder & (cnt >= 6),
    }
    seen = {}
    for name, arr in ref_sets.items():
        seen[name] = isin_sorted(u, arr)
    seen["train или val"] = seen.get("train", False) | seen.get("val", False) if len(seen) > 1 else next(iter(seen.values()))
    out = {}
    for g, mask in groups.items():
        n_u, n_f = int(mask.sum()), int(cnt[mask].sum())
        row = {"users": n_u, "feeds": n_f}
        for name, s in seen.items():
            row[name] = {"users_seen": int((mask & s).sum()), "users_share": float((mask & s).sum() / max(n_u, 1)),
                         "feeds_seen": int(cnt[mask & s].sum()), "feeds_share": float(cnt[mask & s].sum() / max(n_f, 1))}
        out[g] = row
    return out


def show(title: str, res: dict) -> None:
    print(f"\n=== {title} ===")
    for g, row in res.items():
        if row["users"] == 0:
            continue
        print(f"{g}: юзеров {row['users']:,}, фидов {row['feeds']:,}")
        for name, v in row.items():
            if isinstance(v, dict):
                print(f"    уже в {name:14s} юзеры {v['users_seen']:>11,} ({100 * v['users_share']:5.1f}%)   "
                      f"фиды {v['feeds_seen']:>11,} ({100 * v['feeds_share']:5.1f}%)")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", type=Path, required=True)
    ap.add_argument("--anon-threshold", type=int, default=50, help="юзеры с большим числом фидов в своём split считаются плейсхолдерами")
    ap.add_argument("--json", type=Path, default=None)
    a = ap.parse_args()
    data = a.data.expanduser().resolve()
    users = {s: load_users(data, s) for s in ("train", "val", "test")}
    uniq = {s: np.unique(v[v > 0]) for s, v in users.items()}
    print({s: f"{len(v):,} фидов, {len(uniq[s]):,} уник. юзеров" for s, v in users.items()})
    report = {
        "test vs train/val": overlap(users["test"], {"train": uniq["train"], "val": uniq["val"]}, a.anon_threshold),
        "val vs train": overlap(users["val"], {"train": uniq["train"]}, a.anon_threshold),
    }
    for k, v in report.items():
        show(k, v)
    if a.json:
        a.json.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"\nсохранено: {a.json}")


if __name__ == "__main__":
    main()
