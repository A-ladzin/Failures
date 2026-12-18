#!/usr/bin/env python3
"""Score val or test with one or more checkpoints.

  python predict.py --data D --checkpoint runs/v6/model_valft.pt --split test --output submission.parquet
  python predict.py --data D --checkpoint runs/v6/model_best.pt  --split val  --output runs/v6/val_scores.parquet

val: writes feed_id,item_id,score,target (+ prints NDCG@30 and the by-length table).
test: writes a sample_submission-aligned parquet (feed_id,item_id,score) after strict validation.
Several checkpoints are combined by averaging per-feed z-scored scores.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

from model import AdaptiveSignalRanker
from feature_cache import ensure_feature_cache
from ranking_data import StreamingFeedBatchDataset, identity_collate, load_embedding_memmap, move_batch_to_device
from ranking_metrics import length_report, ndcg_one, random_expected_ndcg


def choose_amp(name: str, device: torch.device):
    if device.type != "cuda" or name == "none":
        return False, torch.float32
    if name == "fp16":
        return True, torch.float16
    if name == "bf16" or torch.cuda.is_bf16_supported():
        return True, torch.bfloat16
    return True, torch.float16


def load_model(path: Path, device: torch.device) -> tuple[AdaptiveSignalRanker, dict]:
    ck = torch.load(path, map_location="cpu", weights_only=False)
    from ranking_data import NUMERIC_FEATURE_NAMES
    dropped = ck.get("dropped_numeric_feature_names") or []
    idx = ck["model_config"].get("dropped_numeric_features") or []
    if [NUMERIC_FEATURE_NAMES[i] for i in idx] != list(dropped):
        raise ValueError("Checkpoint's neutralised feature indices do not match the current NUMERIC_FEATURE_NAMES; "
                         "the feature list changed since training")
    model = AdaptiveSignalRanker(**ck["model_config"])
    missing, unexpected = model.load_state_dict(ck["model_state"], strict=False)
    # Checkpoints trained before extension_type existed lack this zero-initialised table; the model is identical without it.
    allowed_missing = {"hist_extension_emb.weight"}
    if unexpected or set(missing) - allowed_missing:
        raise RuntimeError(f"Checkpoint {path} mismatch: missing={sorted(set(missing) - allowed_missing)} unexpected={sorted(unexpected)}")
    return model.to(device).eval(), ck


@torch.no_grad()
def predict_frame(data_root: Path, split: str, checkpoints: list[Path], batch_size: int, device: torch.device,
                  amp: str, num_workers: int, fold_mod: int = 0, fold_keep=None, max_feeds: int = 0,
                  item_stats: str | None = None, hist_stats: str | None = None,
                  feature_cache=None, cache_workers: int = 8, history_event_cache: Path | None = None,
                  continuation_cache: Path | None = None, history_store: Path | None = None,
                  history_source_cache: Path | None = None, max_history: int | None = None,
                  feed_cache: Path | None = None, score_fn=None, with_target: bool | None = None) -> pd.DataFrame:
    """score_fn(model, batch, meta) -> (B, M) scores replaces `model(**batch)` (diagnostics hook, called under autocast);
    with_target forces/disables labels in the batches (default: only for val)."""
    amp_enabled, amp_dtype = choose_amp(amp, device)
    models = [load_model(p, device) for p in checkpoints]
    with_target = (split == "val") if with_target is None else bool(with_target)
    load_embedding_memmap(data_root / split)
    # category stats come from the checkpoint (identical for all checkpoints of one run)
    feed_parts, item_parts, score_parts, target_parts = [], [], [], []
    # one pass per checkpoint keeps memory small; scores are aligned by deterministic ordering
    per_model_scores: list[np.ndarray] = []
    ref_feed = ref_item = ref_target = None
    for model, ck in models:
        i_st, h_st = item_stats or ck.get("item_stats"), hist_stats or ck.get("hist_stats")
        hs_path = history_store or (Path(ck["history_store"]) if ck.get("history_store") else None)
        if hs_path is not None:
            from user_history_store import read_user_history_store_meta
            hs_meta = read_user_history_store_meta(hs_path)
            hs_id = hs_meta["store_id"]
        else:
            hs_id = None
        if ck.get("history_store_id") != hs_id:
            raise ValueError(
                "Prediction UserHistoryStore differs from the one used to train this checkpoint. "
                "Pass the matching --history-store or use a checkpoint built without an expanded history store."
            )
        # newest-N cap of the store history: the value the ranker was trained with unless overridden
        hist_cap = int(max_history) if max_history is not None else int(ck.get("history_max_events") or 0)
        if hs_path is None:
            hist_cap = 0
        elif hist_cap != int(ck.get("history_max_events") or 0):
            print(f"WARNING: --max-history {hist_cap} differs from the checkpoint's training value "
                  f"{int(ck.get('history_max_events') or 0)}", flush=True)
        fc_dir = ensure_feature_cache(feature_cache, data_root, split, ck.get("category_stats"), i_st, h_st,
                                      workers=cache_workers, history_store=hs_path, history_max_events=hist_cap)
        he_cache = history_event_cache or (Path(ck["history_event_cache"]) if ck.get("history_event_cache") else None)
        if model.use_history_event_cache and he_cache is None:
            raise ValueError(f"Checkpoint {ck.get('tag', '')!r} requires --history-event-cache or its stored cache path")
        if model.use_history_event_cache:
            from history_event_cache import read_history_event_cache_config
            cache_meta = read_history_event_cache_config(he_cache, split, require_complete=True)
            if cache_meta.get("model_config") != ck["model_config"].get("history_event_model_config"):
                raise ValueError("Inference cache uses a different history-event encoder configuration than the ranker checkpoint")
            if cache_meta.get("history_store_id") != hs_id:
                raise ValueError("Inference history-event cache was extracted with a different UserHistoryStore")
            expected_sha = ck.get("history_event_cache_checkpoint_sha256")
            if expected_sha and cache_meta.get("checkpoint_sha256") != expected_sha:
                raise ValueError("Inference cache was extracted from a different history-event checkpoint")
        src_cache = history_source_cache or (Path(ck["history_source_cache"]) if ck.get("history_source_cache") else None)
        if model.use_history_source_cache and src_cache is None:
            raise ValueError(f"Checkpoint {ck.get('tag', '')!r} requires --history-source-cache or its stored cache path")
        if model.use_history_source_cache:
            from history_event_cache import read_history_event_cache_config
            src_meta = read_history_event_cache_config(src_cache, split, require_complete=True)
            if int(src_meta.get("embedding_dim", 0)) != int(model.history_source_embedding_dim):
                raise ValueError("Inference history-source cache embedding_dim differs from ranker checkpoint")
            if src_meta.get("history_store_id") != hs_id:
                raise ValueError("Inference history-source cache was extracted with a different UserHistoryStore")
            expected_sha = ck.get("history_source_cache_checkpoint_sha256")
            if expected_sha and src_meta.get("checkpoint_sha256") != expected_sha:
                raise ValueError("Inference history-source cache was extracted from a different encoder checkpoint")
        fd_cache = feed_cache or (Path(ck["feed_cache"]) if ck.get("feed_cache") else None)
        if getattr(model, "use_feed_cache", False) and fd_cache is None:
            raise ValueError(f"Checkpoint {ck.get('tag', '')!r} requires --feed-cache or its stored cache path")
        if getattr(model, "use_feed_cache", False):
            from history_event_cache import read_feed_embedding_cache_meta
            fd_meta = read_feed_embedding_cache_meta(fd_cache, split, require_complete=True)
            if int(fd_meta.get("embedding_dim", 0)) != int(model.feed_embedding_dim):
                raise ValueError("Inference feed cache embedding_dim differs from ranker checkpoint")
            if fd_meta.get("history_store_id") != hs_id:
                raise ValueError("Inference feed cache was extracted with a different UserHistoryStore")
            expected_sha = ck.get("feed_cache_checkpoint_sha256")
            if expected_sha and fd_meta.get("checkpoint_sha256") != expected_sha:
                raise ValueError("Inference feed cache was extracted from a different encoder checkpoint")
        cont_cache = continuation_cache or (Path(ck["continuation_cache"]) if ck.get("continuation_cache") else None)
        if model.use_continuation_cache and cont_cache is None:
            raise ValueError(f"Checkpoint {ck.get('tag', '')!r} requires --continuation-cache or its stored cache path")
        if model.use_continuation_cache:
            from continuation_cache import read_continuation_cache_config
            cont_meta = read_continuation_cache_config(cont_cache, split, require_complete=True)
            if int(cont_meta.get("embedding_dim", 0)) != int(model.continuation_embedding_dim):
                raise ValueError("Inference continuation cache embedding_dim differs from ranker checkpoint")
            if cont_meta.get("history_store_id") != hs_id:
                raise ValueError("Inference continuation cache was extracted with a different UserHistoryStore")
            expected_cfg = ck.get("continuation_cache_model_config")
            if expected_cfg and cont_meta.get("model_config") != expected_cfg:
                raise ValueError("Inference continuation cache model_config differs from ranker checkpoint")
        ds = StreamingFeedBatchDataset(data_root=data_root, split=split, with_target=with_target, batch_size=batch_size,
                                       shuffle=False, seed=2026, feature_cache=fc_dir, max_feeds=max_feeds, bucket_size=max(batch_size, 256),
                                       category_stats=ck.get("category_stats"), fold_mod=fold_mod, fold_keep=fold_keep,
                                       item_stats=item_stats or ck.get("item_stats"),
                                       hist_stats=hist_stats or ck.get("hist_stats"),
                                       history_event_cache=(str(he_cache) if he_cache else None),
                                       continuation_cache=(str(cont_cache) if cont_cache else None),
                                       history_source_cache=(str(src_cache) if (src_cache and model.use_history_source_cache) else None),
                                       feed_cache=(str(fd_cache) if (fd_cache and getattr(model, "use_feed_cache", False)) else None),
                                       history_store=(str(hs_path) if hs_path else None),
                                       history_max_events=hist_cap)
        kw = dict(dataset=ds, batch_size=None, num_workers=num_workers, collate_fn=identity_collate,
                  pin_memory=(device.type == "cuda"))
        if num_workers > 0:
            kw["prefetch_factor"] = 2
        feeds, items, targets, scores_all = [], [], [], []
        for raw, meta in tqdm(DataLoader(**kw), desc=f"predict {split}", unit="batch"):
            batch = move_batch_to_device(raw, device)
            with torch.autocast(device_type=device.type, dtype=amp_dtype, enabled=amp_enabled):
                if score_fn is not None:
                    sc = score_fn(model, batch, meta)
                elif HEAD == "score":
                    sc = model(**batch)
                else:                                   # hierarchical model: log P(category) or log P(item | category)
                    sc = model(**batch, return_aux=True)["cat_logp" if HEAD == "cat" else "within_logp"]
            sc = sc.float().cpu().numpy()
            for i, fm in enumerate(meta):
                n = len(fm["item_ids"])
                s = sc[i, :n].astype(np.float32)
                if not np.isfinite(s).all():
                    raise FloatingPointError(f"Non-finite score in feed {fm['feed_id']}")
                feeds.append(np.full(n, fm["feed_id"], dtype=np.int32)); items.append(fm["item_ids"])
                scores_all.append(s)
                if with_target:
                    targets.append(fm["target"])
        f, it, s = np.concatenate(feeds), np.concatenate(items), np.concatenate(scores_all)
        # per-feed z-score so checkpoints with different scales can be averaged
        if len(models) > 1:
            z = np.empty_like(s)
            start = 0
            for arr in scores_all:
                seg = s[start:start + len(arr)]
                z[start:start + len(arr)] = (seg - seg.mean()) / max(float(seg.std()), 1e-6)
                start += len(arr)
            s = z
        if ref_feed is None:
            ref_feed, ref_item = f, it
            ref_target = np.concatenate(targets) if with_target else None
        elif not (np.array_equal(ref_feed, f) and np.array_equal(ref_item, it)):
            raise RuntimeError("Checkpoint passes produced different candidate orders")
        per_model_scores.append(s)
    df = pd.DataFrame({"feed_id": ref_feed, "item_id": ref_item, "score": np.mean(per_model_scores, axis=0).astype(np.float32)})
    if with_target:
        df["target"] = ref_target.astype(np.int8)
    return df


def ndcg_from_frame(df: pd.DataFrame) -> tuple[float, list[dict]]:
    nd, ms, rnd = [], [], []
    for _, g in df.groupby("feed_id", sort=False):
        y = g["target"].to_numpy()
        nd.append(ndcg_one(y, g["score"].to_numpy(), k=30)); ms.append(len(g)); rnd.append(random_expected_ndcg(len(g), int(y.sum())))
    return float(np.mean(nd)), length_report(np.asarray(ms), np.asarray(nd), np.asarray(rnd))


def build_submission(df: pd.DataFrame, data_root: Path) -> pd.DataFrame:
    sample = pd.read_parquet(data_root / "sample_submission.parquet")
    keys = ["feed_id", "item_id"]
    if sample.duplicated(keys).any():
        raise ValueError("sample_submission has duplicate pairs")
    if df.duplicated(keys).any():
        raise ValueError("duplicate predicted pairs")
    out = sample[keys].merge(df[keys + ["score"]], on=keys, how="left", validate="one_to_one")
    if out["score"].isna().any():
        raise ValueError(f"{int(out['score'].isna().sum()):,} template pairs have no prediction")
    if len(df) != len(sample):
        raise ValueError(f"pair count mismatch: template {len(sample):,} vs predicted {len(df):,}")
    if not np.isfinite(out["score"].to_numpy()).all():
        raise ValueError("non-finite scores")
    return out.astype({"feed_id": "int32", "item_id": "int32", "score": "float32"})


HEAD = "score"


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--data", type=Path, required=True)
    p.add_argument("--checkpoint", type=Path, nargs="+", required=True)
    p.add_argument("--split", choices=("val", "test"), default="test")
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--batch-size", type=int, default=128)
    p.add_argument("--device", default=None)
    p.add_argument("--amp", choices=("auto", "bf16", "fp16", "none"), default="auto")
    p.add_argument("--num-workers", type=int, default=4)
    p.add_argument("--val-holdout-mod", type=int, default=0, help="val only: score just feeds with feed_id %% MOD == 0")
    p.add_argument("--val-fold", type=int, default=0, help="with --val-holdout-mod: which residue to score")
    p.add_argument("--item-stats", type=str, default=None, help="override the item-stats PREFIX stored in the checkpoint")
    p.add_argument("--hist-stats", type=str, default=None, help="override the history-stats PREFIX stored in the checkpoint")
    p.add_argument("--feature-cache", type=Path, default=None, help="DIR of the exact numeric-feature cache (see feature_cache.py)")
    p.add_argument("--history-event-cache", type=Path, default=None, help="override history-event embedding cache root stored in checkpoint")
    p.add_argument("--last-feed-only", action="store_true",
                   help="val only: keep just each user's newest feed in the output file and in the length report")
    p.add_argument("--max-history", type=int, default=None,
                   help="newest N events of the history store; default = the value stored in the checkpoint")
    p.add_argument("--history-source-cache", type=Path, default=None, help="override history-source embedding cache root stored in checkpoint")
    p.add_argument("--history-store", type=Path, default=None, help="override causal expanded UserHistoryStore stored in checkpoint")
    p.add_argument("--feed-cache", type=Path, default=None, help="override the feed-level (next-category) cache root stored in the checkpoint")
    p.add_argument("--continuation-cache", type=Path, default=None, help="override offline continuation embedding cache root stored in checkpoint")
    p.add_argument("--cache-workers", type=int, default=8)
    p.add_argument("--max-feeds", type=int, default=0)
    p.add_argument("--head", choices=("score", "cat", "within"), default="score",
                   help="hierarchical (--hier) checkpoints: score = log P(cat)+log P(item|cat); cat = log P(category); within = log P(item | category)")
    a = p.parse_args()
    global HEAD
    HEAD = a.head
    device = torch.device(a.device or ("cuda" if torch.cuda.is_available() else "cpu"))
    data_root = a.data.expanduser().resolve()
    keep = (a.val_fold,) if (a.split == "val" and a.val_holdout_mod) else None
    df = predict_frame(data_root, a.split, [c.expanduser() for c in a.checkpoint], a.batch_size, device, a.amp,
                       a.num_workers, fold_mod=a.val_holdout_mod if keep else 0, fold_keep=keep, max_feeds=a.max_feeds, item_stats=a.item_stats, hist_stats=a.hist_stats,
                       feature_cache=a.feature_cache, cache_workers=a.cache_workers, history_event_cache=a.history_event_cache, history_source_cache=a.history_source_cache, feed_cache=a.feed_cache,
                       continuation_cache=a.continuation_cache, history_store=a.history_store, max_history=a.max_history)
    a.output.parent.mkdir(parents=True, exist_ok=True)
    if a.split == "val":
        nd, rep = ndcg_from_frame(df)
        print(f"val NDCG@30 (all feeds) = {nd:.6f}")
        from ranking_data import compute_last_feed_ids
        last_ids, st = compute_last_feed_ids(data_root, "val")
        nd_last, rep_last = ndcg_from_frame(df[df["feed_id"].isin(last_ids)])
        print(f"val NDCG@30 (newest feed per user, as in the test score: {last_ids.size:,}/{st['feeds']:,} feeds) = {nd_last:.6f}")
        if a.last_feed_only:
            nd, rep = nd_last, rep_last
            df = df[df["feed_id"].isin(last_ids)]
        for r in rep:
            print(f"  len {r['bin']:>8}: feeds={r['feeds']:5d} ndcg={r['ndcg']:.4f} random={r['random']:.4f} gain={r['gain']:+.4f}")
        df.to_parquet(a.output, index=False, compression="zstd")
    else:
        sub = build_submission(df, data_root)
        sub.to_parquet(a.output, index=False, compression="zstd")
        print(f"Saved {a.output}: {len(sub):,} pairs, score range ({sub.score.min():.4f}, {sub.score.max():.4f})")


if __name__ == "__main__":
    main()
