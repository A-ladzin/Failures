#!/usr/bin/env python3
"""Train the adaptive-signal feed ranker.

Phase 1: train on `train` (position-debiased: pos is a training-only input of a bias tower),
         evaluate an EMA copy on the full `val` split (comparable to earlier runs).
Phase 2 (optional, --val-ft-epochs N): fine-tune on val feeds. val/test were collected with
         uniformly random candidate order, so val is the only labelled data with the test
         distribution. With --val-holdout-mod 5 one fifth of val feeds (feed_id % 5 == 0) is held out
         and phase-2 progress is measured there; with --val-holdout-mod 0 all val feeds are used.
"""
from __future__ import annotations

import argparse
import copy
import json
import math
import platform
import random
import shutil
import time
import traceback
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

from feature_cache import ensure_feature_cache
from model import AdaptiveSignalRanker, EXPERT_NAMES
from history_event_encoder import HistoryEventCandidateEncoder
from ranking_data import (
    FEATURE_DROP_GROUPS, NUMERIC_FEATURE_NAMES, compute_last_feed_ids, StreamingFeedBatchDataset, resolve_dropped_features, count_feeds, identity_collate, load_embedding_memmap,
    load_or_compute_category_stats, move_batch_to_device, split_has_pos,
)
from head_swap import HeadStore, variants as head_variants
from ranking_metrics import length_report, ndcg_one, random_expected_ndcg, ranking_loss


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def json_write(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False), encoding="utf-8")


def atomic_torch_save(obj: Any, path: Path) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    torch.save(obj, tmp)
    tmp.replace(path)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Train the adaptive-signal feed ranker for Avito.")
    p.add_argument("--data", type=Path, required=True)
    p.add_argument("--output", type=Path, default=Path("runs/v6"))
    # model
    p.add_argument("--d-model", type=int, default=192)
    p.add_argument("--nhead", type=int, default=6)
    p.add_argument("--candidate-layers", type=int, default=2)
    p.add_argument("--history-layers", type=int, default=1)
    p.add_argument("--cross-layers", type=int, default=2)
    p.add_argument("--dropout", type=float, default=0.1)
    p.add_argument("--expert-dropout", type=float, default=0.1, help="prob. of hiding one expert from the gate per feed")
    p.add_argument("--time2vec-dim", type=int, default=16)
    # optimisation
    p.add_argument("--epochs", type=int, default=3)
    p.add_argument("--batch-size", type=int, default=128)
    p.add_argument("--lr", type=float, default=2e-4)
    p.add_argument("--weight-decay", type=float, default=1e-2)
    p.add_argument("--warmup-steps", type=int, default=1000)
    p.add_argument("--gradient-clip", type=float, default=1.0)
    p.add_argument("--ema-decay", type=float, default=0.999, help="EMA of weights used for validation/checkpoints; 0 disables")
    p.add_argument("--aux-weight", type=float, default=0.3, help="weight of per-expert auxiliary listwise losses")
    p.add_argument("--pairwise-weight", type=float, default=0., help="NDCG-weighted pairwise term; 0 = pure listwise (default)")
    p.add_argument("--bias-arch", choices=["pos", "ctx"], default="pos", help="ctx = bias depends on pos x (feed length, pos/m, history length ...)")
    p.add_argument("--bias-context", type=str, default="m,rel,end,gap", help="comma list of m,rel,over,end,gap,hist,cat used by --bias-arch ctx")
    p.add_argument("--matched-weight", type=float, default=0.0,
                   help="weight of the position-matched listwise loss on relevance-only scores (needs --debias bias_tower; 0 = off)")
    p.add_argument("--matched-sigma", type=float, default=0.3, help="kernel width in log1p(pos) units for the matched loss")
    p.add_argument("--matched-floor", type=float, default=0.003, help="minimum weight of any negative in the matched loss (keeps a global term; use <=0.003 with sigma<=0.1)")
    p.add_argument("--length-weights", type=str, default=None, help="json from analyze_length_shift.py: reweights train feeds by length so that it matches val/test")
    p.add_argument("--hier-loss", choices=["joint", "cat", "item"], default="joint",
                   help="with --hier: joint = -log P(cat)P(item|cat); cat = train ONLY the category model (validated with an oracle item choice); "
                        "item = train ONLY the within-category model (validated with an oracle category). Combine with combine_hier.py")
    p.add_argument("--head-cat", type=Path, default=None,
                   help="trained category head for VALIDATION: parquet from `predict.py --head cat --split val`. Reports how much it adds on top of the model (see head_swap.py)")
    p.add_argument("--head-item", type=Path, default=None,
                   help="trained within-category head for VALIDATION: parquet from `predict.py --head within --split val`")
    p.add_argument("--rerank-scores", type=Path, default=None,
                   help="val scores of the RERANKER (predict.py --split val, head score; parquet feed_id,item_id,score). With --hier --hier-loss cat|item the validation then reports "
                        "rerank + lam*cat / mass(rerank)+mu*within with the head being trained, plus the true-oracle references on the reranker scores")
    p.add_argument("--select-by", choices=["main", "rerank"], default="main",
                   help="rerank: model_best/early stopping use the best rerank+head combination (needs --rerank-scores) instead of the oracle-based stage metric")
    p.add_argument("--head-lams", type=float, nargs="+", default=[0.5, 1.0, 2.0])
    p.add_argument("--head-mus", type=float, nargs="+", default=[0.5, 1.0, 2.0])
    p.add_argument("--head-topk", type=int, nargs="+", default=[1, 2, 3])
    p.add_argument("--cat-arch", choices=["pool", "set"], default="pool",
                   help="--hier category head: pool = MLP on mean-pooled candidate states; set = category tokens (aggregated item evidence) + transformer over the feed's categories")
    p.add_argument("--within-input", choices=["none", "center", "z"], default="none",
                   help="--hier --hier-loss item: within-category feature set. center = every non-context feature minus its category mean "
                        "(category-constant features become 0); z = also divided by the category std. Feed-level context is kept")
    p.add_argument("--cat-layers", type=int, default=2, help="--cat-arch set: transformer layers over category tokens")
    p.add_argument("--hier", action="store_true", help="hierarchical softmax: P(category) x P(item | category) instead of one flat softmax over items")
    p.add_argument("--pos-cap", type=int, default=300,
                   help="positions >= CAP share one bias bucket (use the plateau found by analyze_position_bias.py; 300 = every position separate)")
    p.add_argument("--debias", choices=("bias_tower", "none"), default="bias_tower",
                   help="bias_tower: train-only position-bias tower on the original pos (val/test are randomly ordered)")
    p.add_argument("--amp", choices=("auto", "bf16", "fp16", "none"), default="auto")
    p.add_argument("--device", default=None)
    p.add_argument("--seed", type=int, default=2026)
    # evaluation / stopping
    p.add_argument("--eval-every-steps", type=int, default=0, help="0 = once per epoch")
    p.add_argument("--patience", type=int, default=4, help="evaluations without improvement before stopping phase 1")
    # val fine-tune
    p.add_argument("--val-last-only", action=argparse.BooleanOptionalAction, default=True,
                   help="validation/holdout NDCG only on each user's NEWEST val feed (user_id, then timestamp): the test score is "
                        "computed that way. --no-val-last-only scores every val feed")
    p.add_argument("--val-ft-last-only", action="store_true",
                   help="phase-2 fine-tuning also uses only each user's newest val feed")
    p.add_argument("--val-ft-epochs", type=int, default=0, help="phase 2: fine-tune on val feeds (0 disables)")
    p.add_argument("--val-ft-lr", type=float, default=5e-5)
    p.add_argument("--val-ft-batch-size", type=int, default=64)
    p.add_argument("--val-holdout-fold", type=int, default=0, help="which residue of feed_id %% MOD is held out (cross-fitting: run once per fold 0..MOD-1)")
    p.add_argument("--val-ft-scope", choices=("all", "head"), default="all",
                   help="head: freeze encoders/experts, tune only gate + head + expert scores (less overfit on small val)")
    p.add_argument("--init-checkpoint", type=Path, default=None, help="phase-1 weights to start phase 2 from (default OUTPUT/model_best.pt)")
    p.add_argument("--val-ft-name", default="model_valft.pt", help="file name of the phase-2 checkpoint inside --output")
    p.add_argument("--val-holdout-mod", type=int, default=5,
                   help="hold out val feeds with feed_id %% MOD == 0 for honest phase-2 evaluation; 0 = train on all val, no eval")
    # data / infra
    p.add_argument("--item-stats", type=str, default=None, help="PREFIX of build_item_stats.py output; enables item-level prior features")
    p.add_argument("--hist-stats", type=str, default=None, help="PREFIX of build_hist_stats.py output; enables history-popularity features")
    p.add_argument("--disable-category-prior", action="store_true")
    p.add_argument("--feature-cache", type=Path, default=None,
                   help="DIR of the exact numeric-feature cache (feature_cache.py). Missing splits are built once, then every epoch/phase "
                        "reads features from disk instead of recomputing them and never touches item/hist-stats")
    p.add_argument("--history-store", type=Path, default=None,
                   help="causal expanded per-feed UserHistoryStore; used by numeric features and the reranker's history encoder")
    p.add_argument("--max-history", type=int, default=0,
                   help="the ranker sees only the newest N events of the --history-store history (0 = all stored events). "
                        "E.g. a 1024-event store with --max-history 500. Part of the feature-cache key; saved in the checkpoint")
    p.add_argument("--drop-feature-groups", nargs="*", default=[], metavar="GROUP",
                   help="neutralise groups of suspicious numeric features (zeroed after standardisation; the feature cache is "
                        "unchanged and can be reused): " + ", ".join(FEATURE_DROP_GROUPS))
    p.add_argument("--drop-features", nargs="*", default=[], metavar="NAME_OR_GLOB",
                   help="extra feature names or fnmatch patterns to neutralise, e.g. 'item_ctr_*' 'hist_sim_top3'")
    p.add_argument("--history-event-checkpoint", type=Path, default=None,
                   help="online mode only: cross-attention best.pt from pretrain_history_events.py")
    p.add_argument("--history-event-cache", type=Path, default=None,
                   help="offline cache root created by extract_history_event_embeddings.py; cached candidate vectors replace online encoder entirely")
    p.add_argument("--history-source-cache", type=Path, default=None,
                   help="offline cache root made by extract_history_event_embeddings.py from a checkpoint pretrained with "
                        "pretrain_history_events.py --target event_source; adds the last expert 'history_source'")
    p.add_argument("--feed-cache", type=Path, default=None,
                   help="feed-level cache root made by extract_feed_embeddings.py from a checkpoint pretrained with "
                        "pretrain_history_events.py --target category (shared query); adds the last expert 'feedcat'")
    p.add_argument("--future-expert", action="store_true",
                   help="add the last expert 'future' over the futpop_* columns (cross-user future popularity from "
                        "build_hist_stats.py --user-folds); warm-start from a ranker without it appends one gate block/logit")
    p.add_argument("--continuation-targets", type=Path, default=None,
                   help="legacy online auxiliary training targets; prefer --continuation-cache after standalone pretraining")
    p.add_argument("--continuation-cache", type=Path, default=None,
                   help="offline candidate-conditioned continuation cache (OOF train + full-train val/test); no encoder is instantiated")
    p.add_argument("--continuation-weight", type=float, default=0.05,
                   help="weight of auxiliary next-event-sequence loss; labels are never model inputs")
    p.add_argument("--continuation-pred-len", type=int, default=8)
    p.add_argument("--future-labels", type=Path, default=None,
                   help="directory made by future_event_labels.py: event_type/event_source of the positive recovered from "
                        "the user's later histories. Enables the auxiliary next-event / next-source heads (train split only)")
    p.add_argument("--future-event-weight", type=float, default=0.1, help="weight of the auxiliary next-event CE")
    p.add_argument("--future-source-weight", type=float, default=0.1, help="weight of the auxiliary next-source CE")
    p.add_argument("--init-ranker-checkpoint", type=Path, default=None,
                   help="warm-start from the existing ranker checkpoint; expands the old gate to include the new seventh expert")
    # out-of-fold training on train+val
    p.add_argument("--oof-folds", type=int, default=0,
                   help="K>=2: OOF mode. Train+val are ONE labelled pool split into K folds; fold k trains on the other K-1 folds of "
                        "train AND val, then scores its held-out feeds (OOF) and the test split. Caches are shared by all folds.")
    p.add_argument("--oof-fold", default="all", help="fold to run (0..K-1) or 'all' (sequentially; finished folds are skipped on restart)")
    p.add_argument("--oof-group", choices=("user", "feed"), default="user",
                   help="user: all feeds of a user (train and val) share a fold (no same-user leakage); feed: feed_id %% K")
    p.add_argument("--oof-val-repeat", type=int, default=1,
                   help="val feeds are the only ones with the test distribution: each epoch visits the training part of val this many times")
    p.add_argument("--oof-score-splits", nargs="+", choices=("train", "val"), default=["train", "val"],
                   help="which held-out splits to write OOF scores for")
    p.add_argument("--oof-eval-every-epochs", type=int, default=1,
                   help="monitor NDCG on the held-out val feeds every N epochs (0 = only after the last). Monitoring never selects a "
                        "checkpoint: the fold model is the EMA of the LAST step, so OOF scores stay honest")
    p.add_argument("--oof-no-test", action="store_true", help="do not score the test split")
    p.add_argument("--oof-final", choices=("last", "best_val", "best_oof"), default="last",
                   help="which checkpoint of a fold produces the full OOF/test scores. 'last' keeps OOF honest; best_* pick the "
                        "epoch on held-out data (best_val: held-out val, best_oof: sample of held-out train) -> slightly optimistic OOF")
    p.add_argument("--oof-train-monitor-feeds", type=int, default=20000,
                   help="every monitored epoch also scores this many (fixed random) held-out TRAIN feeds = per-epoch OOF estimate; 0 = off")
    p.add_argument("--oof-log-every", type=int, default=50, help="steps between TensorBoard/metrics.jsonl training records")
    p.add_argument("--oof-keep-epochs", type=int, default=0, help="keep only the newest N per-epoch checkpoints (0 = all); last/best_* are always kept")
    p.add_argument("--oof-tensorboard", action=argparse.BooleanOptionalAction, default=True, help="write TensorBoard events to OUTPUT/tb/fold*")
    p.add_argument("--oof-resume", action=argparse.BooleanOptionalAction, default=True,
                   help="continue an unfinished fold from foldK/resume.pt (epoch granularity)")
    p.add_argument("--oof-restart", action="store_true", help="discard an unfinished fold (resume state, logs, TB events) and start it again")
    p.add_argument("--oof-keep-resume", action="store_true", help="keep resume.pt (optimizer state, large) after a fold is finished")
    p.add_argument("--cache-workers", type=int, default=8, help="processes used to build a missing feature cache")
    p.add_argument("--max-train-feeds", type=int, default=0)
    p.add_argument("--max-val-feeds", type=int, default=0)
    p.add_argument("--max-steps-per-epoch", type=int, default=0)
    p.add_argument("--bucket-size", type=int, default=512)
    p.add_argument("--num-threads", type=int, default=8)
    p.add_argument("--num-workers", type=int, default=4)
    a = p.parse_args()
    if a.within_input != "none" and (a.hier_loss != "item" or not a.hier):
        p.error("--within-input needs --hier --hier-loss item (the category head needs the category-level features)")
    if a.hier_loss != "joint" and not a.hier:
        p.error("--hier-loss cat|item needs --hier")
    if a.history_event_checkpoint is not None and a.history_event_cache is not None:
        p.error("use either --history-event-checkpoint (online) or --history-event-cache (offline), not both")
    if a.oof_folds:
        if a.oof_folds < 2:
            p.error("--oof-folds must be >= 2")
        if str(a.oof_fold).lower() != "all" and not str(a.oof_fold).isdigit():
            p.error("--oof-fold must be an integer or 'all'")
        if a.init_ranker_checkpoint is not None:
            p.error("--init-ranker-checkpoint with --oof-folds would leak: that checkpoint has seen the held-out feeds")
        if a.val_ft_epochs:
            p.error("--val-ft-epochs does not apply in OOF mode (val is already part of the training pool)")
        if a.hier_loss != "joint":
            p.error("OOF mode scores the main head only (--hier-loss joint)")
    if a.continuation_targets is not None and a.continuation_cache is not None:
        p.error("use either legacy online --continuation-targets or offline --continuation-cache, not both")
    return a


def resolve_amp(args: argparse.Namespace, device: torch.device) -> tuple[bool, torch.dtype, bool, str]:
    if device.type != "cuda" or args.amp == "none":
        return False, torch.float32, False, "none"
    if args.amp == "bf16":
        return True, torch.bfloat16, False, "bf16"
    if args.amp == "fp16":
        return True, torch.float16, True, "fp16"
    if torch.cuda.is_bf16_supported():
        return True, torch.bfloat16, False, "bf16"
    return True, torch.float16, True, "fp16"


def feature_cache_dir(args, data_root: Path, split: str, category_stats) -> str | None:
    if not args.feature_cache:
        return None
    memo = args.__dict__.setdefault("_fc_dirs", {})
    if split not in memo:
        memo[split] = ensure_feature_cache(args.feature_cache, data_root, split, category_stats, args.item_stats,
                                           args.hist_stats, workers=args.cache_workers,
                                           history_store=args.history_store, history_max_events=args.max_history)
    return memo[split]


def make_loader(args, data_root: Path, split: str, *, shuffle: bool, seed: int, with_pos: bool, batch_size: int,
                category_stats, max_feeds: int = 0, fold_mod: int = 0, fold_keep=None, device: torch.device,
                feed_keep_ids=None, with_target: bool = True) -> DataLoader:
    ds = StreamingFeedBatchDataset(
        data_root=data_root, split=split, with_target=with_target, batch_size=batch_size, shuffle=shuffle, seed=seed,
        max_feeds=max_feeds, bucket_size=max(args.bucket_size if shuffle else 256, batch_size),
        category_stats=category_stats, with_pos=with_pos, fold_mod=fold_mod, fold_keep=fold_keep,
        feed_keep_ids=feed_keep_ids,
        item_stats=args.item_stats, hist_stats=args.hist_stats,
        feature_cache=feature_cache_dir(args, data_root, split, category_stats),
        continuation_targets=(str(args.continuation_targets) if split == "train" and args.continuation_targets else None),
        history_event_cache=(str(args.history_event_cache) if args.history_event_cache else None),
        history_source_cache=(str(args.history_source_cache) if args.history_source_cache else None),
        feed_cache=(str(args.feed_cache) if args.feed_cache else None),
        continuation_cache=(str(args.continuation_cache) if args.continuation_cache else None),
        history_store=(str(args.history_store) if args.history_store else None),
        history_max_events=args.max_history,
        future_event_labels=(str(args.future_labels) if split == "train" and args.future_labels else None),
    )
    kw = dict(dataset=ds, batch_size=None, num_workers=args.num_workers, collate_fn=identity_collate,
              pin_memory=(device.type == "cuda"))
    if args.num_workers > 0:
        kw["prefetch_factor"] = 2
    return DataLoader(**kw)


class EMA:
    """Exponential moving average of all float parameters; buffers (feature statistics) are copied."""
    def __init__(self, model: torch.nn.Module, decay: float):
        self.decay = decay
        self.model = copy.deepcopy(model).eval()
        for p in self.model.parameters():
            p.requires_grad_(False)
        self.updates = 0

    @torch.no_grad()
    def update(self, model: torch.nn.Module) -> None:
        self.updates += 1
        d = min(self.decay, (1 + self.updates) / (10 + self.updates))
        src = dict(model.named_parameters())
        for name, p in self.model.named_parameters():
            p.lerp_(src[name].detach(), 1.0 - d)
        for (_, b_e), (_, b_s) in zip(self.model.named_buffers(), model.named_buffers()):
            b_e.copy_(b_s)

    def load_from(self, model: torch.nn.Module) -> None:
        self.model.load_state_dict(model.state_dict())
        self.updates = 0


_UNSET = object()


@torch.no_grad()
def evaluate(model, args, data_root, device, amp_enabled, amp_dtype, category_stats, *, fold_mod=0, fold_keep=None,
             max_feeds=0, seed=0, desc="valid", split="val", feed_keep_ids=_UNSET) -> dict[str, Any]:
    """NDCG@30 of `model` on `split`. Default (split='val', feed_keep_ids unset) = the newest feed per user when
    --val-last-only is on, as before. OOF monitors pass explicit `split` / `feed_keep_ids`."""
    model.eval()
    if feed_keep_ids is _UNSET:
        feed_keep_ids = getattr(args, "_val_last_ids", None) if split == "val" else None
    loader = make_loader(args, data_root, split, shuffle=False, seed=seed, with_pos=False, batch_size=args.batch_size,
                         category_stats=category_stats, max_feeds=max_feeds, fold_mod=fold_mod, fold_keep=fold_keep,
                         device=device, feed_keep_ids=feed_keep_ids)
    ids, ms, nd, rnd = [], [], [], []
    heads = getattr(args, "_heads", None) or {}
    extra: dict[str, list] = {}
    for raw, meta in tqdm(loader, desc=desc, leave=False):
        batch = move_batch_to_device(raw, device)
        for key in ("continuation_targets", "aux_event", "aux_source", "positions"):   # training-only inputs (train split)
            batch.pop(key, None)
        mode = getattr(args, "hier_loss", "joint")
        with torch.autocast(device_type=device.type, dtype=amp_dtype, enabled=amp_enabled):
            if mode == "joint":
                scores = model(**batch)
            else:
                aux_out = model(**batch, return_aux=True)
        if mode == "joint":
            sc = scores.float().cpu().numpy()
            raw_sc = sc
        else:
            raw_sc = aux_out["cat_logp" if mode == "cat" else "within_logp"].float().cpu().numpy()
            # stage models are judged against an ORACLE for the other stage:
            #   cat : rank categories by P(category); inside a category the true positives go first   (oracle item choice)
            #   item: rank by P(item | category) among candidates of the categories that contain a positive, those categories first (oracle category)
            y_t = batch["targets"].float()
            if mode == "cat":
                sc = (aux_out["cat_logp"].float() + 1e-3 * y_t).cpu().numpy()
            else:
                cat_t = batch["categories"]
                has = ((cat_t.unsqueeze(2) == cat_t.unsqueeze(1)) & (y_t > 0.5).unsqueeze(1)).any(dim=2)      # candidate shares a category with a positive
                sc = (aux_out["within_logp"].float() + 100.0 * has.float()).cpu().numpy()
        for i, fm in enumerate(meta):
            m = len(fm["item_ids"])
            ids.append(fm["feed_id"]); ms.append(m)
            nd.append(ndcg_one(fm["target"], sc[i, :m], k=30))
            if heads:
                y_i = np.asarray(fm["target"], dtype=float)
                cl = heads["cat"].get(fm["feed_id"], fm["item_ids"]) if "cat" in heads else None
                wl = heads["item"].get(fm["feed_id"], fm["item_ids"]) if "item" in heads else None
                rr = heads["rerank"].get(fm["feed_id"], fm["item_ids"]) if "rerank" in heads else None
                c_i = batch["categories"][i, :m].cpu().numpy()
                for name, v in head_variants(mode, y_i, raw_sc[i, :m].astype(np.float64), c_i, cl, wl,
                                             args.head_lams, args.head_mus, args.head_topk, rr=rr).items():
                    extra.setdefault(name, []).append(ndcg_one(fm["target"], v, k=30))
            rnd.append(random_expected_ndcg(m, int(np.sum(fm["target"])), k=30))
    if not nd:
        raise RuntimeError("Validation produced no feeds")
    ms_a, nd_a, rnd_a = np.asarray(ms), np.asarray(nd), np.asarray(rnd)
    return {"ndcg": float(nd_a.mean()), "random": float(rnd_a.mean()), "feeds": len(nd), "candidates": int(ms_a.sum()),
            "by_length": length_report(ms_a, nd_a, rnd_a), "feed_ids": np.asarray(ids), "per_feed": nd_a, "lengths": ms_a,
            "heads": _head_report(extra, nd_a)}


def _head_report(extra: dict, nd_a: np.ndarray) -> dict:
    """name -> (mean NDCG, mean paired diff vs reference, SE). Reference: the model itself (joint) or the stage head scored alone, without oracle."""
    ref = np.asarray(extra["own head alone (no oracle)"]) if "own head alone (no oracle)" in extra else (
        np.asarray(extra["rerank alone"]) if "rerank alone" in extra else nd_a)
    out = {}
    for k, v in extra.items():
        v = np.asarray(v)
        d = v - ref if len(v) == len(ref) else None
        out[k] = (float(v.mean()), float(d.mean()) if d is not None else float("nan"),
                  float(d.std(ddof=1) / math.sqrt(len(d))) if d is not None and len(d) > 1 else float("nan"))
    return out


def make_scheduler(optimizer, total_steps: int, warmup_steps: int, floor: float = 0.1):
    warmup_steps = min(max(warmup_steps, 0), max(0, total_steps - 1))

    def lr_lambda(step: int) -> float:
        if warmup_steps and step < warmup_steps:
            return max(1e-3, (step + 1) / warmup_steps)
        progress = min(1.0, max(0.0, (step - warmup_steps) / max(1, total_steps - warmup_steps)))
        return floor + (1 - floor) * 0.5 * (1.0 + math.cos(math.pi * progress))
    return torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)


_LW_CACHE: dict = {}


def _feed_weights(candidate_mask, args):
    """Per-feed loss weights from --length-weights (json from analyze_length_shift.py): w[bin(m)] = p_target(m) / p_train(m)."""
    path = getattr(args, "length_weights", None)
    if not path:
        return None
    if path not in _LW_CACHE:
        meta = json.loads(Path(path).read_text(encoding="utf-8"))
        _LW_CACHE[path] = (torch.tensor(meta["edges"], dtype=torch.long), torch.tensor(meta["weights"], dtype=torch.float32))
    edges, w = _LW_CACHE[path]
    m = candidate_mask.sum(1).cpu()
    idx = torch.bucketize(m, edges, right=True).clamp(max=len(w) - 1)
    return w[idx].to(candidate_mask.device)


def train_step(model, batch, optimizer, scaler, scheduler, args, device, amp_enabled, amp_dtype, use_pos: bool):
    b = move_batch_to_device(batch, device)
    continuation_targets = b.pop("continuation_targets", None)
    aux_event = b.pop("aux_event", None)
    aux_source = b.pop("aux_source", None)
    if not use_pos:
        b.pop("positions", None)
    with torch.autocast(device_type=device.type, dtype=amp_dtype, enabled=amp_enabled):
        out = model(**b, return_aux=True)
        loss, parts = ranking_loss(out, b["targets"], b["candidate_mask"], aux_weight=args.aux_weight,
                                   pair_weight=args.pairwise_weight, matched_weight=args.matched_weight,
                                   matched_sigma=args.matched_sigma, matched_floor=args.matched_floor, hier_loss=args.hier_loss, feed_weights=_feed_weights(b["candidate_mask"], args), positions=b.get("positions"))
        for name, labels, logits_key, weight in (
                ("future_event", aux_event, "future_event_logits", args.future_event_weight),
                ("future_source", aux_source, "future_source_logits", args.future_source_weight)):
            # positives whose event/source was recovered from a later history; every other candidate is ignored
            if labels is None or logits_key not in out or weight <= 0:
                continue
            valid = (labels >= 0) & (b["targets"] > 0) & b["candidate_mask"]
            if valid.any():
                logits = out[logits_key].float()[valid]
                tgt = labels[valid]
                ce = torch.nn.functional.cross_entropy(logits, tgt)
                loss = loss + weight * ce
                parts[name] = float(ce.detach())
                parts[name + "_acc"] = float((logits.argmax(-1) == tgt).float().mean())
        continuation_loss = None
        if continuation_targets is not None and "continuation_logits" in out and args.continuation_weight > 0:
            logits = out["continuation_logits"].float()
            labels = continuation_targets.long()
            valid = labels > 0
            if valid.any():
                token_loss = torch.nn.functional.cross_entropy(
                    logits.reshape(-1, logits.shape[-1]), labels.reshape(-1),
                    ignore_index=0, reduction="none"
                ).view_as(labels)
                token_count = valid.sum(dim=(1, 2))
                feed_loss = token_loss.sum(dim=(1, 2)) / token_count.clamp_min(1)
                eligible_feeds = token_count > 0
                continuation_loss = feed_loss[eligible_feeds].mean()
                loss = loss + args.continuation_weight * continuation_loss
    if not torch.isfinite(loss):
        raise FloatingPointError(f"Non-finite loss: {loss.item()}")
    if scaler.is_enabled():
        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(model.parameters(), args.gradient_clip)
        scaler.step(optimizer)
        scaler.update()
    else:
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), args.gradient_clip)
        optimizer.step()
    scheduler.step()
    optimizer.zero_grad(set_to_none=True)
    with torch.no_grad():
        m = b["candidate_mask"].unsqueeze(-1).to(out["gates"].dtype)
        gate_mean = ((out["gates"].float() * m).sum((0, 1)) / m.sum().clamp_min(1)).cpu().numpy()
    if continuation_loss is not None:
        parts["continuation"] = float(continuation_loss.detach())
    return float(loss.detach()), parts, gate_mean


def describe(res: dict[str, Any]) -> str:
    txt = f"NDCG@30={res['ndcg']:.5f} (random {res['random']:.4f}, feeds {res['feeds']})"
    for k, (v, d, se) in (res.get("heads") or {}).items():
        txt += f"\n      heads | {k:32s} {v:.5f}  vs {"head alone" if "own head alone (no oracle)" in res["heads"] else ("rerank" if "rerank alone" in res["heads"] else "model")} {d:+.5f} +- {se:.5f}"
    return txt


def load_ranker_warm_start(model: torch.nn.Module, checkpoint_path: Path) -> dict[str, int]:
    """Load an older ranker into the expanded model, preserving all compatible experts.

    The only expected tensor shape changes are the first gate layer (one extra
    expert input block) and the final gate layer (one extra output logit).
    New continuation gate columns/row start at zero; its bias starts at -2 so
    the new expert enters softly instead of perturbing the old mixture at step 0.
    """
    payload = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    old = payload.get("model_state")
    if not isinstance(old, dict):
        raise ValueError(f"{checkpoint_path} has no model_state dictionary")
    old_cfg = payload.get("model_config") or {}
    current_cfg = getattr(model, "_warm_start_config", None)
    if current_cfg is not None:
        for name in ("d_model", "nhead", "candidate_layers", "history_layers", "cross_layers", "hier", "cat_arch", "within_input", "bias_arch"):
            if name in old_cfg and name in current_cfg and old_cfg[name] != current_cfg[name]:
                raise ValueError(f"Warm-start config mismatch for {name}: {old_cfg[name]!r} != {current_cfg[name]!r}")
        old_he = old_cfg.get("history_event_model_config")
        new_he = current_cfg.get("history_event_model_config")
        if old_he is not None and new_he is not None and old_he != new_he:
            raise ValueError("Warm-start checkpoint uses a different history-event pretrained checkpoint/config")
    new = model.state_dict()
    copied = 0
    expanded = 0
    for key, value in old.items():
        if key not in new:
            raise ValueError(f"Warm-start checkpoint has unexpected parameter {key!r}")
        target = new[key]
        if tuple(value.shape) == tuple(target.shape):
            new[key] = value
            copied += 1
            continue
        if key == "gate_net.0.weight" and value.ndim == target.ndim == 2 \
                and value.shape[0] == target.shape[0] and value.shape[1] < target.shape[1]:
            target.zero_()
            target[:, :value.shape[1]].copy_(value)
            new[key] = target
            expanded += 1
            continue
        if key == "gate_net.2.weight" and value.ndim == target.ndim == 2 \
                and value.shape[1] == target.shape[1] and value.shape[0] < target.shape[0]:
            target.zero_()
            target[:value.shape[0]].copy_(value)
            new[key] = target
            expanded += 1
            continue
        if key == "gate_net.2.bias" and value.ndim == target.ndim == 1 \
                and value.shape[0] < target.shape[0]:
            target.fill_(-2.0)
            target[:value.shape[0]].copy_(value)
            new[key] = target
            expanded += 1
            continue
        raise ValueError(
            f"Cannot warm-start {key}: checkpoint shape {tuple(value.shape)} "
            f"!= new model shape {tuple(target.shape)}"
        )
    missing = [k for k in new if k not in old]
    allowed = ("continuation_encoder.", "expert_continuation.", "expert_history_source.", "expert_future.", "expert_feedcat.", "feed_proj.", "future_trunk.", "future_event_out.",
               "future_source_out.", "hist_extension_emb.")
    allowed_exact = {"expert_norms.6.weight", "expert_norms.6.bias", "expert_score.6.weight", "expert_score.6.bias"}
    for new_expert in ("continuation", "history_source", "future", "feedcat"):          # appended experts: their norm/score layers are new
        if new_expert in getattr(model, "expert_names", ()):
            k = model.expert_names.index(new_expert)
            allowed_exact |= {f"expert_norms.{k}.weight", f"expert_norms.{k}.bias",
                              f"expert_score.{k}.weight", f"expert_score.{k}.bias"}
    unexpected_missing = [k for k in missing if not (k.startswith(allowed) or k in allowed_exact)]
    if unexpected_missing:
        raise ValueError("Warm-start is missing non-new parameters: " + ", ".join(unexpected_missing[:20]))
    model.load_state_dict(new, strict=True)
    return {"copied": copied, "expanded": expanded, "new": len(missing)}


# ===================================== out-of-fold training (train + val) =====================================
def _np_default(o: Any):
    if hasattr(o, "item"):
        return o.item()
    return str(o)


@torch.no_grad()
def score_to_parquet(model, args, data_root: Path, split: str, keep_ids, path: Path, device, amp_enabled, amp_dtype,
                     category_stats, last_ids=None) -> dict[str, Any]:
    """Score `split` (only feeds in keep_ids, or all) with `model` and stream (feed_id, item_id, score[, target, is_last])
    into `path`. Returns NDCG@30 sums so folds can be merged exactly. Uses the SAME caches/loader as training."""
    from oof_utils import ScoreWriter
    model.eval()
    with_target = split != "test"
    with_last = split == "val" and last_ids is not None
    loader = make_loader(args, data_root, split, shuffle=False, seed=0, with_pos=False, batch_size=args.batch_size,
                         category_stats=category_stats, device=device, feed_keep_ids=keep_ids, with_target=with_target)
    writer = ScoreWriter(path, with_target, with_last)
    nd, ms, rnd, last_flag = [], [], [], []
    for raw, meta in tqdm(loader, desc=f"score {split}", leave=False):
        batch = move_batch_to_device(raw, device)
        for key in ("continuation_targets", "aux_event", "aux_source", "positions"):   # training-only inputs
            batch.pop(key, None)
        with torch.autocast(device_type=device.type, dtype=amp_dtype, enabled=amp_enabled):
            sc = model(**batch)
        sc = sc.float().cpu().numpy()
        f_, i_, s_, t_, l_ = [], [], [], [], []
        for b, fm in enumerate(meta):
            n = len(fm["item_ids"])
            s = sc[b, :n].astype(np.float32)
            if not np.isfinite(s).all():
                raise FloatingPointError(f"Non-finite score in feed {fm['feed_id']}")
            f_.append(np.full(n, fm["feed_id"], dtype=np.int32)); i_.append(np.asarray(fm["item_ids"], dtype=np.int32)); s_.append(s)
            if with_target:
                y = np.asarray(fm["target"])
                t_.append(y.astype(np.int8))
                nd.append(ndcg_one(y, s, k=30)); ms.append(n); rnd.append(random_expected_ndcg(n, int(y.sum()), k=30))
            if with_last:
                j = int(np.searchsorted(last_ids, fm["feed_id"]))
                flag = bool(j < len(last_ids) and int(last_ids[j]) == int(fm["feed_id"]))
                l_.append(np.full(n, flag, dtype=bool)); last_flag.append(flag)
        writer.write(np.concatenate(f_), np.concatenate(i_), np.concatenate(s_),
                     np.concatenate(t_) if with_target else None, np.concatenate(l_) if with_last else None)
    rows = writer.close()
    out: dict[str, Any] = {"feeds": len(ms) if with_target else None, "rows": int(rows), "path": str(path)}
    if with_target and nd:
        nd_a, ms_a, rnd_a = np.asarray(nd), np.asarray(ms), np.asarray(rnd)
        out.update(feeds=int(nd_a.size), ndcg_sum=float(nd_a.sum()), ndcg=float(nd_a.mean()), random=float(rnd_a.mean()),
                   by_length=length_report(ms_a, nd_a, rnd_a))
        if with_last:
            lf = np.asarray(last_flag, dtype=bool)
            out.update(feeds_last=int(lf.sum()), ndcg_last_sum=float(nd_a[lf].sum()),
                       ndcg_last=float(nd_a[lf].mean()) if lf.any() else None)
    print(f"  scored {split}: {out.get('feeds')} feeds, {rows:,} rows"
          + (f", NDCG@30={out['ndcg']:.5f}" if "ndcg" in out else "")
          + (f", newest-feed-per-user NDCG@30={out['ndcg_last']:.5f}" if out.get("ndcg_last") is not None else ""), flush=True)
    return out


def _summarize_eval(prefix: str, res: dict[str, Any], last_ids=None) -> dict[str, Any]:
    """Flatten an evaluate() result into scalar columns. prefix 'val' (held-out val feeds; also the newest-feed-per-user
    subset) or 'oof' (sample of held-out train feeds)."""
    out: dict[str, Any] = {}
    if prefix == "val":
        out.update(val_all_ndcg=res["ndcg"], val_all_feeds=res["feeds"], val_random=res["random"], val_gain=res["ndcg"] - res["random"])
        if last_ids is not None:
            mask = np.isin(res["feed_ids"], last_ids)
            if mask.any():
                out.update(val_last_ndcg=float(res["per_feed"][mask].mean()), val_last_feeds=int(mask.sum()))
    else:
        out.update(oof_ndcg=res["ndcg"], oof_feeds=res["feeds"], oof_random=res["random"], oof_gain=res["ndcg"] - res["random"])
    for b in res.get("by_length", []):
        if isinstance(b, dict) and "bin" in b:
            out[f"{prefix}_len_{b['bin']}"] = b["ndcg"]
    return out


def _oof_signature(args, K: int) -> dict[str, Any]:
    keys = ("epochs", "lr", "weight_decay", "warmup_steps", "batch_size", "ema_decay", "seed", "oof_group", "oof_val_repeat",
            "d_model", "nhead", "max_train_feeds", "max_steps_per_epoch")
    return json.loads(json.dumps({**{k: getattr(args, k, None) for k in keys}, "folds": K}, default=str))


def run_oof(args, data_root: Path, device, amp_enabled, amp_dtype, scaler_enabled, category_stats, model_config,
            history_event_payload, make_payload, out_dir: Path, use_pos: bool) -> None:
    """K-fold out-of-fold training on the union of train and val, with full tracking.

    One fold assignment covers both splits (grouped by user by default). Fold k trains a fresh ranker on the other folds of
    train AND val (batches of one split at a time, interleaved: embedding tables/caches are per split). Feature / history-event /
    history-store / item-stat caches are read-only and shared by all folds and runs.

    Tracking (per fold, in OUTPUT/fold{k}/): train.log (time-stamped copy of stdout), metrics.jsonl (step + epoch records),
    epoch_metrics.csv, TensorBoard events in OUTPUT/tb/fold{k}, best.json, env.json, config.json.
    Checkpoints (inference payload, loadable by predict.py): epochs/epoch{N}.pt after EVERY epoch (EMA weights), last.pt,
    best_val.pt (best held-out-val NDCG@30), best_oof.pt (best NDCG on the held-out train sample), model_final.pt, plus resume.pt
    (full training state; an unfinished fold continues from it after a crash)."""
    from oof_tracking import tee_stdout
    with tee_stdout(out_dir / "oof_run.log"):
        try:
            _run_oof(args, data_root, device, amp_enabled, amp_dtype, scaler_enabled, category_stats, model_config,
                     history_event_payload, make_payload, out_dir, use_pos)
        except BaseException:
            print("[oof] FAILED:\n" + traceback.format_exc(), flush=True)
            raise


def _run_oof(args, data_root, device, amp_enabled, amp_dtype, scaler_enabled, category_stats, model_config,
             history_event_payload, make_payload, out_dir, use_pos) -> None:
    from oof_tracking import Best, Tracker, copy_atomic, prune_epoch_files, tee_stdout
    from oof_utils import feed_fold_table, interleave, split_ids, steps_for
    K = args.oof_folds
    folds = list(range(K)) if str(args.oof_fold).lower() == "all" else [int(args.oof_fold)]
    if any(not 0 <= f < K for f in folds):
        raise SystemExit(f"--oof-fold must be in [0, {K})")
    tables = {sp: feed_fold_table(data_root, sp, K, args.oof_group, args.seed) for sp in ("train", "val")}
    for sp, (feeds, fold) in tables.items():
        print(f"[oof] {sp}: {feeds.size:,} feeds; feeds per fold {np.bincount(fold, minlength=K).tolist()}", flush=True)
    val_last_all, _ = compute_last_feed_ids(data_root, "val")
    have_test = not args.oof_no_test and (data_root / "test" / "impressions").is_dir()
    if have_test:
        for name, root in (("history-event", args.history_event_cache), ("history-source", args.history_source_cache), ("feed", args.feed_cache)):
            if root is not None and not (Path(root).expanduser() / "test" / "meta.json").is_file():
                print(f"WARNING: {name} cache has no test split; test is NOT scored here (score it later with predict.py "
                      f"and the fold checkpoints)", flush=True)
                have_test = False
    if have_test:
        load_embedding_memmap(data_root / "test")
    all_args = {k: str(v) for k, v in vars(args).items() if not k.startswith("_")}
    json_write(out_dir / "oof_config.json", {"folds": K, "group": args.oof_group, "seed": args.seed, "epochs": args.epochs,
                                             "val_repeat": args.oof_val_repeat, "args": all_args})
    tb_root = out_dir / "tb" if args.oof_tensorboard else None
    bs = args.batch_size
    reps = max(1, args.oof_val_repeat)
    val_key_pref = "val_last_ndcg" if args.val_last_only else "val_all_ndcg"
    signature = _oof_signature(args, K)
    print(f"[oof] outputs in {out_dir}; TensorBoard: "
          + (f"tensorboard --logdir {tb_root}" if tb_root else "off") + f"; checkpoints: epochs/epoch*.pt, last.pt, best_val.pt, "
          f"best_oof.pt, model_final.pt (final scores from '{args.oof_final}')", flush=True)

    for k in folds:
        fold_dir = out_dir / f"fold{k}"
        ck_dir = fold_dir / "epochs"
        fold_dir.mkdir(parents=True, exist_ok=True)
        if (fold_dir / "DONE.json").is_file():
            print(f"[oof] fold {k}: DONE.json exists, skipping", flush=True)
            continue
        resume_path = fold_dir / "resume.pt"
        if args.oof_restart:
            for name in ("resume.pt", "best.json", "metrics.jsonl", "epoch_metrics.csv", "last.pt", "best_val.pt", "best_oof.pt", "model_final.pt"):
                (fold_dir / name).unlink(missing_ok=True)
            shutil.rmtree(ck_dir, ignore_errors=True)
            if tb_root is not None:
                shutil.rmtree(tb_root / f"fold{k}", ignore_errors=True)
        ck_dir.mkdir(parents=True, exist_ok=True)
        with tee_stdout(fold_dir / "train.log"):
            tracker = None
            try:
                train_ids, held_ids = {}, {}
                for sp, (feeds, fold) in tables.items():
                    train_ids[sp], held_ids[sp] = split_ids(feeds, fold, k)
                if args._val_ft_ids is not None:                    # --val-ft-last-only: train on the newest feed per user only
                    train_ids["val"] = np.intersect1d(train_ids["val"], args._val_ft_ids)
                n_tr = count_feeds(data_root, "train", feed_keep_ids=train_ids["train"])
                if args.max_train_feeds:
                    n_tr = min(n_tr, args.max_train_feeds)
                n_va = count_feeds(data_root, "val", feed_keep_ids=train_ids["val"])
                steps_per_epoch = steps_for(n_tr, bs) + steps_for(n_va * reps, bs)
                if args.max_steps_per_epoch:
                    steps_per_epoch = min(steps_per_epoch, args.max_steps_per_epoch)
                held_tr = held_ids["train"]
                rng = np.random.default_rng(args.seed + 5000 + k)
                oof_mon_ids = (np.sort(rng.choice(held_tr, size=min(args.oof_train_monitor_feeds, held_tr.size), replace=False))
                               if args.oof_train_monitor_feeds > 0 and held_tr.size else np.zeros(0, dtype=np.int64))
                print(f"\n[oof] ===== fold {k}/{K}: train feeds {n_tr:,} + val feeds {n_va:,} (x{reps}); held-out train {held_tr.size:,} "
                      f"(monitor sample {oof_mon_ids.size:,}), held-out val {held_ids['val'].size:,} =====", flush=True)

                set_seed(args.seed + 101 * k)
                model = AdaptiveSignalRanker(**model_config).to(device)
                model._warm_start_config = model_config
                if history_event_payload is not None:
                    model.load_history_event_checkpoint(history_event_payload)
                ema = EMA(model, args.ema_decay) if args.ema_decay > 0 else None
                scaler = torch.amp.GradScaler("cuda", enabled=scaler_enabled)
                optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay, betas=(0.9, 0.98))
                scheduler = make_scheduler(optimizer, steps_per_epoch * args.epochs, args.warmup_steps)

                start_epoch, gstep, elapsed_before, rows, best_state = 0, 0, 0.0, [], None
                if args.oof_resume and resume_path.is_file():
                    st = torch.load(resume_path, map_location=device, weights_only=False)
                    # if st.get("signature") != signature:
                        # raise SystemExit(f"fold {k}: resume.pt was written with different hyper-parameters "
                                        #  f"({st.get('signature')} vs {signature}); pass --oof-restart to start the fold again")
                    model.load_state_dict(st["model_state"])
                    if ema is not None and st.get("ema_state") is not None:
                        ema.model.load_state_dict(st["ema_state"]); ema.updates = int(st.get("ema_updates", ema.updates))
                    optimizer.load_state_dict(st["optimizer"]); scheduler.load_state_dict(st["scheduler"]); scaler.load_state_dict(st["scaler"])
                    start_epoch, gstep, elapsed_before = int(st["epoch"]), int(st["global_step"]), float(st["elapsed_s"])
                    rows, best_state = st["rows"], st["best"]
                    try:
                        random.setstate(st["rng"]["python"]); np.random.set_state(st["rng"]["numpy"]); torch.set_rng_state(st["rng"]["torch"].cpu())
                        if device.type == "cuda" and st["rng"].get("cuda") is not None:
                            torch.cuda.set_rng_state_all([x.cpu() for x in st["rng"]["cuda"]])
                    except Exception as exc:          # RNG restore is best-effort (dropout only)
                        print(f"[oof] note: could not restore RNG state ({exc})", flush=True)
                    del st
                    print(f"[oof] fold {k}: RESUMED after epoch {start_epoch}/{args.epochs} (global step {gstep})", flush=True)
                else:
                    for name in ("best.json", "metrics.jsonl", "epoch_metrics.csv"):     # stale files of an abandoned attempt
                        (fold_dir / name).unlink(missing_ok=True)
                    if tb_root is not None:
                        shutil.rmtree(tb_root / f"fold{k}", ignore_errors=True)
                tracker = Tracker(fold_dir, tb_root, k, rows=rows, resume_step=gstep if start_epoch else None)
                best = Best(fold_dir / "best.json", state=best_state if start_epoch else {})
                if start_epoch == 0:
                    json_write(fold_dir / "config.json", {"fold": k, "signature": signature, "model_config": model_config, "args": all_args})
                    env = {"torch": torch.__version__, "python": platform.python_version(), "numpy": np.__version__,
                           "device": str(device), "train_feeds": n_tr, "val_train_feeds": n_va, "steps_per_epoch": steps_per_epoch,
                           "parameters": int(sum(p.numel() for p in model.parameters()))}
                    if device.type == "cuda":
                        env.update(gpu=torch.cuda.get_device_name(device), cuda=torch.version.cuda)
                    json_write(fold_dir / "env.json", env)
                    tracker.text("config/args", "```\n" + json.dumps(all_args, indent=1) + "\n```")
                    tracker.text("config/model_config", "```\n" + json.dumps(model_config, indent=1, default=str) + "\n```")
                    print(f"[oof] fold {k}: {env['parameters']:,} parameters, {steps_per_epoch:,} steps/epoch", flush=True)

                started = time.time() - elapsed_before
                eval_model = None
                model.train()
                epochs_no_improve = 0
                for epoch in range(start_epoch, args.epochs):
                    def train_stream(e=epoch):
                        for raw, meta in make_loader(args, data_root, "train", shuffle=True, seed=args.seed + 1009 * e + 17 * k, with_pos=use_pos,
                                                     batch_size=bs, category_stats=category_stats, max_feeds=args.max_train_feeds,
                                                     device=device, feed_keep_ids=train_ids["train"]):
                            yield raw, meta

                    def val_stream(e=epoch):
                        for r in range(reps):
                            for raw, meta in make_loader(args, data_root, "val", shuffle=True, seed=args.seed + 7919 * (e * reps + r + 1) + k,
                                                         with_pos=False, batch_size=bs, category_stats=category_stats,
                                                         device=device, feed_keep_ids=train_ids["val"]):
                                yield raw, meta

                    stream = interleave({"train": train_stream, "val": val_stream},
                                        {"train": steps_for(n_tr, bs), "val": steps_for(n_va * reps, bs)}, seed=args.seed + 131 * epoch + k)
                    pbar = tqdm(total=n_tr + n_va * reps, desc=f"fold {k} epoch {epoch + 1}/{args.epochs}", unit="feed")
                    if device.type == "cuda":
                        torch.cuda.reset_peak_memory_stats(device)
                    epoch_t0 = win_t0 = time.time()
                    run_loss, n_steps, n_val_steps, feeds_seen = 0.0, 0, 0, 0
                    w_loss, w_n, w_feeds, w_parts, w_gate = 0.0, 0, 0, {}, None
                    for src, (raw, meta) in stream:
                        # val batches carry no `pos` (random-order shows): relevance only, no bias tower
                        loss, parts, gate_mean = train_step(model, raw, optimizer, scaler, scheduler, args, device, amp_enabled, amp_dtype,
                                                            use_pos and src == "train")
                        if ema is not None:
                            ema.update(model)
                        gstep += 1; n_steps += 1; n_val_steps += int(src == "val"); run_loss += loss
                        feeds_seen += len(meta); pbar.update(len(meta))
                        w_loss += loss; w_n += 1; w_feeds += len(meta)
                        for pk, pv in (parts or {}).items():
                            for sub, val in (pv.items() if isinstance(pv, dict) else [(None, pv)]):
                                if isinstance(val, (int, float)):
                                    key = pk if sub is None else f"{pk}/{sub}"
                                    w_parts[key] = w_parts.get(key, 0.0) + float(val)
                        if gate_mean is not None:
                            g = np.asarray(gate_mean, dtype=np.float64)
                            w_gate = g if w_gate is None else w_gate + g
                        if args.oof_log_every and gstep % args.oof_log_every == 0:
                            dt = max(time.time() - win_t0, 1e-9)
                            vals = {"train/loss": w_loss / w_n, "train/lr": optimizer.param_groups[0]["lr"],
                                    "train/val_batch_share": n_val_steps / n_steps, "perf/feeds_per_s": w_feeds / dt}
                            vals.update({f"train/parts/{pk}": pv / w_n for pk, pv in w_parts.items()})
                            if w_gate is not None:
                                names = list(EXPERT_NAMES) if len(EXPERT_NAMES) == len(w_gate) else [str(i) for i in range(len(w_gate))]
                                vals.update({f"train/gate/{n}": float(v) / w_n for n, v in zip(names, w_gate)})
                            if device.type == "cuda":
                                vals["perf/gpu_mem_gb"] = torch.cuda.max_memory_allocated(device) / 2 ** 30
                            tracker.scalars(vals, gstep)
                            pbar.set_postfix(loss=f"{w_loss / w_n:.4f}", val_batches=n_val_steps)
                            w_loss, w_n, w_feeds, w_parts, w_gate, win_t0 = 0.0, 0, 0, {}, None, time.time()
                        if args.max_steps_per_epoch and n_steps >= args.max_steps_per_epoch:
                            break
                    pbar.close()
                    if n_steps == 0:
                        raise RuntimeError("No training batches produced; check data root / fold assignment")
                    ep = epoch + 1
                    row: dict[str, Any] = {"fold": k, "epoch": ep, "global_step": gstep, "train_loss": run_loss / n_steps,
                                           "lr": optimizer.param_groups[0]["lr"], "feeds_per_s": feeds_seen / max(time.time() - epoch_t0, 1e-9),
                                           "elapsed_s": time.time() - started, "val_batches": n_val_steps}
                    eval_model = ema.model if ema is not None else model
                    monitor_due = ep == args.epochs or (args.oof_eval_every_epochs and ep % args.oof_eval_every_epochs == 0)
                    if monitor_due:
                        if held_ids["val"].size:
                            res = evaluate(eval_model, args, data_root, device, amp_enabled, amp_dtype, category_stats,
                                           desc="held-out val", split="val", feed_keep_ids=held_ids["val"])
                            row.update(_summarize_eval("val", res, val_last_all))
                        if oof_mon_ids.size:
                            res = evaluate(eval_model, args, data_root, device, amp_enabled, amp_dtype, category_stats,
                                           desc="OOF train sample", split="train", feed_keep_ids=oof_mon_ids)
                            row.update(_summarize_eval("oof", res))
                        model.train()
                    val_metric = row.get(val_key_pref, row.get("val_all_ndcg"))
                    imp_val = best.update("val", val_metric, ep, gstep)
                    imp_oof = best.update("oof", row.get("oof_ndcg"), ep, gstep)
                    row["best_val_so_far"] = best.state.get("val", {}).get("value")
                    row["best_oof_so_far"] = best.state.get("oof", {}).get("value")

                    # ---- checkpoints after EVERY epoch (inference payload = EMA weights, loadable by predict.py) ----
                    payload = make_payload(eval_model.state_dict(), float(val_metric) if val_metric is not None else float("nan"),
                                           f"oof_fold{k}_epoch{ep}")
                    payload.update({"oof_fold": k, "oof_folds": K, "epoch": ep, "global_step": gstep, "oof_metrics": row})
                    ep_path = ck_dir / f"epoch{ep:03d}.pt"
                    atomic_torch_save(payload, ep_path)
                    del payload
                    copy_atomic(ep_path, fold_dir / "last.pt")
                    if imp_val:
                        copy_atomic(ep_path, fold_dir / "best_val.pt")
                    if imp_oof:
                        copy_atomic(ep_path, fold_dir / "best_oof.pt")
                    tracker.epoch(row)
                    atomic_torch_save({"epoch": ep, "global_step": gstep, "elapsed_s": time.time() - started, "signature": signature,
                                       "model_state": model.state_dict(), "ema_state": ema.model.state_dict() if ema is not None else None,
                                       "ema_updates": ema.updates if ema is not None else 0, "optimizer": optimizer.state_dict(),
                                       "scheduler": scheduler.state_dict(), "scaler": scaler.state_dict(), "rows": tracker.rows, "best": best.state,
                                       "rng": {"python": random.getstate(), "numpy": np.random.get_state(), "torch": torch.get_rng_state(),
                                               "cuda": torch.cuda.get_rng_state_all() if device.type == "cuda" else None}}, resume_path)
                    removed = prune_epoch_files(ck_dir, args.oof_keep_epochs)
                    msg = (f"[fold {k} epoch {ep}/{args.epochs}] loss={row['train_loss']:.4f} lr={row['lr']:.2e} "
                           f"{row['feeds_per_s']:.0f} feeds/s")
                    if "val_all_ndcg" in row:
                        msg += (f" | held-out val NDCG@30 all={row['val_all_ndcg']:.5f}"
                                + (f" newest-per-user={row['val_last_ndcg']:.5f}" if "val_last_ndcg" in row else "")
                                + f" (random {row['val_random']:.4f})")
                    if "oof_ndcg" in row:
                        msg += f" | OOF train-sample NDCG@30={row['oof_ndcg']:.5f} (random {row['oof_random']:.4f})"
                    msg += (f" | saved {ep_path.name}, last.pt" + (", best_val.pt" if imp_val else "") + (", best_oof.pt" if imp_oof else "")
                            + (f"; pruned {removed}" if removed else ""))
                    print(msg, flush=True)
                    # if imp_val or imp_oof:
                    #     epochs_no_improve = 0
                    # else:
                    #     epochs_no_improve+=1
                    #     if epochs_no_improve > args.patience:
                    #         break

                # ---- final model of the fold -> full OOF + test scores ----
                final_name = args.oof_final
                final = ema.model if ema is not None else model
                if final_name != "last":
                    src_path = fold_dir / f"{final_name}.pt"
                    if src_path.is_file():
                        final = AdaptiveSignalRanker(**model_config).to(device)
                        final.load_state_dict(torch.load(src_path, map_location=device, weights_only=False)["model_state"])
                        print(f"[oof] fold {k}: scoring with {final_name}.pt (epoch {best.state.get(final_name.split('_')[1], {}).get('epoch')}). "
                              f"NOTE: the epoch was selected on held-out data, OOF scores are slightly optimistic", flush=True)
                    else:
                        print(f"WARNING: {src_path.name} does not exist (no monitor ran); scoring with the last epoch", flush=True)
                        final_name = "last"
                final.eval()
                metrics: dict[str, Any] = {"fold": k, "folds": K, "group": args.oof_group, "epochs": args.epochs, "train_feeds": n_tr,
                                           "val_train_feeds": n_va, "val_repeat": reps, "final_checkpoint": final_name,
                                           "best": best.state, "history": tracker.rows,
                                           "heldout_train_feeds": int(held_ids["train"].size), "heldout_val_feeds": int(held_ids["val"].size)}
                if (fold_dir / "model_final.pt").is_file():
                    (fold_dir / "model_final.pt").unlink()
                atomic_torch_save(make_payload(final.state_dict(), best.state.get("val", {}).get("value", float("nan")), f"oof_fold{k}_{final_name}"),
                                  fold_dir / "model_final.pt")
                for sp in args.oof_score_splits:
                    metrics[f"oof_{sp}"] = score_to_parquet(final, args, data_root, sp, held_ids[sp], fold_dir / f"oof_{sp}.parquet", device,
                                                            amp_enabled, amp_dtype, category_stats, last_ids=val_last_all if sp == "val" else None)
                if have_test:
                    metrics["test"] = score_to_parquet(final, args, data_root, "test", None, fold_dir / "test_scores.parquet", device,
                                                       amp_enabled, amp_dtype, category_stats)
                finals = {}
                for sp in ("train", "val"):
                    m = metrics.get(f"oof_{sp}") or {}
                    if m.get("ndcg") is not None:
                        finals[f"oof_final/{sp}_ndcg"] = m["ndcg"]
                    if m.get("ndcg_last") is not None:
                        finals[f"oof_final/{sp}_last_ndcg"] = m["ndcg_last"]
                tracker.scalars(finals, gstep, kind="final")
                json_write(fold_dir / "DONE.json", json.loads(json.dumps(metrics, default=_np_default)))
                if not args.oof_keep_resume:
                    resume_path.unlink(missing_ok=True)
                print(f"[oof] fold {k} finished in {(time.time() - started) / 60:.1f} min; artifacts in {fold_dir}", flush=True)
                del model, ema, optimizer, scheduler, final, eval_model        # free GPU memory before the next fold
                if device.type == "cuda":
                    torch.cuda.empty_cache()
            except BaseException:
                print(f"[oof] fold {k} FAILED:\n" + traceback.format_exc(), flush=True)
                raise
            finally:
                if tracker is not None:
                    tracker.close()
    print(f"[oof] done. Merge the folds with: python oof_merge.py --run {out_dir} --folds {K} --data {data_root}", flush=True)


def main() -> None:
    args = parse_args()
    dropped_names = resolve_dropped_features(args.drop_feature_groups, args.drop_features)
    dropped_indices = tuple(NUMERIC_FEATURE_NAMES.index(n) for n in dropped_names)
    if dropped_names:
        print(f"Neutralised numeric features ({len(dropped_names)}/{len(NUMERIC_FEATURE_NAMES)}): " + ", ".join(dropped_names), flush=True)
    if args.max_history < 0:
        raise SystemExit("--max-history must be >= 0")
    if args.max_history and args.history_store is None:
        raise SystemExit("--max-history needs --history-store (raw snapshots are not capped)")
    if args.d_model % args.nhead:
        raise SystemExit("--d-model must be divisible by --nhead")
    data_root = args.data.expanduser().resolve()
    history_store_root = args.history_store.expanduser().resolve() if args.history_store else None
    history_store_meta = None
    history_store_id = None
    if history_store_root is not None:
        from user_history_store import read_user_history_store_meta
        history_store_meta = read_user_history_store_meta(history_store_root)
        history_store_id = history_store_meta["store_id"]
        for split_name in ("train", "val"):
            if split_name not in history_store_meta.get("splits", {}):
                raise ValueError(f"UserHistoryStore does not contain required split={split_name!r}")
        print(f"Using UserHistoryStore id={history_store_id[:16]} max_events={history_store_meta['max_events']}"
              f" (ranker sees newest {args.max_history or 'all'})", flush=True)
        if args.max_history and args.max_history > int(history_store_meta["max_events"]):
            print(f"WARNING: --max-history {args.max_history} exceeds the store's max_events; no effect", flush=True)
    args._val_last_ids = None
    args._val_ft_ids = None
    if args.val_last_only or args.val_ft_last_only:
        last_ids, last_stats = compute_last_feed_ids(data_root, "val")
        print(f"Val newest-feed-per-user: {last_ids.size:,} of {last_stats['feeds']:,} feeds "
              f"({last_stats['users']:,} users; {last_stats['dropped']:,} older feeds dropped from scoring; "
              f"max feeds of one user {last_stats['max_feeds_per_user']})", flush=True)
        if args.val_last_only:
            args._val_last_ids = last_ids
        if args.val_ft_last_only:
            args._val_ft_ids = last_ids
    args._heads = {}
    if args.head_cat:
        args._heads["cat"] = HeadStore.from_parquet(args.head_cat.expanduser(), "cat")
    if args.rerank_scores:
        args._heads["rerank"] = HeadStore.from_parquet(args.rerank_scores.expanduser(), "rerank")
    if args.select_by == "rerank" and not (args.rerank_scores and args.hier_loss != "joint"):
        raise SystemExit("--select-by rerank needs --rerank-scores and --hier --hier-loss cat|item")
    if args.head_item:
        args._heads["item"] = HeadStore.from_parquet(args.head_item.expanduser(), "item")
    if args._heads:
        print(f"Plugged validation heads: {sorted(args._heads)} (val predictions must come from models trained WITHOUT val)", flush=True)
    out_dir = args.output.expanduser().resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    history_event_payload = None
    history_event_model_config = None
    history_event_cache_root = None
    history_source_cache_root = None
    history_source_embedding_dim = 0
    source_train = None
    feed_cache_root = None
    feed_embedding_dim = 0
    feed_train = None
    continuation_model_config = None
    continuation_cache_root = None
    continuation_embedding_dim = 0
    continuation_cache_meta = None
    if args.continuation_cache is not None:
        from continuation_cache import read_continuation_cache_config
        continuation_cache_root = args.continuation_cache.expanduser().resolve()
        cont_train = read_continuation_cache_config(continuation_cache_root, "train", require_complete=True)
        cont_val = read_continuation_cache_config(continuation_cache_root, "val", require_complete=True)
        if cont_train.get("model_config") != cont_val.get("model_config"):
            raise ValueError("Train and val continuation caches were created with different encoder configurations")
        if int(cont_train.get("embedding_dim", 0)) != int(cont_val.get("embedding_dim", 0)):
            raise ValueError("Train and val continuation cache dimensions differ")
        if cont_train.get("history_store_id") != history_store_id or cont_val.get("history_store_id") != history_store_id:
            raise ValueError("Continuation caches were extracted with a different UserHistoryStore")
        continuation_embedding_dim = int(cont_train["embedding_dim"])
        continuation_cache_meta = cont_train
        cont_test_meta_path = continuation_cache_root / "test" / "meta.json"
        if cont_test_meta_path.is_file():
            cont_test = read_continuation_cache_config(continuation_cache_root, "test", require_complete=True)
            if cont_test.get("model_config") != cont_train.get("model_config"):
                raise ValueError("Test continuation cache was created with a different encoder configuration")
            if cont_test.get("history_store_id") != history_store_id:
                raise ValueError("Test continuation cache was extracted with a different UserHistoryStore")
    if args.continuation_targets is not None:
        from continuation_targets import ContinuationTargetStore
        store = ContinuationTargetStore(args.continuation_targets)
        if store.meta.get("history_store_id") != history_store_id:
            raise ValueError(
                "Continuation targets were built with a different UserHistoryStore. "
                "Rebuild them with the same --history-store used by this ranker (or omit it everywhere)."
            )
        if store.targets.shape[1] != args.continuation_pred_len:
            raise ValueError(f"continuation target length {store.targets.shape[1]} != --continuation-pred-len {args.continuation_pred_len}")
        continuation_model_config = {"d_model": 128, "heads": 4, "history_layers": 2,
                                     "decoder_layers": 2, "max_len": 256,
                                     "pred_len": args.continuation_pred_len, "num_event_types": 256,
                                     "candidate_chunk": 16, "dropout": args.dropout,
                                     "embedding_scale": 1.0/64.0}
    if args.history_event_cache is not None:
        from history_event_cache import read_history_event_cache_config
        history_event_cache_root = args.history_event_cache.expanduser().resolve()
        cache_train = read_history_event_cache_config(history_event_cache_root, "train", require_complete=True)
        cache_val = read_history_event_cache_config(history_event_cache_root, "val", require_complete=True)
        if cache_train.get("model_config") != cache_val.get("model_config"):
            raise ValueError("train and val history-event caches were created by different encoder configurations")
        if cache_train.get("checkpoint_sha256") != cache_val.get("checkpoint_sha256"):
            raise ValueError("train and val history-event caches were created from different encoder checkpoints")
        # if cache_train.get("history_store_id") != history_store_id or cache_val.get("history_store_id") != history_store_id:
        #     raise ValueError(
        #         "History-event cache was extracted with a different UserHistoryStore. "
        #         "Rebuild it with the same --history-store used by the ranker (or omit the store everywhere)."
        #     )
        cache_test_dir = history_event_cache_root / "test" / "meta.json"
        if cache_test_dir.is_file():
            cache_test = read_history_event_cache_config(history_event_cache_root, "test", require_complete=True)
            # if cache_test.get("model_config") != cache_train.get("model_config") or cache_test.get("checkpoint_sha256") != cache_train.get("checkpoint_sha256"):
            #     raise ValueError("test history-event cache was created from a different encoder checkpoint/config")
            # if cache_test.get("history_store_id") != history_store_id:
                # raise ValueError("test history-event cache was extracted with a different UserHistoryStore")
        history_event_model_config = cache_train["model_config"]
    if args.history_source_cache is not None:
        from history_event_cache import read_history_event_cache_config
        history_source_cache_root = args.history_source_cache.expanduser().resolve()
        if history_event_cache_root is not None and history_source_cache_root == history_event_cache_root:
            raise ValueError("--history-source-cache must be a separate cache from --history-event-cache")
        source_train = read_history_event_cache_config(history_source_cache_root, "train", require_complete=True)
        source_val = read_history_event_cache_config(history_source_cache_root, "val", require_complete=True)
        if source_train.get("model_config") != source_val.get("model_config") \
                or source_train.get("checkpoint_sha256") != source_val.get("checkpoint_sha256"):
            raise ValueError("train and val history-source caches were created by different encoder checkpoints/configs")
        for split_name, meta_ in (("train", source_train), ("val", source_val)):
            if meta_.get("history_store_id") != history_store_id:
                raise ValueError(f"history-source cache ({split_name}) was extracted with a different UserHistoryStore")
        if (history_source_cache_root / "test" / "meta.json").is_file():
            source_test = read_history_event_cache_config(history_source_cache_root, "test", require_complete=True)
            if source_test.get("checkpoint_sha256") != source_train.get("checkpoint_sha256") \
                    or source_test.get("history_store_id") != history_store_id:
                raise ValueError("test history-source cache differs from train (checkpoint or UserHistoryStore)")
        label = source_train.get("pretrain_label")
        if label is None:
            print("WARNING: the history-source cache meta has no pretrain_label; make sure its checkpoint was "
                  "pretrained with --target event_source", flush=True)
        elif label != "event_source":
            raise ValueError(f"--history-source-cache was made from a checkpoint with label={label!r}, expected 'event_source'")
        if history_event_cache_root is not None and source_train.get("checkpoint_sha256") == cache_train.get("checkpoint_sha256"):
            raise ValueError("history-source cache and history-event cache come from the same encoder checkpoint")
        history_source_embedding_dim = int(source_train["embedding_dim"])
    if args.feed_cache is not None:
        from history_event_cache import read_feed_embedding_cache_meta
        feed_cache_root = args.feed_cache.expanduser().resolve()
        feed_train = read_feed_embedding_cache_meta(feed_cache_root, "train", require_complete=True)
        feed_val = read_feed_embedding_cache_meta(feed_cache_root, "val", require_complete=True)
        if feed_train.get("model_config") != feed_val.get("model_config") \
                or feed_train.get("checkpoint_sha256") != feed_val.get("checkpoint_sha256"):
            raise ValueError("train and val feed caches were created by different encoder checkpoints/configs")
        for split_name, meta_ in (("train", feed_train), ("val", feed_val)):
            if meta_.get("history_store_id") != history_store_id:
                raise ValueError(f"feed cache ({split_name}) was extracted with a different UserHistoryStore")
            if args.max_history and int(meta_.get("max_history_events", 0)) != int(args.max_history):
                print(f"NOTE: feed cache ({split_name}) used max_history_events={meta_.get('max_history_events')} while the "
                      f"ranker uses --max-history {args.max_history}", flush=True)
        if (feed_cache_root / "test" / "meta.json").is_file():
            feed_test = read_feed_embedding_cache_meta(feed_cache_root, "test", require_complete=True)
            if feed_test.get("checkpoint_sha256") != feed_train.get("checkpoint_sha256") \
                    or feed_test.get("history_store_id") != history_store_id:
                raise ValueError("test feed cache differs from train (checkpoint or UserHistoryStore)")
        feed_embedding_dim = int(feed_train["embedding_dim"])
    if history_event_cache_root is None and args.history_event_checkpoint is not None:
        event_path = args.history_event_checkpoint.expanduser().resolve()
        if not event_path.is_file():
            raise FileNotFoundError(event_path)
        history_event_payload = torch.load(event_path, map_location="cpu", weights_only=False)
        history_event_model_config = HistoryEventCandidateEncoder.config_from_checkpoint(history_event_payload)
    set_seed(args.seed)
    torch.set_num_threads(max(1, args.num_threads))
    device = torch.device(args.device or ("cuda" if torch.cuda.is_available() else "cpu"))
    amp_enabled, amp_dtype, scaler_enabled, amp_name = resolve_amp(args, device)

    load_embedding_memmap(data_root / "train"); load_embedding_memmap(data_root / "val")
    use_pos = args.debias == "bias_tower"
    if use_pos and not split_has_pos(data_root, "train"):
        print("WARNING: train has no 'pos' column; debiasing disabled", flush=True)
        use_pos = False
    train_total = count_feeds(data_root, "train")
    if args.max_train_feeds:
        train_total = min(train_total, args.max_train_feeds)
    category_stats = load_or_compute_category_stats(data_root, out_dir / "category_target_stats.json",
                                                    disabled=args.disable_category_prior)
    model_config = dict(d_model=args.d_model, nhead=args.nhead, candidate_layers=args.candidate_layers,
                        history_layers=args.history_layers, cross_layers=args.cross_layers, dropout=args.dropout,
                        time2vec_dim=args.time2vec_dim, expert_dropout=args.expert_dropout, pos_cap=args.pos_cap,
                        bias_arch=args.bias_arch, hier=args.hier, cat_arch=args.cat_arch, cat_layers=args.cat_layers, within_input=args.within_input, bias_context=tuple(c for c in args.bias_context.split(",") if c),
                        use_history_event_model=bool(history_event_model_config is not None),
                        history_event_model_config=history_event_model_config,
                        use_history_event_cache=bool(history_event_cache_root is not None),
                        future_head=bool(args.future_labels is not None),
                        dropped_numeric_features=list(dropped_indices),
                        use_history_source_cache=bool(history_source_cache_root is not None),
                        use_future_expert=bool(args.future_expert),
                        use_feed_cache=bool(feed_cache_root is not None),
                        feed_embedding_dim=feed_embedding_dim,
                        history_source_embedding_dim=history_source_embedding_dim,
                        # use_continuation_model=bool(continuation_model_config is not None),
                        # continuation_model_config=continuation_model_config,
                        # use_continuation_cache=bool(continuation_cache_root is not None),
                        # continuation_embedding_dim=continuation_embedding_dim
    )
    model = AdaptiveSignalRanker(**model_config).to(device)
    model._warm_start_config = model_config
    if history_event_payload is not None:
        model.load_history_event_checkpoint(history_event_payload)
    if args.init_ranker_checkpoint is not None:
        init_path = args.init_ranker_checkpoint.expanduser().resolve()
        if not init_path.is_file():
            raise FileNotFoundError(init_path)
        warm = load_ranker_warm_start(model, init_path)
        print(f"Warm-started ranker from {init_path}: {warm}", flush=True)
    print(
        f"Device={device}; AMP={amp_name}; features={len(NUMERIC_FEATURE_NAMES)}; "
        f"experts={model.expert_names}", flush=True
    )
    print(f"Parameters: {sum(p.numel() for p in model.parameters()):,}; train feeds={train_total:,}; pos-debias={use_pos}", flush=True)
    ema = EMA(model, args.ema_decay) if args.ema_decay > 0 else None
    scaler = torch.amp.GradScaler("cuda", enabled=scaler_enabled)

    def eval_model() -> torch.nn.Module:
        return ema.model if ema is not None else model

    def make_payload(state: dict, ndcg: float, tag: str) -> dict[str, Any]:
        return ({"model_state": state, "model_config": model_config,
                           "category_stats": category_stats, "item_stats": args.item_stats, "hist_stats": args.hist_stats, "ndcg_at_30": ndcg, "tag": tag,
                           "numeric_feature_names": list(NUMERIC_FEATURE_NAMES),
                           "history_event_checkpoint": str(args.history_event_checkpoint.expanduser().resolve()) if args.history_event_checkpoint else None,
                           "history_event_cache": str(history_event_cache_root) if history_event_cache_root else None,
                           "history_event_cache_checkpoint_sha256": cache_train.get("checkpoint_sha256") if history_event_cache_root else None,
                           "history_source_cache": str(history_source_cache_root) if history_source_cache_root else None,
                           "history_source_cache_checkpoint_sha256": source_train.get("checkpoint_sha256") if source_train else None,
                           "feed_cache": str(feed_cache_root) if feed_cache_root else None,
                           "feed_cache_checkpoint_sha256": feed_train.get("checkpoint_sha256") if feed_train else None,
                           "history_store": str(history_store_root) if history_store_root else None,
                           "history_store_id": history_store_id,
                           "history_max_events": int(args.max_history) if history_store_root else 0,
                           "dropped_numeric_feature_names": list(dropped_names),
                           "continuation_cache": str(continuation_cache_root) if continuation_cache_root else None,
                           "continuation_cache_model_config": continuation_cache_meta.get("model_config") if continuation_cache_meta else None})

    def ckpt(path: Path, res: dict[str, Any], tag: str) -> None:
        atomic_torch_save(make_payload(eval_model().state_dict(), res["ndcg"], tag), path)

    if args.oof_folds:      # ===================== out-of-fold training on train+val =====================
        del model, ema, scaler
        if device.type == "cuda":
            torch.cuda.empty_cache()
        run_oof(args, data_root, device, amp_enabled, amp_dtype, scaler_enabled, category_stats, model_config,
                history_event_payload, make_payload, out_dir, use_pos)
        return

    # ===================================== phase 1 =====================================
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay, betas=(0.9, 0.98))
    steps_per_epoch = max(1, math.ceil(train_total / args.batch_size))
    if args.max_steps_per_epoch:
        steps_per_epoch = min(steps_per_epoch, args.max_steps_per_epoch)
    scheduler = make_scheduler(optimizer, steps_per_epoch * args.epochs, args.warmup_steps)
    history: list[dict[str, Any]] = []
    best, best_step, stale, global_step, started = -1.0, 0, 0, 0, time.time()
    stop = False

    def run_eval(tag: str) -> bool:
        nonlocal best, best_step, stale
        res = evaluate(eval_model(), args, data_root, device, amp_enabled, amp_dtype, category_stats,
                       max_feeds=args.max_val_feeds, seed=global_step)
        model.train()
        rec = {"tag": tag, "step": global_step, "val_ndcg_at_30": res["ndcg"], "val_random": res["random"],
               "by_length": res["by_length"], "heads": res.get("heads"), "elapsed_s": time.time() - started}
        history.append(rec)
        print(f"[{tag}] step {global_step}: {describe(res)}", flush=True)
        crit = res["ndcg"]
        if args.select_by == "rerank":
            cands = {k: v[0] for k, v in res["heads"].items() if not k.startswith(("ref", "rerank alone", "own head"))}
            crit = max(cands.values())
            print(f"  selection metric (best rerank+head combination): {crit:.5f}  [{max(cands, key=cands.get)}]", flush=True)
        improved = crit > best + 1e-6
        if improved:
            best, best_step, stale = crit, global_step, 0
            ckpt(out_dir / "model_best.pt", res, tag)
            print(f"  saved model_best.pt", flush=True)
        else:
            stale += 1
        json_write(out_dir / "training_report.json", {"best_val_ndcg_at_30": best, "best_step": best_step,
                                                      "args": {k: str(v) for k, v in vars(args).items()},
                                                      "history": history})
        return stale > args.patience >= 0 and args.patience > 0

    model.train()
    for epoch in range(args.epochs):
        loader = make_loader(args, data_root, "train", shuffle=True, seed=args.seed + 1009 * epoch, with_pos=use_pos,
                             batch_size=args.batch_size, category_stats=category_stats,
                             max_feeds=args.max_train_feeds, device=device)
        pbar = tqdm(total=train_total, desc=f"train {epoch + 1}/{args.epochs}", unit="feed")
        run_loss, n_steps, gate_acc = 0.0, 0, 0.0
        aux_sum: dict[str, list[float]] = {}
        for raw, meta in loader:
            loss, parts, gate_mean = train_step(model, raw, optimizer, scaler, scheduler, args, device,
                                                amp_enabled, amp_dtype, use_pos)
            if ema is not None:
                ema.update(model)
            global_step += 1; n_steps += 1
            run_loss += loss; gate_acc = gate_acc + gate_mean
            for k in ("future_event", "future_event_acc", "future_source", "future_source_acc"):
                if k in parts:
                    aux_sum.setdefault(k, []).append(parts[k])
            pbar.update(len(meta))
            if n_steps % 50 == 0:
                g = gate_acc / n_steps
                aux_txt = {k: f"{np.mean(v[-200:]):.3f}" for k, v in aux_sum.items()}
                pbar.set_postfix(loss=f"{run_loss / n_steps:.4f}", gates=",".join(f"{x:.2f}" for x in g), **aux_txt)
            if args.eval_every_steps and global_step % args.eval_every_steps == 0:
                if run_eval(f"e{epoch + 1}"):
                    stop = True
                    break
            if args.max_steps_per_epoch and n_steps >= args.max_steps_per_epoch:
                break
        pbar.close()
        if n_steps == 0:
            raise RuntimeError("No training batches produced; check data root")
        print(f"epoch {epoch + 1}: train_loss={run_loss / n_steps:.4f}; mean gates {dict(zip(model.expert_names, np.round(gate_acc / n_steps, 3)))}", flush=True)
        if stop or run_eval(f"epoch{epoch + 1}"):
            break

    # ===================================== phase 2 =====================================
    if args.val_ft_epochs > 0:
        mod = args.val_holdout_mod
        fold = args.val_holdout_fold
        if mod and not 0 <= fold < mod:
            raise SystemExit("--val-holdout-fold must be in [0, MOD)")
        hold_keep = (fold,) if mod else None
        ft_keep = tuple(r for r in range(mod) if r != fold) if mod else None
        init_path = args.init_checkpoint or (out_dir / "model_best.pt")
        best_state = torch.load(init_path, map_location=device, weights_only=False)
        model.load_state_dict(best_state["model_state"])
        if ema is not None:
            ema.load_from(model)
        model.train()
        ft_total = count_feeds(data_root, "val", fold_mod=mod, fold_keep=ft_keep, feed_keep_ids=args._val_ft_ids)
        base_hold = None
        if mod:
            base_hold = evaluate(eval_model(), args, data_root, device, amp_enabled, amp_dtype, category_stats,
                                 fold_mod=mod, fold_keep=hold_keep, desc="holdout")
            model.train()
            print(f"[phase2 start] holdout {describe(base_hold)}", flush=True)
        if args.val_ft_scope == "head":
            keep = ("gate_net", "head.", "expert_score", "log_gate_temperature")
            for n_, p_ in model.named_parameters():
                p_.requires_grad_(n_.startswith(keep))
            print(f"val-ft scope=head: {sum(p.numel() for p in model.parameters() if p.requires_grad):,} trainable params", flush=True)
        opt2 = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=args.val_ft_lr, weight_decay=args.weight_decay, betas=(0.9, 0.98))
        steps2 = max(1, math.ceil(ft_total / args.val_ft_batch_size)) * args.val_ft_epochs
        sched2 = make_scheduler(opt2, steps2, warmup_steps=min(50, steps2 // 10), floor=0.2)
        ema2 = EMA(model, 0.99) if args.ema_decay > 0 else None
        best2 = base_hold["ndcg"] if base_hold else -1.0
        ft_hist = []
        print(f"Phase 2: fine-tuning on {ft_total:,} val feeds (holdout mod={mod})", flush=True)
        for ep in range(args.val_ft_epochs):
            loader = make_loader(args, data_root, "val", shuffle=True, seed=args.seed + 7919 * (ep + 1), with_pos=False,
                                 batch_size=args.val_ft_batch_size, category_stats=category_stats,
                                 fold_mod=mod, fold_keep=ft_keep, device=device, feed_keep_ids=args._val_ft_ids)
            tot, n = 0.0, 0
            for raw, meta in tqdm(loader, desc=f"val-ft {ep + 1}/{args.val_ft_epochs}"):
                loss, _, _ = train_step(model, raw, opt2, scaler, sched2, args, device, amp_enabled, amp_dtype, False)
                if ema2 is not None:
                    ema2.update(model)
                tot += loss; n += 1
            final_model = ema2.model if ema2 is not None else model
            if mod:
                res = evaluate(final_model, args, data_root, device, amp_enabled, amp_dtype, category_stats,
                               fold_mod=mod, fold_keep=hold_keep, desc="holdout")
                model.train()
                ft_hist.append({"epoch": ep + 1, "train_loss": tot / max(n, 1), "holdout_ndcg": res["ndcg"],
                                "by_length": res["by_length"]})
                print(f"[val-ft epoch {ep + 1}] loss={tot / max(n, 1):.4f} holdout {describe(res)} "
                      f"(before fine-tune: {base_hold['ndcg']:.5f})", flush=True)
                if res["ndcg"] > best2 + 1e-6:
                    best2 = res["ndcg"]
                    atomic_torch_save({"model_state": final_model.state_dict(), "model_config": model_config,
                                       "category_stats": category_stats, "item_stats": args.item_stats, "hist_stats": args.hist_stats, "ndcg_at_30": res["ndcg"],
                                       "tag": f"valft_epoch{ep + 1}", "numeric_feature_names": list(NUMERIC_FEATURE_NAMES),
                                       "history_event_checkpoint": str(args.history_event_checkpoint.expanduser().resolve()) if args.history_event_checkpoint else None,
                                       "history_event_cache": str(history_event_cache_root) if history_event_cache_root else None,
                                       "history_event_cache_checkpoint_sha256": cache_train.get("checkpoint_sha256") if history_event_cache_root else None,
                                       "history_source_cache": str(history_source_cache_root) if history_source_cache_root else None,
                                       "history_source_cache_checkpoint_sha256": source_train.get("checkpoint_sha256") if source_train else None,
                                       "feed_cache": str(feed_cache_root) if feed_cache_root else None,
                                       "feed_cache_checkpoint_sha256": feed_train.get("checkpoint_sha256") if feed_train else None,
                                       "history_store": str(history_store_root) if history_store_root else None,
                                       "history_store_id": history_store_id,
                                       "history_max_events": int(args.max_history) if history_store_root else 0,
                                       "dropped_numeric_feature_names": list(dropped_names),
                                       "continuation_cache": str(continuation_cache_root) if continuation_cache_root else None,
                                       "continuation_cache_model_config": continuation_cache_meta.get("model_config") if continuation_cache_meta else None},
                                      out_dir / args.val_ft_name)
                    print("  saved model_valft.pt", flush=True)
            else:
                atomic_torch_save({"model_state": final_model.state_dict(), "model_config": model_config,
                                   "category_stats": category_stats, "item_stats": args.item_stats, "hist_stats": args.hist_stats, "ndcg_at_30": float("nan"),
                                   "tag": f"valft_allval_epoch{ep + 1}", "numeric_feature_names": list(NUMERIC_FEATURE_NAMES),
                                   "history_event_checkpoint": str(args.history_event_checkpoint.expanduser().resolve()) if args.history_event_checkpoint else None,
                                   "history_event_cache": str(history_event_cache_root) if history_event_cache_root else None,
                                   "history_event_cache_checkpoint_sha256": cache_train.get("checkpoint_sha256") if history_event_cache_root else None,
                                   "history_source_cache": str(history_source_cache_root) if history_source_cache_root else None,
                                   "history_source_cache_checkpoint_sha256": source_train.get("checkpoint_sha256") if source_train else None,
                                   "feed_cache": str(feed_cache_root) if feed_cache_root else None,
                                   "feed_cache_checkpoint_sha256": feed_train.get("checkpoint_sha256") if feed_train else None,
                                   "history_store": str(history_store_root) if history_store_root else None,
                                   "history_store_id": history_store_id,
                                   "history_max_events": int(args.max_history) if history_store_root else 0,
                                   "dropped_numeric_feature_names": list(dropped_names),
                                   "continuation_cache": str(continuation_cache_root) if continuation_cache_root else None,
                                   "continuation_cache_model_config": continuation_cache_meta.get("model_config") if continuation_cache_meta else None},
                                  out_dir / args.val_ft_name)
                print(f"[val-ft epoch {ep + 1}] loss={tot / max(n, 1):.4f}; saved model_valft.pt (no holdout)", flush=True)
        json_write(out_dir / "valft_report.json", {"holdout_mod": mod, "holdout_before": None if base_hold is None else base_hold["ndcg"],
                                                   "best_holdout_after": best2 if mod else None, "epochs": ft_hist})
        if mod and not (out_dir / args.val_ft_name).exists():
            print("Fine-tuning did not beat the phase-1 model on the holdout; use model_best.pt", flush=True)

    print(f"Done. Best phase-1 val NDCG@30={best:.6f} at step {best_step}. Artifacts in {out_dir}", flush=True)


if __name__ == "__main__":
    main()
