#!/usr/bin/env python3
"""Does an item's embedding know its category?  Probe + pretrain a category encoder (item embedding -> category).

  python pretrain_item_category.py --data D --output runs/catenc [--device cuda] [--max-items 8000000] [--with-history]

1. Collects (item_id, embedding row, category) from the TRAIN candidate lists (optionally history events too), one row per distinct item.
   Reports how consistent item -> category is.
2. Probes, on items the model never saw, how much category information the 128-d item embedding carries:
     majority class | nearest centroid (cosine) | kNN (cosine) | linear softmax | MLP + cosine classifier
   on (a) a hash hold-out of train items and (b) COLD items: val candidates whose item_id never occurs in train (val has its own embedding table).
   Numbers: top-1/3/5 accuracy, macro accuracy over categories, #categories with accuracy >= 0.9 / >= 0.5 / < 0.2.
3. Saves the MLP encoder + category prototypes (cat_encoder.pt): contextual category embeddings learned from item content
   (prototype of every category = cosine-classifier weight row), reusable as features/initialisation later.
Interpretation: accuracy far above the majority/centroid level  => the category is (largely) encoded in the item embedding;
accuracy ~ majority level => the embedding is category-blind and category information must come from ids / behaviour.
"""
from __future__ import annotations
import argparse
import json
import math
import time
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import torch
import torch.nn as nn
import torch.nn.functional as F

from ranking_data import load_embedding_memmap, EMBED_DIM


def collect(parts, with_history: bool, max_items: int, tag: str) -> pd.DataFrame:
    cols = ["item_id", "item_id__embedding_idx", "category_id"]
    if with_history:
        cols += ["history__item_id", "history__item_id__embedding_idx", "history__category_id"]
    acc, n_seen = [], 0
    def flush(final=False):
        nonlocal acc
        if not acc:
            return
        df = pd.concat(acc, ignore_index=True).drop_duplicates("item_id")
        acc = [df]
    for i, p in enumerate(parts, 1):
        for rb in pq.ParquetFile(p).iter_batches(batch_size=4096, columns=cols):
            fl = lambda j: np.asarray(rb.column(j).flatten().to_numpy(zero_copy_only=False))
            parts_df = [pd.DataFrame({"item_id": fl(0).astype(np.int64), "emb": fl(1).astype(np.int64), "cat": fl(2).astype(np.int64)})]
            if with_history:
                parts_df.append(pd.DataFrame({"item_id": fl(3).astype(np.int64), "emb": fl(4).astype(np.int64), "cat": fl(5).astype(np.int64)}))
            acc.append(pd.concat(parts_df, ignore_index=True).drop_duplicates("item_id"))
            n_seen += len(acc[-1])
            if len(acc) > 200:
                flush()
        flush()
        print(f"  [{tag}] part {i}/{len(parts)}: {len(acc[0]):,} distinct items", flush=True)
        if len(acc[0]) >= max_items:
            break
    df = acc[0]
    df = df[(df.emb >= 0) & (df.item_id > 0)]
    return df.reset_index(drop=True)


def gather_emb(table: np.ndarray, idx: np.ndarray) -> np.ndarray:
    order = np.argsort(idx, kind="stable")           # sequential memmap access
    out = np.empty((len(idx), EMBED_DIM), dtype=np.int8)
    chunk = 1_000_000
    for s in range(0, len(idx), chunk):
        sel = order[s:s + chunk]
        out[sel] = np.asarray(table[idx[sel]]).astype(np.int8)
    return out


class Enc(nn.Module):
    def __init__(self, n_cls: int, hidden: int, dim: int, depth: int, dropout: float, linear: bool = False):
        super().__init__()
        if linear:
            self.body = nn.Identity(); d_in = EMBED_DIM; self.proj = nn.Identity()
            self.proto = nn.Parameter(torch.randn(n_cls, EMBED_DIM) * 0.02)
        else:
            layers, d = [], EMBED_DIM + 1
            for _ in range(depth):
                layers += [nn.Linear(d, hidden), nn.LayerNorm(hidden), nn.GELU(), nn.Dropout(dropout)]; d = hidden
            self.body = nn.Sequential(*layers); self.proj = nn.Linear(d, dim)
            self.proto = nn.Parameter(torch.randn(n_cls, dim) * 0.02)
        self.linear = linear
        self.scale = nn.Parameter(torch.tensor(20.0))

    def embed(self, x):                              # x: int8 -> float, scale 1/64, plus log-norm channel
        xf = x.float() / 64.0
        if self.linear:
            return xf
        nrm = torch.log1p(xf.norm(dim=-1, keepdim=True))
        return self.proj(self.body(torch.cat([xf, nrm], -1)))

    def forward(self, x):
        e = F.normalize(self.embed(x), dim=-1)
        return self.scale * e @ F.normalize(self.proto, dim=-1).T


def train_model(X, y, n_cls, dev, epochs, batch, lr, hidden, dim, depth, linear, seed, label):
    torch.manual_seed(seed)
    m = Enc(n_cls, hidden, dim, depth, 0.1, linear).to(dev)
    opt = torch.optim.AdamW(m.parameters(), lr=lr, weight_decay=1e-4)
    n = len(X); steps = epochs * math.ceil(n / batch); step = 0
    Xt, yt = torch.from_numpy(X), torch.from_numpy(y)
    t0 = time.time()
    for ep in range(epochs):
        perm = torch.randperm(n)
        m.train(); run = 0.0; k = 0
        for s in range(0, n, batch):
            idx = perm[s:s + batch]
            xb, yb = Xt[idx].to(dev, non_blocking=True), yt[idx].to(dev, non_blocking=True)
            for g in opt.param_groups:
                g["lr"] = lr * 0.5 * (1 + math.cos(math.pi * step / steps))
            loss = F.cross_entropy(m(xb), yb, label_smoothing=0.05)
            opt.zero_grad(set_to_none=True); loss.backward(); opt.step(); step += 1
            run += float(loss); k += 1
        print(f"  [{label}] epoch {ep + 1}/{epochs} loss {run / max(k, 1):.4f} [{time.time() - t0:.0f}s]", flush=True)
    return m.eval()


@torch.no_grad()
def predict_topk(score_fn, X, dev, batch=65536, k=5):
    out = []
    for s in range(0, len(X), batch):
        sc = score_fn(torch.from_numpy(X[s:s + batch]).to(dev))
        out.append(sc.topk(min(k, sc.shape[1]), dim=1).indices.cpu())
    return torch.cat(out).numpy()


def metrics(top, y, n_cls):
    ok1 = top[:, 0] == y
    ok3 = (top[:, :3] == y[:, None]).any(1); ok5 = (top[:, :5] == y[:, None]).any(1)
    cnt = np.bincount(y, minlength=n_cls); hit = np.bincount(y, weights=ok1, minlength=n_cls)
    pres = cnt >= 5
    per = hit[pres] / cnt[pres]
    return {"n": int(len(y)), "top1": float(ok1.mean()), "top3": float(ok3.mean()), "top5": float(ok5.mean()),
            "macro_top1": float(per.mean()) if pres.any() else float("nan"),
            "cats_eval": int(pres.sum()), "cats_acc>=0.9": int((per >= 0.9).sum()), "cats_acc>=0.5": int((per >= 0.5).sum()), "cats_acc<0.2": int((per < 0.2).sum())}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=Path, required=True); ap.add_argument("--output", type=Path, required=True)
    ap.add_argument("--max-items", type=int, default=8_000_000)
    ap.add_argument("--max-parts", type=int, default=0)
    ap.add_argument("--with-history", action="store_true", help="also use items that occur in users' histories (history__* columns)")
    ap.add_argument("--min-cat-items", type=int, default=20)
    ap.add_argument("--hold-frac", type=float, default=0.05)
    ap.add_argument("--hidden", type=int, default=1024); ap.add_argument("--dim", type=int, default=128); ap.add_argument("--depth", type=int, default=3)
    ap.add_argument("--epochs", type=int, default=8); ap.add_argument("--linear-epochs", type=int, default=3)
    ap.add_argument("--batch", type=int, default=4096); ap.add_argument("--lr", type=float, default=2e-3)
    ap.add_argument("--knn-train", type=int, default=1_000_000); ap.add_argument("--knn-k", type=int, default=20)
    ap.add_argument("--seed", type=int, default=2026)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    a = ap.parse_args()
    root = a.data.expanduser().resolve(); dev = torch.device(a.device); t0 = time.time()
    a.output.mkdir(parents=True, exist_ok=True)
    def parts(split):
        p = sorted((root / split / "impressions").glob("part-*.parquet"))
        return p[:a.max_parts] if a.max_parts else p

    tr = collect(parts("train"), a.with_history, a.max_items, "train")
    # item -> category consistency (by embedding row, the actual input of the probe)
    nun = tr.groupby("emb").cat.nunique()
    print(f"\n{len(tr):,} distinct train items; embedding rows shared by >1 category: {100 * (nun > 1).mean():.2f}%", flush=True)
    tr = tr.drop_duplicates("emb").reset_index(drop=True)
    cnt = tr.cat.value_counts()
    classes = cnt.index[cnt >= a.min_cat_items].to_numpy()
    cmap = pd.Series(np.arange(len(classes)), index=classes)
    tr["y"] = tr.cat.map(cmap).fillna(-1).astype(int)
    n_cls = len(classes)
    print(f"categories: {cnt.size:,} total, {n_cls:,} with >= {a.min_cat_items} items; items in dropped categories: {(tr.y < 0).sum():,}", flush=True)
    tr = tr[tr.y >= 0].reset_index(drop=True)
    emb_tr, _ = load_embedding_memmap(root / "train")
    X = gather_emb(emb_tr, tr.emb.to_numpy()); y = tr.y.to_numpy().astype(np.int64)
    print(f"embeddings gathered [{time.time() - t0:.0f}s]", flush=True)
    hold = (pd.util.hash_array(tr.item_id.to_numpy()) % 1000) < int(a.hold_frac * 1000)
    Xtr, ytr, Xho, yho = X[~hold], y[~hold], X[hold], y[hold]
    # cold items: val candidates never seen in train
    va = collect(parts("val"), False, 10 ** 9, "val")
    cold = va[~va.item_id.isin(set(tr.item_id.tolist()) | set())]
    cold = cold[cold.cat.isin(set(classes.tolist()))].drop_duplicates("emb")
    emb_va, _ = load_embedding_memmap(root / "val")
    Xco = gather_emb(emb_va, cold.emb.to_numpy()); yco = cold.cat.map(cmap).to_numpy().astype(np.int64)
    print(f"train items {len(Xtr):,} | hash hold-out {len(Xho):,} | cold val items (not in train, known category) {len(Xco):,} of {len(va):,} val items", flush=True)
    evalsets = {"hold-out": (Xho, yho)}
    if len(Xco) >= 50:
        evalsets["COLD val"] = (Xco, yco)

    results = {}
    def run(name, fn):
        results[name] = {}
        for k, (Xe, ye) in evalsets.items():
            results[name][k] = metrics(predict_topk(fn, Xe, dev), ye, n_cls)
        print(f"{name:22s} " + " | ".join(f"{k}: top1 {v['top1']:.3f} top3 {v['top3']:.3f} top5 {v['top5']:.3f} macro {v['macro_top1']:.3f} (cats acc>=.5: {v['cats_acc>=0.5']}/{v['cats_eval']})" for k, v in results[name].items()), flush=True)
    maj = int(np.bincount(ytr, minlength=n_cls).argmax())
    prior = torch.from_numpy(np.bincount(ytr, minlength=n_cls).astype(np.float32)).to(dev)
    run("majority class", lambda x: prior.unsqueeze(0).expand(len(x), -1))
    # centroid
    def norm(x): return F.normalize(x.float(), dim=-1)
    cent = torch.zeros(n_cls, EMBED_DIM, device=dev)
    for s in range(0, len(Xtr), 500_000):
        xb = norm(torch.from_numpy(Xtr[s:s + 500_000]).to(dev)); yb = torch.from_numpy(ytr[s:s + 500_000]).to(dev)
        cent.index_add_(0, yb, xb)
    cent = F.normalize(cent, dim=-1)
    run("nearest centroid", lambda x: norm(x) @ cent.T)
    # kNN
    rs = np.random.default_rng(a.seed); sub = rs.choice(len(Xtr), size=min(a.knn_train, len(Xtr)), replace=False)
    Kx = norm(torch.from_numpy(Xtr[sub]).to(dev)).half(); Ky = torch.from_numpy(ytr[sub]).to(dev)
    def knn(x):
        q = norm(x).half(); out = torch.zeros(len(q), n_cls, device=dev)
        for s in range(0, len(q), 2048):
            sim, ix = (q[s:s + 2048] @ Kx.T).float().topk(min(a.knn_k, len(Kx)), dim=1)
            out[s:s + 2048].scatter_add_(1, Ky[ix], torch.exp(sim * 10))
        return out
    run(f"kNN k={a.knn_k}", knn)
    del Kx
    lin = train_model(Xtr, ytr, n_cls, dev, a.linear_epochs, a.batch, a.lr, a.hidden, a.dim, a.depth, True, a.seed, "linear")
    run("linear (cos-softmax)", lambda x: lin(x))
    mlp = train_model(Xtr, ytr, n_cls, dev, a.epochs, a.batch, a.lr, a.hidden, a.dim, a.depth, False, a.seed, "mlp")
    run("MLP (cos-softmax)", lambda x: mlp(x))

    report = {"items_train": int(len(Xtr)), "n_classes": int(n_cls), "majority_share": float((ytr == maj).mean()), "results": results,
              "embedding_rows_multi_category_pct": float(100 * (nun > 1).mean()), "seconds": time.time() - t0}
    (a.output / "probe_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    torch.save({"classes": classes, "proto": F.normalize(mlp.proto.detach().cpu(), dim=-1), "state": mlp.state_dict(),
                "config": {"hidden": a.hidden, "dim": a.dim, "depth": a.depth, "n_cls": int(n_cls)}, "input_scale": 1 / 64.0,
                "category_counts": cnt.reindex(classes).to_numpy()}, a.output / "cat_encoder.pt")
    print(f"\nsaved {a.output}/probe_report.json and cat_encoder.pt [{time.time() - t0:.0f}s]")
    top = results["MLP (cos-softmax)"]
    for k, v in top.items():
        gain = v["top1"] / max(report["majority_share"], 1e-9)
        print(f"VERDICT [{k}]: MLP top1 {v['top1']:.3f} vs majority {report['majority_share']:.3f} (x{gain:.1f}) vs centroid {results['nearest centroid'][k]['top1']:.3f}")


if __name__ == "__main__":
    main()
