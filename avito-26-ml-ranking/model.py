from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from ranking_data import (
    CAT_CARDINALITY, CONTEXT_INDICES, NUMERIC_FEATURE_NAMES, EMBED_DIM, EVENT_CARDINALITY, FEATURE_GROUP_INDICES, GROUP_NAMES,
    NUM_NUMERIC_FEATURES, POS_CARDINALITY, SOURCE_CARDINALITY, HIST_LOG_NORM,
)
from history_event_encoder import HistoryEventCandidateEncoder

# extension_type of a history event in UserHistoryStore: 0 = own snapshot event, 1 = older event prepended after an
# aligned overlap, 2 = older event concatenated from a disjoint snapshot.
EXTENSION_CARDINALITY = 3
from continuation_encoder import ContinuationCandidateEncoder

EXPERT_NAMES = (*GROUP_NAMES, "all")  # baseline experts

from hierarchical_relative_attention import HierarchicalRelativeAttention,HierarchicalRelativeSelfAttention

class Time2Vec(nn.Module):
    """Time2Vec: one linear component plus learned sinusoidal components."""
    def __init__(self, out_dim: int):
        super().__init__()
        self.linear = nn.Linear(1, 1)
        self.periodic = nn.Linear(1, out_dim - 1)

    def forward(self, t: torch.Tensor) -> torch.Tensor:
        t = t.unsqueeze(-1)
        return torch.cat([self.linear(t), torch.sin(self.periodic(t))], dim=-1)


class SwiGLUFFN(nn.Module):
    def __init__(self, d_model: int, dropout: float = 0.1, expansion: float = 4.0):
        super().__init__()
        hidden = int((2.0 / 3.0) * expansion * d_model)
        self.w12 = nn.Linear(d_model, 2 * hidden, bias=False)
        self.w3 = nn.Linear(hidden, d_model, bias=False)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        gate, value = self.w12(x).chunk(2, dim=-1)
        return self.dropout(self.w3(F.silu(gate) * value))



class GatedSelfAttentionBlock(nn.Module):
    """Pre-LN self-attention with a learned elementwise output gate (no positional info added)."""
    def __init__(self, d_model: int, nhead: int, dropout: float, expansion: float = 4.0):
        super().__init__()
        self.norm1 = nn.LayerNorm(d_model)
        self.attn = nn.MultiheadAttention(d_model, nhead, dropout=dropout, batch_first=True)
        self.gate = nn.Linear(d_model, d_model)
        nn.init.constant_(self.gate.bias, -1.0)
        self.drop1 = nn.Dropout(dropout)
        self.norm2 = nn.LayerNorm(d_model)
        self.ffn = SwiGLUFFN(d_model, dropout=dropout, expansion=expansion)
        self.drop2 = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor, valid_mask: torch.Tensor) -> torch.Tensor:
        z = self.norm1(x)
        a, _ = self.attn(z, z, z, key_padding_mask=~valid_mask, need_weights=False)
        x = x + self.drop1(a * torch.sigmoid(self.gate(z)))
        x = x + self.drop2(self.ffn(self.norm2(x)))
        return x * valid_mask.unsqueeze(-1).to(x.dtype)

class RotaryMultiheadAttention(nn.Module):
    """Scaled-dot-product attention with interleaved RoPE on Q and K.

    Position ids are explicit so the same module supports history self-attention
    and candidate-to-history cross-attention without assigning an order to the
    candidate set.
    """
    def __init__(self, dim: int, num_heads: int, dropout: float = 0.1,
                 rope_theta: float = 10_000.0):
        super().__init__()
        if dim % num_heads:
            raise ValueError("dim must be divisible by num_heads")
        self.dim = int(dim)
        self.num_heads = int(num_heads)
        self.head_dim = self.dim // self.num_heads
        if self.head_dim % 2:
            raise ValueError(f"RoPE requires an even head_dim, got {self.head_dim}")
        self.dropout = float(dropout)
        self.q_proj = nn.Linear(dim, dim)
        self.k_proj = nn.Linear(dim, dim)
        self.v_proj = nn.Linear(dim, dim)
        self.out_proj = nn.Linear(dim, dim)
        inv_freq = 1.0 / (
            float(rope_theta) ** (torch.arange(0, self.head_dim, 2, dtype=torch.float32) / self.head_dim)
        )
        self.register_buffer("inv_freq", inv_freq, persistent=False)

    def _positions(self, positions: torch.Tensor, batch: int, length: int,
                   device: torch.device) -> torch.Tensor:
        positions = torch.as_tensor(positions, device=device, dtype=torch.long)
        if positions.ndim == 1:
            if positions.numel() != length:
                raise ValueError(f"Expected {length} positions, got {positions.numel()}")
            positions = positions.unsqueeze(0).expand(batch, -1)
        elif positions.shape != (batch, length):
            raise ValueError(f"positions must have shape [{batch},{length}]")
        return positions

    def _split(self, x: torch.Tensor) -> torch.Tensor:
        b, length, _ = x.shape
        return x.view(b, length, self.num_heads, self.head_dim).transpose(1, 2)

    def _rope(self, x: torch.Tensor, positions: torch.Tensor) -> torch.Tensor:
        b, _, length, _ = x.shape
        pos = self._positions(positions, b, length, x.device).float()
        angles = pos.unsqueeze(-1) * self.inv_freq.to(device=x.device).view(1, 1, -1)
        cos = angles.cos().to(x.dtype).unsqueeze(1)
        sin = angles.sin().to(x.dtype).unsqueeze(1)
        even, odd = x[..., 0::2], x[..., 1::2]
        return torch.stack((even * cos - odd * sin, even * sin + odd * cos), dim=-1).flatten(-2)

    def forward(self, query: torch.Tensor, key_value: torch.Tensor, *,
                q_positions: torch.Tensor, k_positions: torch.Tensor,
                key_padding_mask: torch.Tensor | None = None) -> torch.Tensor:
        b, q_len, _ = query.shape
        bk, k_len, _ = key_value.shape
        if b != bk:
            raise ValueError("query and key_value batch sizes differ")
        q = self._rope(self._split(self.q_proj(query)), q_positions)
        k = self._rope(self._split(self.k_proj(key_value)), k_positions)
        v = self._split(self.v_proj(key_value))
        mask = None
        if key_padding_mask is not None:
            if key_padding_mask.shape != (b, k_len):
                raise ValueError(f"key_padding_mask must have shape [{b},{k_len}]")
            # SDPA boolean masks use True for allowed keys (opposite to MHA padding masks).
            mask = (~key_padding_mask).unsqueeze(1).unsqueeze(1)
        out = F.scaled_dot_product_attention(
            q, k, v, attn_mask=mask,
            dropout_p=self.dropout if self.training else 0.0,
        )
        out = out.transpose(1, 2).contiguous().view(b, q_len, self.dim)
        return self.out_proj(out)


class GatedRotarySelfAttentionBlock(nn.Module):
    """Pre-LN gated history self-attention with RoPE positions."""
    def __init__(self, d_model: int, nhead: int, dropout: float, expansion: float = 4.0):
        super().__init__()
        self.norm1 = nn.LayerNorm(d_model)
        self.attn = RotaryMultiheadAttention(d_model, nhead, dropout=dropout)
        self.gate = nn.Linear(d_model, d_model)
        nn.init.constant_(self.gate.bias, -1.0)
        self.drop1 = nn.Dropout(dropout)
        self.norm2 = nn.LayerNorm(d_model)
        self.ffn = SwiGLUFFN(d_model, dropout=dropout, expansion=expansion)
        self.drop2 = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor, valid_mask: torch.Tensor,
                position_ids: torch.Tensor) -> torch.Tensor:
        z = self.norm1(x)
        a = self.attn(z, z, q_positions=position_ids, k_positions=position_ids,
                      key_padding_mask=~valid_mask)
        x = x + self.drop1(a * torch.sigmoid(self.gate(z)))
        x = x + self.drop2(self.ffn(self.norm2(x)))
        return x * valid_mask.unsqueeze(-1).to(x.dtype)


class GatedRotaryCrossAttentionBlock(nn.Module):
    """Unordered candidate queries attend to an ordered history using RoPE."""
    def __init__(self, d_model: int, nhead: int, dropout: float, expansion: float = 4.0):
        super().__init__()
        self.q_norm = nn.LayerNorm(d_model)
        self.kv_norm = nn.LayerNorm(d_model)
        self.attn = RotaryMultiheadAttention(d_model, nhead,dropout=dropout)
        self.gate = nn.Linear(d_model, d_model)
        nn.init.constant_(self.gate.bias, -1.0)
        self.drop1 = nn.Dropout(dropout)
        self.ff_norm = nn.LayerNorm(d_model)
        self.ffn = SwiGLUFFN(d_model, dropout=dropout, expansion=expansion)
        self.drop2 = nn.Dropout(dropout)

    def forward(self, candidates: torch.Tensor, history: torch.Tensor,
                candidate_mask: torch.Tensor, history_mask: torch.Tensor,
                history_positions: torch.Tensor) -> torch.Tensor:
        q = self.q_norm(candidates)
        kv = self.kv_norm(history)
        # Every candidate belongs to the same feed-time point. It receives the
        # same query position (1); history is newest-first at 0,-1,-2,... .
        # Thus relative RoPE distance encodes event age without candidate ordering.
        q_pos = torch.ones(candidates.shape[:2], dtype=torch.long, device=candidates.device)
        a = self.attn(q, kv, q_positions=q_pos, k_positions=history_positions,
                      key_padding_mask=~history_mask)
        candidates = candidates + self.drop1(a * torch.sigmoid(self.gate(q)))
        candidates = candidates + self.drop2(self.ffn(self.ff_norm(candidates)))
        return candidates * candidate_mask.unsqueeze(-1).to(candidates.dtype)


class GatedCrossAttentionBlock(nn.Module):
    """Candidate-query cross-attention to the encoded user-history sequence."""
    def __init__(self, d_model: int, nhead: int, dropout: float, expansion: float = 4.0):
        super().__init__()
        self.q_norm = nn.LayerNorm(d_model)
        self.kv_norm = nn.LayerNorm(d_model)
        self.attn = nn.MultiheadAttention(d_model, nhead, dropout=dropout, batch_first=True)
        self.gate = nn.Linear(d_model, d_model)
        nn.init.constant_(self.gate.bias, -1.0)
        self.drop1 = nn.Dropout(dropout)
        self.ff_norm = nn.LayerNorm(d_model)
        self.ffn = SwiGLUFFN(d_model, dropout=dropout, expansion=expansion)
        self.drop2 = nn.Dropout(dropout)

    def forward(self, candidates, history, candidate_mask, history_mask):
        q = self.q_norm(candidates)
        kv = self.kv_norm(history)
        a, _ = self.attn(q, kv, kv, key_padding_mask=~history_mask, need_weights=False)
        candidates = candidates + self.drop1(a * torch.sigmoid(self.gate(q)))
        candidates = candidates + self.drop2(self.ffn(self.ff_norm(candidates)))
        return candidates * candidate_mask.unsqueeze(-1).to(candidates.dtype)


class RunningStandardizer(nn.Module):
    """Per-feature standardisation whose statistics are estimated online during the first
    `warmup_batches` training batches and then frozen (stored in the checkpoint buffers)."""
    def __init__(self, n_features: int, warmup_batches: int = 300, clip: float = 6.0):
        super().__init__()
        self.warmup_batches = warmup_batches
        self.clip = clip
        self.register_buffer("n", torch.zeros((), dtype=torch.float64))
        self.register_buffer("s1", torch.zeros(n_features, dtype=torch.float64))
        self.register_buffer("s2", torch.zeros(n_features, dtype=torch.float64))
        self.register_buffer("batches", torch.zeros((), dtype=torch.long))

    def forward(self, x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        if self.training and int(self.batches) < self.warmup_batches:
            rows = x[mask].detach().double()
            if rows.shape[0] > 0:
                self.n += rows.shape[0]
                self.s1 += rows.sum(0)
                self.s2 += (rows * rows).sum(0)
            self.batches += 1
        n = self.n.clamp_min(1.0)
        mean = self.s1 / n
        var = (self.s2 / n - mean * mean).clamp_min(0.0)
        std = var.sqrt().clamp_min(1e-3)
        out = (x.float() - mean.float()) / std.float()
        return out.clamp(-self.clip, self.clip) * mask.unsqueeze(-1).to(out.dtype)


def mlp(d_in: int, d_hidden: int, d_out: int, dropout: float) -> nn.Sequential:
    return nn.Sequential(
        nn.Linear(d_in, d_hidden), nn.LayerNorm(d_hidden), nn.GELU(), nn.Dropout(dropout),
        nn.Linear(d_hidden, d_out),
    )


FEEDCAT_FEATURES = 4      # see AdaptiveSignalRanker.expert_feedcat


class AdaptiveSignalRanker(nn.Module):
    """Feed-level ranker with gated, adaptive selection among signal experts.

    Core experts: rel, ui, hist, cat, all. Optional experts are appended
    in order: history_event (online frozen encoder or offline cached vectors),
    trainable continuation, cached history_source (last). The continuation
    branch sees only h0 and candidate features; future sequences are loss labels
    outside forward(), never model inputs.
    A gate conditioned on the feed context (feed size, history richness, user) and on the
    candidate produces softmax weights over experts per candidate. The fused representation goes
    through a set-Transformer over the candidates (no positional info) and a feed-centred head.
    Every expert also emits its own score used for (a) the final weighted score and (b) an
    auxiliary loss, which keeps experts individually meaningful so the gate can pick among them.

    `positions` (train only) feed a position-bias tower: score_train = relevance + bias[pos].
    Val/test candidates are shown in random order, so inference uses relevance alone.
    """
    def __init__(self, d_model: int = 192, nhead: int = 6, candidate_layers: int = 2, history_layers: int = 2,
                 cross_layers: int = 2, dropout: float = 0.1, time2vec_dim: int = 16,
                 expert_dropout: float = 0.1, gate_temperature: float = 1.0, pos_cap: int = 300,
                 bias_arch: str = "pos", bias_context: tuple = ("m", "rel", "end", "gap"), hier: bool = False,
                 cat_arch: str = "pool", cat_layers: int = 2, within_input: str = "none",
                 use_history_event_model: bool = False,
                 history_event_model_config: dict | None = None,
                 use_history_event_cache: bool = False,
                 use_continuation_model: bool = False,
                 continuation_model_config: dict | None = None,
                 future_head: bool = False,
                 use_history_source_cache: bool = False,
                 history_source_embedding_dim: int = 0,
                 use_future_expert: bool = False,
                 use_feed_cache: bool = False,
                 feed_embedding_dim: int = 0,
                 dropped_numeric_features: tuple[int, ...] | list[int] = (),
                 pos_aux = True):
        super().__init__()
        self.hier = bool(hier)
        if cat_arch not in ("pool", "set"):
            raise ValueError("cat_arch must be pool|set")
        self.cat_arch = cat_arch
        if within_input not in ("none", "center", "z"):
            raise ValueError("within_input must be none|center|z")
        self.within_input = within_input
        if within_input != "none" and not hier:
            raise ValueError("within_input needs hier=True")
        if bias_arch not in ("pos", "ctx"):
            raise ValueError("bias_arch must be pos|ctx")
        self.bias_arch, self.bias_context = bias_arch, tuple(bias_context)
        # positions >= pos_cap (and unknown positions) share ONE bias bucket: the bias curve is assumed flat beyond the plateau
        self.pos_cap = int(min(max(pos_cap, 1), POS_CARDINALITY - 1))
        if d_model % nhead:
            raise ValueError("d_model must be divisible by nhead")
        self.d_model = d_model
        self.expert_dropout = expert_dropout
        self.use_history_event_model = bool(history_event_model_config is not None or use_history_event_model)
        if self.use_history_event_model and history_event_model_config is None:
            raise ValueError("use_history_event_model=True requires history_event_model_config")
        self.history_event_model_config = history_event_model_config
        self.use_history_event_cache = bool(use_history_event_cache)
        if self.use_history_event_cache and not self.use_history_event_model:
            raise ValueError("use_history_event_cache=True requires use_history_event_model=True")
        if self.use_history_event_model:
            self.history_event_embedding_dim = int(history_event_model_config.get("d_model", 0))
            if self.history_event_embedding_dim <= 0:
                raise ValueError("history_event_model_config must contain a positive d_model")
            self.history_event_encoder = None if self.use_history_event_cache else HistoryEventCandidateEncoder(history_event_model_config)
        else:
            self.history_event_embedding_dim = 0
            self.history_event_encoder = None
        self.use_continuation_model = bool(continuation_model_config is not None or use_continuation_model)
        if self.use_continuation_model and not self.use_history_event_model:
            raise ValueError("The continuation branch is the seventh expert and requires the existing history_event sixth expert")
        if self.use_continuation_model and continuation_model_config is None:
            raise ValueError("use_continuation_model=True requires continuation_model_config")
        self.continuation_model_config = continuation_model_config
        # Offline-cached candidate-conditioned vectors of a SECOND history encoder pretrained with
        # pretrain_history_events.py --target event_source (predicts the target event's source). Always the LAST expert,
        # so a ranker without it can be warm-started by appending one gate block/logit.
        self.use_history_source_cache = bool(use_history_source_cache)
        self.history_source_embedding_dim = int(history_source_embedding_dim) if self.use_history_source_cache else 0
        if self.use_history_source_cache and self.history_source_embedding_dim <= 0:
            raise ValueError("use_history_source_cache=True requires a positive history_source_embedding_dim")
        # Dedicated expert over the cross-user "future" popularity columns (futpop_*, ranking_data.FUTPOP_*). Always the very
        # LAST expert (after history_source), so older checkpoints warm-start by appending one gate block/logit.
        self.use_future_expert = bool(use_future_expert)
        # Feed-level cached vector of extract_feed_embeddings.py (pretrain_history_events.py --target category: shared query,
        # no target-item information) with the predicted next-category distribution. The very LAST expert ("feedcat").
        self.use_feed_cache = bool(use_feed_cache)
        self.feed_embedding_dim = int(feed_embedding_dim) if self.use_feed_cache else 0
        if self.use_feed_cache and self.feed_embedding_dim <= 0:
            raise ValueError("use_feed_cache=True requires a positive feed_embedding_dim")
        # numeric columns neutralised before every expert and the gate (see ranking_data.FEATURE_DROP_GROUPS)
        self.dropped_numeric_features = tuple(int(i) for i in dropped_numeric_features)
        keep = torch.ones(NUM_NUMERIC_FEATURES)
        if self.dropped_numeric_features:
            keep[list(self.dropped_numeric_features)] = 0.0
        self.register_buffer("numeric_keep", keep, persistent=False)
        names = list(EXPERT_NAMES)
        if self.use_history_event_model:
            names.append("history_event")
        if self.use_continuation_model:
            names.append("continuation")
        if self.use_history_source_cache:
            names.append("history_source")
        if self.use_future_expert:
            names.append("future")
        if self.use_feed_cache:
            names.append("feedcat")
        self.expert_names = tuple(names)
        self.num_experts = len(self.expert_names)
        self.register_buffer("idx_all", torch.arange(NUM_NUMERIC_FEATURES), persistent=False)
        for g in GROUP_NAMES:
            self.register_buffer(f"idx_{g}", torch.tensor(FEATURE_GROUP_INDICES[g], dtype=torch.long), persistent=False)
        self.register_buffer("idx_future", torch.tensor([i for i, n in enumerate(NUMERIC_FEATURE_NAMES) if n.startswith("futpop_")],
                                                        dtype=torch.long), persistent=False)
        self.register_buffer("idx_ctx", torch.tensor(CONTEXT_INDICES, dtype=torch.long), persistent=False)
        _cc = torch.ones(NUM_NUMERIC_FEATURES, dtype=torch.bool); _cc[torch.tensor(CONTEXT_INDICES, dtype=torch.long)] = False
        self.register_buffer("center_cols", _cc, persistent=False)      # all non-context columns may be made category-relative
        n_ctx = len(CONTEXT_INDICES)

        self.standardizer = RunningStandardizer(NUM_NUMERIC_FEATURES)
        self.item_vector_proj = nn.Linear(EMBED_DIM, d_model)
        self.user_vector_proj = nn.Linear(EMBED_DIM, d_model)
        self.interaction_proj = nn.Linear(EMBED_DIM, d_model)
        self.category_emb = nn.Embedding(CAT_CARDINALITY, d_model, padding_idx=0)
        self.ctx_proj = nn.Linear(n_ctx, d_model)

        n_rel, n_ui, n_hist, n_cat,n_pop = (len(FEATURE_GROUP_INDICES[g]) for g in GROUP_NAMES)
        self.expert_rel = mlp(n_rel + n_ctx, d_model, d_model, dropout)
        self.expert_ui = mlp(n_ui + n_ctx + 3 * d_model, d_model, d_model, dropout)
        self.expert_hist_in = mlp(n_hist + n_ctx + d_model, d_model, d_model, dropout)
        self.expert_cat = mlp(n_cat + n_ctx + d_model, d_model, d_model, dropout)
        self.expert_pop = mlp(n_pop + n_ctx + d_model, d_model, d_model, dropout)
        self.expert_all = mlp(NUM_NUMERIC_FEATURES, d_model, d_model, dropout)
        if self.use_future_expert:
            n_fut = int(self.idx_future.numel())
            if n_fut == 0:
                raise ValueError("use_future_expert=True but the numeric feature list has no futpop_* columns")
            self.expert_future = mlp(n_fut + n_ctx + d_model, d_model, d_model, dropout)
        if self.use_history_event_model:
            # In cache mode the large pretrained backbone is not instantiated at all.
            # Only the lightweight trainable projection over cached d_model vectors remains.
            self.expert_history_event = mlp(
                self.history_event_embedding_dim, d_model, d_model, dropout
            )
        if self.use_continuation_model:
            self.continuation_encoder = ContinuationCandidateEncoder(continuation_model_config)
            self.expert_continuation = mlp(
                self.continuation_encoder.d_model, d_model, d_model, dropout
            )
        if self.use_history_source_cache:
            self.expert_history_source = mlp(self.history_source_embedding_dim, d_model, d_model, dropout)
        if self.use_feed_cache:
            # per candidate: [projected feed vector, candidate category embedding, 4 features of log P(next category = its
            # category) (value, gap to the feed's best candidate category, probability, rank share), feed context]
            self.feed_proj = nn.Sequential(nn.LayerNorm(self.feed_embedding_dim), nn.Linear(self.feed_embedding_dim, d_model))
            self.expert_feedcat = mlp(2 * d_model + FEEDCAT_FEATURES + n_ctx, d_model, d_model, dropout)
        self.expert_norms = nn.ModuleList([nn.LayerNorm(d_model) for _ in range(self.num_experts)])
        self.expert_score = nn.ModuleList([nn.Linear(d_model, 1) for _ in range(self.num_experts)])

        # ---- user history encoder (ordered, newest first) ------------------------------
        self.hist_vector_proj = nn.Linear(EMBED_DIM, d_model)
        self.hist_category_emb = nn.Embedding(CAT_CARDINALITY, d_model, padding_idx=0)
        self.hist_event_emb = nn.Embedding(EVENT_CARDINALITY, d_model, padding_idx=0)
        self.hist_source_emb = nn.Embedding(SOURCE_CARDINALITY, d_model, padding_idx=0)
        # Zero-initialised: without extension info (or in an old checkpoint) the history encoder is unchanged.
        self.hist_extension_emb = nn.Embedding(EXTENSION_CARDINALITY, d_model)
        nn.init.zeros_(self.hist_extension_emb.weight)
        self.time2vec = Time2Vec(time2vec_dim)
        self.time2vec_proj = nn.Linear(time2vec_dim, d_model, bias=False)
        self.empty_history = nn.Parameter(torch.zeros(1, 1, d_model))
        self.history_in_norm = nn.LayerNorm(d_model)
        self.history_blocks = nn.ModuleList([
            GatedRotarySelfAttentionBlock(d_model, nhead, dropout) for _ in range(history_layers)
        ])
        self.cross_blocks = nn.ModuleList([
            GatedRotaryCrossAttentionBlock(d_model, nhead, dropout) for _ in range(cross_layers)
        ])

        self.pos_head = (nn.Sequential(nn.Linear(3 * d_model, d_model), nn.LayerNorm(d_model), nn.GELU(), nn.Linear(d_model, 1))
                         if pos_aux else None)

        if self.hier:
            # hierarchical softmax: P(item) = P(category | feed, user) * P(item | category). The category head sees the pooled
            # representation of the category's candidates (+ category embedding, user, count/share); the item logits are normalised
            # inside their category only.
            if cat_arch == "pool":
                self.cat_head = mlp(3 * d_model + 2, d_model, 1, dropout)
            else:
                # category-level set model: one TOKEN per distinct category of the feed (item evidence aggregated per category:
                # mean / max / logsumexp of the item scores, expert scores, rel and hist features + mean hidden state + category embedding + user),
                # a transformer over the category tokens, and an additive learned multiple of the category mass logsumexp(item scores).
                self.n_ev = 1 + self.num_experts + n_rel + n_hist
                tok_in = 3 * d_model + 2 * self.n_ev + 3
                self.cat_tok = nn.Sequential(nn.LayerNorm(tok_in), nn.Linear(tok_in, d_model), nn.GELU(), nn.Dropout(dropout), nn.Linear(d_model, d_model))
                self.cat_blocks = nn.ModuleList([GatedSelfAttentionBlock(d_model, nhead, dropout) for _ in range(cat_layers)])
                self.cat_out = mlp(d_model, d_model, 1, dropout)
                self.cat_lse_w = nn.Parameter(torch.tensor(1.0))
        # ---- gate over experts ----------------------------------------------------------
        gate_input_dim = 3 * d_model + d_model * int(self.use_history_event_model) + d_model * int(self.use_continuation_model) \
            + d_model * int(self.use_history_source_cache) + d_model * int(self.use_future_expert) \
            + d_model * int(self.use_feed_cache)
        self.gate_net = nn.Sequential(
            nn.Linear(gate_input_dim, d_model), nn.GELU(), nn.Linear(d_model, self.num_experts),
        )
        self.log_gate_temperature = nn.Parameter(torch.tensor(math.log(gate_temperature)))

        # ---- set transformer over candidates + head --------------------------------------
        self.fuse_norm = nn.LayerNorm(d_model)
        self.candidate_blocks = nn.ModuleList([GatedSelfAttentionBlock(d_model, nhead, dropout) for _ in range(candidate_layers)])
        self.head = nn.Sequential(
            nn.Linear(3 * d_model, d_model), nn.LayerNorm(d_model), nn.GELU(), nn.Dropout(dropout),
            nn.Linear(d_model, d_model // 2), nn.GELU(), nn.Linear(d_model // 2, 1),
        )
        # Auxiliary "next event / next source" heads (training-only task): from the candidate's final representation they
        # predict the event_type and event_source of the positive's interaction, which is recovered from later histories
        # (future_event_labels.py). Not used for scoring; the labels are never inputs.
        self.future_head = bool(future_head)
        if self.future_head:
            self.future_trunk = nn.Sequential(nn.Linear(3 * d_model, d_model), nn.LayerNorm(d_model), nn.GELU(),
                                              nn.Dropout(dropout))
            self.future_event_out = nn.Linear(d_model, EVENT_CARDINALITY)
            self.future_source_out = nn.Linear(d_model, SOURCE_CARDINALITY)
        self.pos_bias = nn.Embedding(POS_CARDINALITY, 1)
        nn.init.zeros_(self.pos_bias.weight)
        if bias_arch == "ctx":
            # context-conditioned bias tower: bias = pos_bias[pos] + MLP(pos_emb, feed-level context). Only propensity-type context
            # (feed length, pos/m, history length, optionally category) -- never f1..f5 or item features, so it cannot absorb relevance.
            self.bias_pos_emb = nn.Embedding(POS_CARDINALITY, 16)
            n_in = 16 + sum({"m": 1, "rel": 2, "hist": 1, "cat": 8, "end": 3, "gap": 3, "over": 2}[c] for c in self.bias_context)
            if "cat" in self.bias_context:
                self.bias_cat_emb = nn.Embedding(CAT_CARDINALITY, 8)
            self.bias_mlp = nn.Sequential(nn.Linear(n_in, 64), nn.GELU(), nn.Linear(64, 32), nn.GELU(), nn.Linear(32, 1))
            nn.init.zeros_(self.bias_mlp[-1].weight); nn.init.zeros_(self.bias_mlp[-1].bias)
        with torch.no_grad():
            self.empty_history.normal_(mean=0.0, std=0.02)
            for emb in (self.category_emb, self.hist_category_emb, self.hist_event_emb, self.hist_source_emb):
                emb.weight[0].zero_()

    def train(self, mode: bool = True):
        """Keep an online pretrained feature extractor frozen and in inference mode."""
        super().train(mode)
        if self.history_event_encoder is not None:
            self.history_event_encoder.eval()
        return self

    def load_history_event_checkpoint(self, checkpoint: dict) -> None:
        if not self.use_history_event_model:
            raise RuntimeError("Ranker was constructed without the history-event expert")
        if self.use_history_event_cache or self.history_event_encoder is None:
            raise RuntimeError("This ranker uses cached history-event embeddings; the online checkpoint must not be loaded")
        self.history_event_encoder.load_checkpoint(checkpoint)
        self.history_event_encoder.eval()

    # ------------------------------------------------------------------------------------
    def _cat_set(self, x, cat_e, user_b, s_item, expert_scores, x_num, cm, same):
        """Category-level logits. Returns (B,M) logits, equal for all items of a category (gathered back from the category slots)."""
        bsz, m, d = x.shape
        ar = torch.arange(m, device=x.device)
        rep_pos = torch.where(same, ar.view(1, 1, m).expand(bsz, m, m), torch.full((1, 1, 1), m, device=x.device, dtype=torch.long)).amin(-1)   # first item of the category
        rep = cm & (rep_pos == ar.unsqueeze(0))
        order = torch.argsort((~rep).to(torch.int8), dim=1, stable=True)
        n_slots = max(int(rep.sum(1).max().item()), 1)
        sel = order[:, :n_slots]
        tok_mask = rep.gather(1, sel)
        slot = torch.argsort(order, dim=1).gather(1, rep_pos.clamp(max=m - 1))                  # category slot of every item
        slot = torch.where(cm, slot, torch.full_like(slot, n_slots))                              # padding -> dummy slot
        cmf = cm.unsqueeze(-1).float()
        ev = torch.cat([s_item.float().unsqueeze(-1), expert_scores.float(), x_num.index_select(-1, self.idx_rel).float(),
                        x_num.index_select(-1, self.idx_hist).float()], -1)                           # (B,M,n_ev)
        fe = ev.shape[-1]
        idx_e = slot.unsqueeze(-1).expand(-1, -1, fe)
        cnt = torch.zeros(bsz, n_slots + 1, device=x.device).scatter_add(1, slot, cm.float())
        mean = torch.zeros(bsz, n_slots + 1, fe, device=x.device).scatter_add(1, idx_e, ev * cmf) / cnt.clamp_min(1).unsqueeze(-1)
        mx = torch.zeros(bsz, n_slots + 1, fe, device=x.device).scatter_reduce(1, idx_e, ev, "amax", include_self=False)
        e0 = torch.exp(ev[..., 0] - mx[..., 0].gather(1, slot)) * cm.float()
        lse = mx[..., 0] + torch.log(torch.zeros(bsz, n_slots + 1, device=x.device).scatter_add(1, slot, e0).clamp_min(1e-20))
        pooled = torch.zeros(bsz, n_slots + 1, d, device=x.device).scatter_add(1, slot.unsqueeze(-1).expand(-1, -1, d), x.float() * cmf) / cnt.clamp_min(1).unsqueeze(-1)
        k = slice(0, n_slots)
        g = lambda t: t.gather(1, sel.unsqueeze(-1).expand(-1, -1, t.shape[-1])).float()
        m_cnt = cm.sum(1, keepdim=True).clamp_min(1).float()
        tok = torch.cat([g(cat_e), g(user_b), pooled[:, k], mean[:, k], mx[:, k], lse[:, k].unsqueeze(-1),
                         torch.log(cnt[:, k]).clamp_min(0).unsqueeze(-1), (cnt[:, k] / m_cnt).unsqueeze(-1)], -1)
        tok = self.cat_tok(tok.to(x.dtype)) * tok_mask.unsqueeze(-1).to(x.dtype)
        for blk in self.cat_blocks:
            tok = blk(tok, tok_mask)
        c = self.cat_out(tok).squeeze(-1).float() + self.cat_lse_w * lse[:, k]                   # (B,n_slots)
        return c.gather(1, slot.clamp(max=n_slots - 1))

    # ------------------------------------------------------------------------------------
    def _encode_history(self, hist_vecs, hist_categories, hist_events, hist_sources, history_mask, hist_extension=None):
        bsz, hist_len = history_mask.shape
        # Newest event is position 0; older events move into negative positions.
        # No learned absolute-position table, so the sequence can exceed 256.
        hist_positions = -torch.arange(hist_len, device=hist_vecs.device, dtype=torch.long)
        pos_b = torch.arange(hist_len, device=hist_vecs.device).unsqueeze(0).expand(bsz, -1)
        age = torch.log1p(pos_b.to(torch.float32)) / HIST_LOG_NORM          # log scale, ~[0, 1] up to 1024 events
        h = (
            self.hist_vector_proj(hist_vecs)
            + self.hist_category_emb(hist_categories.clamp(0, CAT_CARDINALITY - 1))
            + self.hist_event_emb(hist_events.clamp(0, EVENT_CARDINALITY - 1))
            + self.hist_source_emb(hist_sources.clamp(0, SOURCE_CARDINALITY - 1))
            + self.time2vec_proj(self.time2vec(age))
        )
        if hist_extension is not None:
            h = h + self.hist_extension_emb(hist_extension.clamp(0, EXTENSION_CARDINALITY - 1).long())
        empty_rows = ~history_mask.any(dim=1)
        safe_mask = history_mask.clone()
        if empty_rows.any():
            safe_mask[empty_rows, 0] = True
            h = h.clone()
            h[empty_rows, 0:1] = self.empty_history.expand(int(empty_rows.sum().item()), 1, -1).to(h.dtype)
        h = self.history_in_norm(h) * safe_mask.unsqueeze(-1).to(h.dtype)
        for block in self.history_blocks:
            h = block(h, safe_mask, hist_positions)
        return h, safe_mask, hist_positions

    def forward(
        self,
        item_vecs: torch.Tensor,
        categories: torch.Tensor,
        numeric: torch.Tensor,
        candidate_mask: torch.Tensor,
        user_vecs: torch.Tensor,
        hist_vecs: torch.Tensor,
        hist_categories: torch.Tensor,
        hist_events: torch.Tensor,
        hist_sources: torch.Tensor,
        history_mask: torch.Tensor,
        targets: torch.Tensor | None = None,
        positions: torch.Tensor | None = None,
        return_aux: bool = False,
        item_emb_present: torch.Tensor | None = None,
        hist_emb_present: torch.Tensor | None = None,
        history_event_embeddings: torch.Tensor | None = None,
        hist_extension: torch.Tensor | None = None,
        history_source_embeddings: torch.Tensor | None = None,
        feed_embeddings: torch.Tensor | None = None,
        feed_cat_logp: torch.Tensor | None = None,
    ):
        del targets  # never an input feature
        cm = candidate_mask
        cmf = cm.unsqueeze(-1)
        x_num = self.standardizer(numeric, cm)                       # (B,M,F) float32
        if self.dropped_numeric_features:
            x_num = x_num * self.numeric_keep.to(x_num.dtype)
        if self.within_input != "none":
            # within-category feature set: everything that is constant inside a category (category priors, history-category shares, ...)
            # cancels in log P(item | category) and can only add noise, so every non-context feature is made category-relative
            # (x - category mean [, / category std]); category-constant columns become exactly 0. Feed-level context stays as is.
            same_c = ((categories.unsqueeze(2) == categories.unsqueeze(1)) & cm.unsqueeze(1) & cm.unsqueeze(2)).to(x_num.dtype)
            n_cc = same_c.sum(-1, keepdim=True).clamp_min(1.0)
            mu = torch.matmul(same_c, x_num) / n_cc
            xc = x_num - mu
            if self.within_input == "z":
                var = (torch.matmul(same_c, x_num * x_num) / n_cc - mu * mu).clamp_min(0.0)
                xc = xc / (var.sqrt() + 0.1)
            x_num = torch.where(self.center_cols, xc, x_num) * cm.unsqueeze(-1).to(x_num.dtype)
        dt = item_vecs.dtype if item_vecs.dtype != torch.float64 else torch.float32
        ctx = x_num.index_select(-1, self.idx_ctx)                   # (B,M,n_ctx)
        user_p = self.user_vector_proj(user_vecs)                    # (B,d)
        item_p = self.item_vector_proj(item_vecs)                    # (B,M,d)
        inter_p = self.interaction_proj(item_vecs * user_vecs.unsqueeze(1))
        cat_e = self.category_emb(categories.clamp(0, CAT_CARDINALITY - 1))
        user_b = user_p.unsqueeze(1).expand_as(item_p)

        def grp(g: str) -> torch.Tensor:
            return x_num.index_select(-1, getattr(self, f"idx_{g}"))

        h_rel = self.expert_rel(torch.cat([grp("rel"), ctx], -1))
        h_ui = self.expert_ui(torch.cat([grp("ui"), ctx, item_p, user_b, inter_p], -1))
        h_hist0 = self.expert_hist_in(torch.cat([grp("hist"), ctx, item_p], -1))
        h_cat = self.expert_cat(torch.cat([grp("cat"), ctx, cat_e], -1))
        h_pop = self.expert_pop(torch.cat([grp("pop"), ctx, cat_e], -1))
        h_all = self.expert_all(x_num)

        hist_enc, safe_hmask, history_positions = self._encode_history(
            hist_vecs, hist_categories, hist_events, hist_sources, history_mask, hist_extension
        )
        h_hist = h_hist0 * cmf.to(h_hist0.dtype)
        for block in self.cross_blocks:
            h_hist = block(h_hist, hist_enc, cm, safe_hmask, history_positions)

        experts = [h_rel, h_ui, h_hist, h_cat,h_pop, h_all]
        if self.use_history_event_model:
            if self.use_history_event_cache:
                if history_event_embeddings is None:
                    raise ValueError("This ranker requires pre-extracted history_event_embeddings from the split cache")
                expected = (*cm.shape, self.history_event_embedding_dim)
                if tuple(history_event_embeddings.shape) != expected:
                    raise ValueError(f"history_event_embeddings shape {tuple(history_event_embeddings.shape)} != {expected}")
                # Cache is stored as fp16 on disk / CPU; cast to the ordinary model
                # input dtype so both AMP and full-fp32 training paths work.
                event_z = history_event_embeddings.to(dtype=item_vecs.dtype)
            else:
                if item_emb_present is None or hist_emb_present is None:
                    raise ValueError(
                        "The online history-event expert requires item_emb_present and hist_emb_present"
                    )
                if self.history_event_encoder is None:
                    raise RuntimeError("Online history-event encoder was not initialized")
                ext_kw = {} if hist_extension is None else {"history_extension_type": hist_extension}
                event_z = self.history_event_encoder(
                    **ext_kw,
                    history_vecs=hist_vecs,
                    history_categories=hist_categories,
                    history_events=hist_events,
                    history_sources=hist_sources,
                    history_mask=history_mask,
                    history_embedding_present=hist_emb_present,
                    candidate_vecs=item_vecs,
                    candidate_categories=categories,
                    candidate_mask=cm,
                    candidate_embedding_present=item_emb_present,
                )
            experts.append(self.expert_history_event(event_z))
        continuation_logits = None
        if self.use_continuation_model:
            cont_z, continuation_logits = self.continuation_encoder(
                history_vecs=hist_vecs,
                history_categories=hist_categories,
                history_events=hist_events,
                history_sources=hist_sources,
                history_mask=history_mask,
                history_embedding_present=(hist_emb_present if hist_emb_present is not None else history_mask),
                candidate_vecs=item_vecs,
                candidate_categories=categories,
                candidate_mask=cm,
                candidate_embedding_present=(item_emb_present if item_emb_present is not None else cm),
            )
            experts.append(self.expert_continuation(cont_z))
        if self.use_history_source_cache:
            if history_source_embeddings is None:
                raise ValueError("This ranker requires pre-extracted history_source_embeddings from the source cache")
            expected = (*cm.shape, self.history_source_embedding_dim)
            if tuple(history_source_embeddings.shape) != expected:
                raise ValueError(f"history_source_embeddings shape {tuple(history_source_embeddings.shape)} != {expected}")
            experts.append(self.expert_history_source(history_source_embeddings.to(dtype=item_vecs.dtype)))
        if self.use_future_expert:
            experts.append(self.expert_future(torch.cat([x_num.index_select(-1, self.idx_future), ctx, item_p], -1)))
        if self.use_feed_cache:
            if feed_embeddings is None or feed_cat_logp is None:
                raise ValueError("This ranker requires feed_embeddings and feed_cat_logp from the feed cache")
            if tuple(feed_embeddings.shape) != (cm.shape[0], self.feed_embedding_dim) or tuple(feed_cat_logp.shape) != (cm.shape[0], 256):
                raise ValueError(f"feed cache shapes {tuple(feed_embeddings.shape)}, {tuple(feed_cat_logp.shape)} do not match the batch / "
                                 f"feed_embedding_dim={self.feed_embedding_dim}")
            fz = self.feed_proj(feed_embeddings.to(dtype=item_vecs.dtype)).unsqueeze(1).expand_as(item_p)
            lp = feed_cat_logp.float().gather(1, categories.clamp(0, 255).long())                 # (B,M) log P(next cat = cat_i)
            lp = lp.masked_fill(~cm, -1e4)
            gap = lp - lp.amax(dim=1, keepdim=True)
            n_c = cm.sum(1, keepdim=True).clamp_min(2).float()
            lower = ((lp.unsqueeze(2) > lp.unsqueeze(1)) & cm.unsqueeze(1)).sum(-1).float()
            fc_feats = torch.stack([lp / 10.0, gap / 10.0, lp.exp(), lower / (n_c - 1.0)], dim=-1).to(item_p.dtype) * cmf.to(item_p.dtype)
            experts.append(self.expert_feedcat(torch.cat([fz, cat_e, fc_feats, ctx], -1)))
        experts = [norm(e) for norm, e in zip(self.expert_norms, experts)]
        expert_stack = torch.stack(experts, dim=2)                   # (B,M,K,d)
        expert_scores = torch.cat([lin(e) for lin, e in zip(self.expert_score, experts)], dim=-1)  # (B,M,K)

        # ---- gate: conditioned on feed context + candidate ---------------------------------
        w = cmf.to(h_all.dtype)
        feed_ctx = (self.ctx_proj(ctx) * w).sum(1) / w.sum(1).clamp_min(1.0)       # (B,d)
        gate_parts = [experts[len(EXPERT_NAMES)-1], feed_ctx.unsqueeze(1).expand_as(item_p), user_b]
        next_expert = len(EXPERT_NAMES)
        if self.use_history_event_model:
            gate_parts.append(experts[next_expert])
            next_expert += 1
        if self.use_continuation_model:
            gate_parts.append(experts[next_expert])
            next_expert += 1
        if self.use_history_source_cache:
            gate_parts.append(experts[next_expert])
            next_expert += 1
        if self.use_future_expert:
            gate_parts.append(experts[next_expert])
            next_expert += 1
        if self.use_feed_cache:
            gate_parts.append(experts[next_expert])
        gate_in = torch.cat(gate_parts, -1)
        logits = self.gate_net(gate_in) / self.log_gate_temperature.exp().clamp(0.1, 10.0)
        if self.training and self.expert_dropout > 0:
            drop = torch.rand(logits.shape[0], 1, self.num_experts, device=logits.device) < self.expert_dropout
            drop[..., EXPERT_NAMES.index("all")] = False             # keep the safety-net expert alive
            logits = logits.masked_fill(drop, -1e4)
        gates = torch.softmax(logits.float(), dim=-1).to(expert_stack.dtype)       # (B,M,K)

        fused = (expert_stack * gates.unsqueeze(-1)).sum(2)
        x = self.fuse_norm(fused) * cmf.to(fused.dtype)
        for block in self.candidate_blocks:
            x = block(x, cm)
        mean_x = (x * w.to(x.dtype)).sum(1, keepdim=True) / w.sum(1, keepdim=True).clamp_min(1.0).to(x.dtype)
        head_in = torch.cat([x, x - mean_x, user_b], -1)
        neural = self.head(head_in).squeeze(-1)
        mixture = (expert_scores * gates).sum(-1)
        scores = neural + mixture

        if self.hier:
            same = (categories.unsqueeze(2) == categories.unsqueeze(1)) & cm.unsqueeze(1) & cm.unsqueeze(2)      # (B,M,M)
            n_c = same.sum(-1).clamp_min(1).float()                                                          # (B,M)
            sf = same.to(x.dtype)
            pooled = torch.matmul(sf, x) / n_c.unsqueeze(-1).to(x.dtype)
            m_cnt = cm.sum(1, keepdim=True).clamp_min(1).float()
            cat_in = torch.cat([pooled, cat_e.to(x.dtype), user_b.to(x.dtype), torch.log(n_c).unsqueeze(-1).to(x.dtype),
                                (n_c / m_cnt).unsqueeze(-1).to(x.dtype)], -1)
            if self.cat_arch == "set":
                c_logit = self._cat_set(x, cat_e, user_b, scores, expert_scores, x_num, cm, same)
            else:
                c_logit = self.cat_head(cat_in).squeeze(-1).float()                                          # equal inside a category
            s_item = scores.float()

            def hier_parts(s_i: torch.Tensor, cat_bias: torch.Tensor | None):
                within = s_i - torch.logsumexp(s_i.unsqueeze(1).expand(-1, s_i.shape[1], -1).masked_fill(~same, -1e4), dim=-1)
                c = c_logit if cat_bias is None else c_logit + cat_bias
                cat_norm = torch.logsumexp((c - torch.log(n_c)).masked_fill(~cm, -1e4), dim=1, keepdim=True)
                return c - cat_norm, within                  # log P(category), log P(item | category)

            def hier_score(s_i: torch.Tensor, cat_bias: torch.Tensor | None) -> torch.Tensor:
                cl, wl = hier_parts(s_i, cat_bias)
                return cl + wl
            hier_cat, hier_within = hier_parts(s_item, None)
            hier_rel = (hier_cat + hier_within).masked_fill(~cm, -1e4)
        rel_scores = (hier_rel if self.hier else scores).masked_fill(~cm, -1e4)   # relevance only (before the training-only bias tower)
        if positions is not None:  # training only: explain position-driven clicks with the bias tower
            pcl = positions.clamp(0, self.pos_cap)
            pb = self.pos_bias(pcl).squeeze(-1)
            if self.bias_arch == "ctx":
                m_f = cm.sum(1, keepdim=True).clamp_min(1).float()
                parts = [self.bias_pos_emb(pcl)]
                if "m" in self.bias_context:
                    parts.append((torch.log1p(m_f) / math.log(301.0)).unsqueeze(-1).expand(-1, pcl.shape[1], 1))
                if "rel" in self.bias_context:
                    rel = (pcl.float() / m_f).clamp(0, 4) / 4.0
                    parts.append(rel.unsqueeze(-1)); parts.append(((pcl.float() >= m_f).float()).unsqueeze(-1))
                idx = torch.arange(pcl.shape[1], device=pcl.device).unsqueeze(0).expand_as(pcl).float()   # list index (train keeps list order)
                if "end" in self.bias_context:       # distance to the end of the stored list: the last items are strongly enriched in clicks
                    end = (m_f - 1.0 - idx).clamp_min(0)
                    parts.append((torch.log1p(end) / math.log(301.0)).unsqueeze(-1))
                    parts.append((end <= 2).float().unsqueeze(-1)); parts.append((end <= 10).float().unsqueeze(-1))
                if "gap" in self.bias_context:       # pos - list index: how many rows were dropped/skipped before this candidate
                    gap = pcl.float() - idx
                    parts.append((gap.clamp(-50, 300) / 100.0).unsqueeze(-1))
                    parts.append((gap > 0).float().unsqueeze(-1)); parts.append((gap < 0).float().unsqueeze(-1))
                if "over" in self.bias_context:      # pos - m: rows beyond the feed length (pos >= m) are strongly enriched in clicks
                    ov = pcl.float() - m_f
                    parts.append((ov.clamp(-100, 250) / 100.0).unsqueeze(-1)); parts.append(((ov >= 0) & (ov < 10)).float().unsqueeze(-1))
                if "hist" in self.bias_context:
                    parts.append((torch.log1p(history_mask.sum(1, keepdim=True).float()) / HIST_LOG_NORM).unsqueeze(-1).expand(-1, pcl.shape[1], 1))
                if "cat" in self.bias_context:
                    parts.append(self.bias_cat_emb(categories.clamp(0, CAT_CARDINALITY - 1)))
                pb = pb + self.bias_mlp(torch.cat(parts, dim=-1).to(pb.dtype)).squeeze(-1)
            if self.hier:
                pbf = pb.float()
                cb = torch.logsumexp(pbf.unsqueeze(1).expand(-1, pbf.shape[1], -1).masked_fill(~same, -1e4), dim=-1) - torch.log(n_c)
                hier_cat, hier_within = hier_parts(s_item + pbf, cb)
                scores = hier_cat + hier_within
            else:
                scores = scores + pb
            expert_scores = expert_scores + pb.unsqueeze(-1)
        elif self.hier:
            scores = hier_rel
        scores = scores.masked_fill(~cm, -1e4)
        if not return_aux:
            return scores
        extra = {"cat_logp": hier_cat.masked_fill(~cm, -1e4), "within_logp": hier_within.masked_fill(~cm, -1e4)} if self.hier else {}
        aux = {"scores": scores, "rel_scores": rel_scores,
               "expert_scores": expert_scores.masked_fill(~cm.unsqueeze(-1), -1e4), "gates": gates}
        if self.pos_head is not None:
            aux["pos_scores"] = self.pos_head(head_in).squeeze(-1).masked_fill(~cm, -1e4)
        if continuation_logits is not None:
            aux["continuation_logits"] = continuation_logits
        if self.future_head:
            f = self.future_trunk(head_in)
            aux["future_event_logits"] = self.future_event_out(f)      # (B,M,EVENT_CARDINALITY)
            aux["future_source_logits"] = self.future_source_out(f)    # (B,M,SOURCE_CARDINALITY)
        return {**extra, **aux}


AvitoRankingTransformer = AdaptiveSignalRanker  # backwards-compatible alias


def make_model(config: dict | None = None) -> AdaptiveSignalRanker:
    return AdaptiveSignalRanker(**(config or {}))
