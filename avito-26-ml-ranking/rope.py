import math
import torch
import torch.nn as nn
import torch.nn.functional as F


def rotate_half(x: torch.Tensor) -> torch.Tensor:
    """
    Разбивает последнюю размерность пополам и выполняет вращение:
    [x1, x2] -> [-x2, x1].
    """
    x1, x2 = x.chunk(2, dim=-1)
    return torch.cat((-x2, x1), dim=-1)


class RotaryEmbedding(nn.Module):
    """
    Rotary Positional Embeddings.

    Input:
        q, k: [B, H, L, head_dim]
        position_ids: [L] или [B, L]

    Вращает только первые rotary_dim компонент каждой головы.
    Остальные компоненты остаются неизменными.
    """

    def __init__(
        self,
        rotary_dim: int,
        base: float = 10000.0,
    ):
        super().__init__()

        if rotary_dim <= 0 or rotary_dim % 2 != 0:
            raise ValueError("rotary_dim must be a positive even number")

        self.rotary_dim = rotary_dim
        self.base = base

        inv_freq = 1.0 / (
            base ** (
                torch.arange(0, rotary_dim, 2, dtype=torch.float32)
                / rotary_dim
            )
        )

        self.register_buffer(
            "inv_freq",
            inv_freq,
            persistent=False,
        )

    def forward(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        position_ids: torch.Tensor = None,
    ):
        B, H, L, D = q.shape

        if k.shape != q.shape:
            raise ValueError("q and k must have identical shapes")

        if position_ids is None:
            position_ids = torch.arange(
                L,
                device=q.device,
                dtype=torch.float32,
            ).unsqueeze(0)
        else:
            position_ids = position_ids.to(
                device=q.device,
                dtype=torch.float32,
            )

            if position_ids.ndim == 1:
                position_ids = position_ids.unsqueeze(0)

        if position_ids.shape[-1] != L:
            raise ValueError("position_ids length must match sequence length")

        if position_ids.shape[0] not in (1, B):
            raise ValueError("position_ids batch dimension must be 1 or B")

        # Вычисляем частоты в FP32, даже при использовании AMP.
        freqs = (
            position_ids.unsqueeze(-1)
            * self.inv_freq.float()[None, None, :]
        )

        # [B, L, rotary_dim]
        emb = torch.cat((freqs, freqs), dim=-1)

        cos = emb.cos().to(dtype=q.dtype).unsqueeze(1)
        sin = emb.sin().to(dtype=q.dtype).unsqueeze(1)

        # Разделяем вращаемую и неизменяемую части.
        q_rot, q_pass = q[..., :self.rotary_dim], q[..., self.rotary_dim:]
        k_rot, k_pass = k[..., :self.rotary_dim], k[..., self.rotary_dim:]

        q_rot = q_rot * cos + rotate_half(q_rot) * sin
        k_rot = k_rot * cos + rotate_half(k_rot) * sin

        q = torch.cat((q_rot, q_pass), dim=-1)
        k = torch.cat((k_rot, k_pass), dim=-1)

        return q, k




class RotarySelfAttention(nn.Module):

    def __init__(
        self,
        d_model: int,
        n_heads: int,
        dropout: float = 0.0,
        rotary_pct: float = 1.0,
        rotary_base: float = 10000.0,
        bias: bool = True,
    ):
        super().__init__()

        if d_model % n_heads != 0:
            raise ValueError("d_model must be divisible by n_heads")

        if not 0.0 <= rotary_pct <= 1.0:
            raise ValueError("rotary_pct must be in [0, 1]")

        self.d_model = d_model
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.dropout = dropout

        # QKV projection.
        self.qkv = nn.Linear(
            d_model,
            3 * d_model,
            bias=bias,
        )

        self.out_proj = nn.Linear(
            d_model,
            d_model,
            bias=bias,
        )

        # Частичное RoPE тоже поддерживается.
        rotary_dim = int(self.head_dim * rotary_pct)
        rotary_dim = rotary_dim - rotary_dim % 2

        self.rotary = (
            RotaryEmbedding(rotary_dim, rotary_base)
            if rotary_dim > 0
            else None
        )

    def forward(
        self,
        x: torch.Tensor,
        key_padding_mask: torch.Tensor = None,
        position_ids: torch.Tensor = None,
        is_causal: bool = False,
    ):
        """
        x:
            [B, L, d_model]

        key_padding_mask:
            [B, L], True означает padding.

        position_ids:
            [L] или [B, L]

        Returns:
            [B, L, d_model]
        """

        B, L, _ = x.shape

        # [B, L, 3, H, D] -> [3, B, H, L, D]
        qkv = self.qkv(x).view(
            B,
            L,
            3,
            self.n_heads,
            self.head_dim,
        )

        q, k, v = qkv.permute(2, 0, 3, 1, 4).unbind(0)

        # RoPE применяется только к Q и K.
        if self.rotary is not None:
            q, k = self.rotary(
                q,
                k,
                position_ids=position_ids,
            )

        # Формируем attention mask.
        # В SDPA boolean True означает разрешённую позицию.
        attn_mask = None

        if key_padding_mask is not None:
            if key_padding_mask.shape != (B, L):
                raise ValueError(
                    "key_padding_mask must have shape [B, L]"
                )

            attn_mask = (
                ~key_padding_mask.to(device=x.device, dtype=torch.bool)
            )[:, None, None, :]

        # При наличии padding mask объединяем causal и padding masks.
        if is_causal and attn_mask is not None:
            causal_mask = torch.ones(
                L,
                L,
                device=x.device,
                dtype=torch.bool,
            ).tril()

            attn_mask = attn_mask & causal_mask[None, None, :, :]
            is_causal = False

        # Scaled Dot Product Attention.
        out = F.scaled_dot_product_attention(
            q,
            k,
            v,
            attn_mask=attn_mask,
            dropout_p=self.dropout if self.training else 0.0,
            is_causal=is_causal,
        )

        # [B, H, L, D] -> [B, L, d_model]
        out = out.transpose(1, 2).reshape(B, L, self.d_model)

        return self.out_proj(out)







import math

import torch
import torch.nn as nn
import torch.nn.functional as F


class HierarchicalRelativePositionalBias(nn.Module):
    """
    Hierarchical Relative Positional Bias.

    - Shared binary distance representation for past and future.
    - Independent learnable direction embeddings.
    - Per-head, per-bit learnable gating.
    - Independent diagonal self-attention bias.

    q - k > 0: past
    q - k < 0: future

    Output: (num_heads, q_len, q_len)
    """

    def __init__(
        self,
        max_seq_len: int,
        num_heads: int,
    ):
        super().__init__()

        self.max_seq_len = max_seq_len
        self.max_distance = max_seq_len - 1
        self.num_heads = num_heads

        self.n_bit = max(
            1, math.ceil(math.log2(max_seq_len))
        )

        # 1. Direction embeddings.
        # Index 0 = past, index 1 = future.
        # Completely independent parameters.
        self.direction_emb = nn.Parameter(
            torch.empty(num_heads, 2)
        )

        # 2. Shared binary distance embeddings.
        # The same bit representation is used for +/- distance.
        self.bit_embs = nn.Parameter(
            torch.empty(num_heads, self.n_bit, 2)
        )

        # 3. Learnable importance of individual bits.
        self.bit_gate = nn.Parameter(
            torch.zeros(num_heads, self.n_bit)
        )

        # 4. Independent diagonal parameter.
        self.self_bias = nn.Parameter(
            torch.zeros(num_heads)
        )

        nn.init.normal_(self.direction_emb, std=0.02)
        nn.init.normal_(self.bit_embs, std=0.02)

        # Precompute binary representation of all distances.
        distances = torch.arange(
            max_seq_len,
            dtype=torch.long,
        )

        powers = 2 ** torch.arange(
            self.n_bit,
            dtype=torch.long,
        )

        bit_values = (
            distances.unsqueeze(0) // powers.unsqueeze(1)
        ) % 2

        self.register_buffer(
            "bit_values_lut",
            bit_values,
            persistent=False,
        )

    def forward(self, q_len: int) -> torch.Tensor:
        if q_len > self.max_seq_len:
            raise ValueError(
                f"q_len={q_len} exceeds max_seq_len={self.max_seq_len}"
            )

        device = self.bit_embs.device

        positions = torch.arange(q_len, device=device)

        # Relative distance and direction.
        rel_pos = positions[:, None] - positions[None, :]
        distance = rel_pos.abs()

        # 0 = past, 1 = future.
        # q == k is handled separately.
        direction_idx = (rel_pos < 0).long()

        direction_bias = self.direction_emb[
            :, direction_idx
        ]

        # Shared binary representation:
        # position +d and -d have identical bits.
        bits = self.bit_values_lut[:, distance]

        # Gather embeddings for each bit state.
        head_idx = torch.arange(
            self.num_heads, device=device
        ).view(-1, 1, 1, 1)

        bit_idx = torch.arange(
            self.n_bit, device=device
        ).view(1, -1, 1, 1)

        bit_bias = self.bit_embs[
            head_idx,
            bit_idx,
            bits.unsqueeze(0),
        ]

        # Per-head softmax gating.
        gates = F.softmax(self.bit_gate, dim=-1)

        # Weighted aggregation of binary components.
        positional_bias = (
            bit_bias * gates[:, :, None, None]
        ).sum(dim=1)

        # Direction is added independently.
        bias = positional_bias + direction_bias

        # Special self-attention diagonal.
        self_mask = distance == 0

        bias = torch.where(
            self_mask.unsqueeze(0),
            self.self_bias[:, None, None],
            bias,
        )

        return bias


class HierarchicalRelativeSelfAttention(nn.Module):
    """
    Multi-Head Self-Attention with hierarchical relative positional bias.

    Input:
        x: (B, L, D)
        key_padding_mask: (B, L), True = padding

    Output:
        (B, L, D)
    """

    def __init__(
        self,
        dim: int,
        num_heads: int,
        max_seq_len: int,
        dropout: float = 0.1,
        bias: bool = True,
    ):
        super().__init__()

        if dim % num_heads != 0:
            raise ValueError(
                f"dim={dim} must be divisible by num_heads={num_heads}"
            )

        self.dim = dim
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.dropout = dropout

        # Joint QKV projection.
        self.qkv = nn.Linear(
            dim,
            3 * dim,
            bias=bias,
        )

        # Hierarchical relative positional bias.
        self.rel_pos_bias = HierarchicalRelativePositionalBias(
            max_seq_len=max_seq_len,
            num_heads=num_heads,
        )

        # Output projection.
        self.out_proj = nn.Linear(
            dim,
            dim,
            bias=bias,
        )

        self.proj_dropout = nn.Dropout(dropout)

    def forward(
        self,
        x: torch.Tensor,
        key_padding_mask: torch.Tensor = None,
    ) -> torch.Tensor:

        B, L, D = x.shape

        if D != self.dim:
            raise ValueError(
                f"Expected dim={self.dim}, got {D}"
            )

        # --------------------------------------------------
        # 1. QKV projection
        # --------------------------------------------------

        qkv = self.qkv(x)

        qkv = qkv.reshape(
            B, L, 3, self.num_heads, self.head_dim
        )

        # (3, B, H, L, head_dim)
        q, k, v = qkv.permute(2, 0, 3, 1, 4).unbind(0)

        # --------------------------------------------------
        # 2. Relative positional bias
        # --------------------------------------------------

        # (H, L, L)
        positional_bias = self.rel_pos_bias(L)

        # SDPA additive mask must match Q/K/V dtype.
        attn_bias = positional_bias.to(dtype=q.dtype).unsqueeze(0)

        # --------------------------------------------------
        # 3. Padding mask
        # --------------------------------------------------

        if key_padding_mask is not None:
            if key_padding_mask.shape != (B, L):
                raise ValueError(
                    f"Expected key_padding_mask shape {(B, L)}, "
                    f"got {tuple(key_padding_mask.shape)}"
                )

            if key_padding_mask.dtype != torch.bool:
                raise TypeError("key_padding_mask must be boolean")

            # True = padded key, therefore inaccessible.
            padding_mask = key_padding_mask[:, None, None, :]

            attn_bias = attn_bias.masked_fill(
                padding_mask,
                float("-inf"),
            )

        # --------------------------------------------------
        # 4. Scaled Dot-Product Attention
        # --------------------------------------------------

        out = F.scaled_dot_product_attention(
            q,
            k,
            v,
            attn_mask=attn_bias,
            dropout_p=self.dropout if self.training else 0.0,
            is_causal=False,
        )

        # --------------------------------------------------
        # 5. Merge heads
        # --------------------------------------------------

        out = out.transpose(1, 2).contiguous()
        out = out.reshape(B, L, D)

        # --------------------------------------------------
        # 6. Output projection
        # --------------------------------------------------

        out = self.out_proj(out)
        out = self.proj_dropout(out)

        # Zero outputs corresponding to padded queries too.
        if key_padding_mask is not None:
            out = out.masked_fill(
                key_padding_mask.unsqueeze(-1),
                0.0,
            )

        return out
