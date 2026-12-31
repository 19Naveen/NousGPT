import torch
import torch.nn.functional as F
from torch import nn


class RMSNorm(nn.Module):
    """Root Mean Square Layer Normalization."""

    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        rms = torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps)
        return x * rms * self.weight


class SwiGLU(nn.Module):
    """SwiGLU gated feed-forward projection."""

    def __init__(self, n_embd: int, hidden_dim: int | None = None):
        super().__init__()
        if hidden_dim is None:
            hidden_dim = int(2 * (4 * n_embd) / 3)
        self.w_gate = nn.Linear(n_embd, hidden_dim, bias=False)
        self.w_val = nn.Linear(n_embd, hidden_dim, bias=False)
        self.w_out = nn.Linear(hidden_dim, n_embd, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        gate = F.silu(self.w_gate(x))
        val = self.w_val(x)
        return self.w_out(gate * val)


class RotaryEmbedding(nn.Module):
    """Precomputed cosine/sine tables for Rotary Position Embeddings (RoPE)."""

    def __init__(self, dim: int, max_seq_len: int, base: float = 10000.0):
        super().__init__()
        assert dim % 2 == 0, "dim must be even for RoPE"
        inv_freq = 1.0 / (base ** (torch.arange(0, dim, 2).float() / dim))
        positions = torch.arange(max_seq_len).float()
        angles = torch.outer(positions, inv_freq)
        self.register_buffer("cos", angles.cos(), persistent=False)
        self.register_buffer("sin", angles.sin(), persistent=False)

    def forward(self, seq_len: int, start: int = 0) -> tuple[torch.Tensor, torch.Tensor]:
        end = start + seq_len
        return self.cos[start:end], self.sin[start:end]


def apply_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    """Rotate even/odd feature pairs of x (..., T, head_size) by position angle."""
    x_even = x[..., 0::2]
    x_odd = x[..., 1::2]
    # Broadcast (T, head_size // 2) across leading batch/head dims
    shape = (1,) * (x.ndim - 2) + cos.shape
    cos = cos.view(shape)
    sin = sin.view(shape)
    rotated_even = x_even * cos - x_odd * sin
    rotated_odd = x_even * sin + x_odd * cos
    return torch.stack((rotated_even, rotated_odd), dim=-1).flatten(-2)


class MultiHeadAttention(nn.Module):
    """Packed causal MHA/GQA self-attention with RoPE (single QKV matmul + 4D SDPA)."""

    def __init__(
        self,
        n_embd: int,
        n_head: int,
        block_size: int,
        dropout: float = 0.0,
        n_kv_head: int | None = None,
        qk_norm: bool = False,
        rope_base: float = 10000.0,
    ):
        super().__init__()
        assert n_embd % n_head == 0, "n_embd must be divisible by n_head"
        n_kv_head = n_head if n_kv_head is None else n_kv_head
        assert n_head % n_kv_head == 0, "n_head must be divisible by n_kv_head"
        self.n_head = n_head
        self.n_kv_head = n_kv_head
        self.head_size = n_embd // n_head
        self.q_dim = n_head * self.head_size
        self.kv_dim = n_kv_head * self.head_size
        # Pack Q, K, V into one matmul: (B, T, C) -> (B, T, (H + 2*H_kv)*D)
        self.qkv = nn.Linear(n_embd, self.q_dim + 2 * self.kv_dim, bias=False)
        self.q_norm = nn.RMSNorm(self.head_size, eps=1e-6) if qk_norm else None
        self.k_norm = nn.RMSNorm(self.head_size, eps=1e-6) if qk_norm else None
        self.proj = nn.Linear(n_embd, n_embd, bias=False)
        self.rope = RotaryEmbedding(self.head_size, block_size, base=rope_base)
        self.dropout_p = dropout
        self.resid_dropout = nn.Dropout(dropout) if dropout > 0 else nn.Identity()

    def forward(self, x: torch.Tensor, cache: dict | None = None) -> torch.Tensor:
        """`cache` maps this layer to past (k, v) shaped (B, n_kv_head, past_T, head_size)."""
        B, T, C = x.shape
        q, k, v = torch.split(self.qkv(x), (self.q_dim, self.kv_dim, self.kv_dim), dim=-1)
        q = q.view(B, T, self.n_head, self.head_size).transpose(1, 2)  # (B, H, T, D)
        k = k.view(B, T, self.n_kv_head, self.head_size).transpose(1, 2)  # (B, H_kv, T, D)
        v = v.view(B, T, self.n_kv_head, self.head_size).transpose(1, 2)  # (B, H_kv, T, D)
        if self.q_norm is not None:
            q = self.q_norm(q)
            k = self.k_norm(k)

        past = cache.get(self) if cache is not None else None
        start = past[0].size(2) if past is not None else 0
        cos, sin = self.rope(T, start)
        q = apply_rope(q, cos, sin)
        k = apply_rope(k, cos, sin)

        if past is not None:
            k = torch.cat((past[0], k), dim=2)
            v = torch.cat((past[1], v), dim=2)
        if cache is not None:
            cache[self] = (k, v)

        mask = (
            torch.tril(
                torch.ones(start + T, start + T, dtype=torch.bool, device=x.device)
            )[start:]
            if start
            else None
        )
        out = F.scaled_dot_product_attention(
            q,
            k,
            v,
            attn_mask=mask,
            is_causal=mask is None,
            dropout_p=self.dropout_p if self.training else 0.0,
            enable_gqa=(self.n_kv_head != self.n_head),
        )  # (B, H, T, D)
        out = out.transpose(1, 2).contiguous().view(B, T, C)
        return self.resid_dropout(self.proj(out))


class FeedForward(nn.Module):
    """Position-wise SwiGLU feed-forward network."""

    def __init__(self, n_embd: int):
        super().__init__()
        self.ffn = SwiGLU(n_embd)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.ffn(x)


class Block(nn.Module):
    """Pre-LN Transformer decoder block."""

    def __init__(
        self,
        n_embd: int,
        n_head: int,
        block_size: int,
        dropout: float = 0.0,
        n_kv_head: int | None = None,
        qk_norm: bool = False,
        rope_base: float = 10000.0,
    ):
        super().__init__()
        self.norm1 = nn.RMSNorm(n_embd, eps=1e-6)
        self.attention = MultiHeadAttention(
            n_embd, n_head, block_size, dropout=dropout, n_kv_head=n_kv_head, qk_norm=qk_norm, rope_base=rope_base
        )
        self.norm2 = nn.RMSNorm(n_embd, eps=1e-6)
        self.ffwd = FeedForward(n_embd)
        self.dropout = nn.Dropout(dropout) if dropout > 0 else nn.Identity()

    def forward(self, x: torch.Tensor, cache: dict | None = None) -> torch.Tensor:
        x = x + self.attention(self.norm1(x), cache)
        x = x + self.dropout(self.ffwd(self.norm2(x)))
        return x
