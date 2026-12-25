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
    """Rotate even/odd feature pairs of x (B, T, head_size) by position angle."""
    x_even = x[..., 0::2]
    x_odd = x[..., 1::2]
    cos = cos.unsqueeze(0)
    sin = sin.unsqueeze(0)
    rotated_even = x_even * cos - x_odd * sin
    rotated_odd = x_even * sin + x_odd * cos
    return torch.stack((rotated_even, rotated_odd), dim=-1).flatten(-2)


class Head(nn.Module):
    """Single causal self-attention head with RoPE."""

    def __init__(
        self, n_embd: int, head_size: int, block_size: int, dropout: float = 0.0
    ):
        super().__init__()
        self.query = nn.Linear(n_embd, head_size, bias=False)
        self.key = nn.Linear(n_embd, head_size, bias=False)
        self.value = nn.Linear(n_embd, head_size, bias=False)
        self.rope = RotaryEmbedding(head_size, block_size)
        self.dropout_p = dropout

    def forward(self, x: torch.Tensor, cache: dict | None = None) -> torch.Tensor:
        """`cache` maps each Head to its past (k, v); x then holds only new tokens."""
        _, T, _ = x.shape
        past = cache.get(self) if cache is not None else None
        start = past[0].size(1) if past is not None else 0
        cos, sin = self.rope(T, start)
        q = apply_rope(self.query(x), cos, sin)
        k = apply_rope(self.key(x), cos, sin)
        v = self.value(x)
        if past is not None:
            k = torch.cat((past[0], k), dim=1)
            v = torch.cat((past[1], v), dim=1)
        if cache is not None:
            cache[self] = (k, v)
        # During training (start == 0), is_causal=True needs no mask tensor.
        # During cached generation (start > 0), new tokens see all past + prior new tokens.
        mask = (
            torch.tril(
                torch.ones(start + T, start + T, dtype=torch.bool, device=x.device)
            )[start:]
            if start
            else None
        )
        # Manual equivalent of the SDPA call below (kept for reference):
        # scores = (q @ k.transpose(-2, -1)) / k.size(-1) ** 0.5
        # scores = scores.masked_fill(self.tril[:T, :T] == 0, float("-inf"))
        # weights = F.softmax(scores, dim=-1)
        # weights = F.dropout(weights, p=self.dropout_p, training=self.training)
        # return weights @ v
        return F.scaled_dot_product_attention(
            q,
            k,
            v,
            attn_mask=mask,
            is_causal=mask is None,
            dropout_p=self.dropout_p if self.training else 0.0,
        )


class MultiHeadAttention(nn.Module):
    """Multiple causal self-attention heads in parallel with output projection."""

    def __init__(
        self, n_embd: int, n_head: int, block_size: int, dropout: float = 0.0
    ):
        super().__init__()
        assert n_embd % n_head == 0, "n_embd must be divisible by n_head"
        head_size = n_embd // n_head
        self.heads = nn.ModuleList(
            [
                Head(n_embd, head_size, block_size, dropout=dropout)
                for _ in range(n_head)
            ]
        )
        self.proj = nn.Linear(n_embd, n_embd)
        self.dropout = nn.Dropout(dropout) if dropout > 0 else nn.Identity()

    def forward(self, x: torch.Tensor, cache: dict | None = None) -> torch.Tensor:
        out = torch.cat([h(x, cache) for h in self.heads], dim=-1)
        return self.dropout(self.proj(out))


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
        self, n_embd: int, n_head: int, block_size: int, dropout: float = 0.0
    ):
        super().__init__()
        self.norm1 = nn.RMSNorm(n_embd, eps=1e-6)
        self.attention = MultiHeadAttention(
            n_embd, n_head, block_size, dropout=dropout
        )
        self.norm2 = nn.RMSNorm(n_embd, eps=1e-6)
        self.ffwd = FeedForward(n_embd)
        self.dropout = nn.Dropout(dropout) if dropout > 0 else nn.Identity()

    def forward(self, x: torch.Tensor, cache: dict | None = None) -> torch.Tensor:
        x = x + self.attention(self.norm1(x), cache)
        x = x + self.dropout(self.ffwd(self.norm2(x)))
        return x
