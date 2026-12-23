import torch
import torch.nn.functional as F
from torch import nn


class RMSNorm(nn.Module):

    def __init__(self, dim, eps=1e-6):
        super().__init__()
        self.eps = eps
        # Learnable scaling parameter
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x):
        # Calculate inverse RMS
        rms = torch.rsqrt(
            x.pow(2).mean(-1, keepdim=True) + self.eps
        )
        # Normalize and apply learnable scaling
        return x * rms * self.weight

class SwiGLU(nn.Module):
    def __init__(self, n_embd, hidden_dim=None):
        super().__init__()

        if hidden_dim is None:
            hidden_dim = int(2 * (4 * n_embd) / 3)

        self.w_gate = nn.Linear(
            n_embd, hidden_dim, bias=False
        )
        self.w_val = nn.Linear(
            n_embd, hidden_dim, bias=False
        )
        self.w_out = nn.Linear(
            hidden_dim, n_embd, bias=False
        )

    def forward(self, x):
        gate = F.silu(self.w_gate(x))
        val = self.w_val(x)

        return self.w_out(gate * val)
    
class Head(nn.Module):
    """Single causal self-attention head."""

    def __init__(self, n_embd: int, head_size: int, block_size: int, dropout: float = 0.0):
        super().__init__()
        self.query = nn.Linear(n_embd, head_size, bias=False)
        self.key = nn.Linear(n_embd, head_size, bias=False)
        self.value = nn.Linear(n_embd, head_size, bias=False)
        self.register_buffer("tril", torch.tril(torch.ones(block_size, block_size)))
        self.dropout = nn.Dropout(dropout) if dropout > 0 else nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        _, T, _ = x.shape
        q = self.query(x)
        k = self.key(x)
        v = self.value(x)
        scores = (q @ k.transpose(-2, -1)) / k.size(-1) ** 0.5
        scores = scores.masked_fill(self.tril[:T, :T] == 0, float("-inf"))
        weights = F.softmax(scores, dim=-1)
        weights = self.dropout(weights)
        return weights @ v


class MultiHeadAttention(nn.Module):
    """Multiple causal self-attention heads in parallel with output projection."""

    def __init__(self, n_embd: int, n_head: int, block_size: int, dropout: float = 0.0):
        super().__init__()
        assert n_embd % n_head == 0, "n_embd must be divisible by n_head"
        head_size = n_embd // n_head
        self.heads = nn.ModuleList(
            [Head(n_embd, head_size, block_size, dropout=dropout) for _ in range(n_head)]
        )
        self.proj = nn.Linear(n_embd, n_embd)
        self.dropout = nn.Dropout(dropout) if dropout > 0 else nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = torch.cat([h(x) for h in self.heads], dim=-1)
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

    def __init__(self, n_embd: int, n_head: int, block_size: int, dropout: float = 0.0):
        super().__init__()
        self.norm1 = RMSNorm(n_embd)
        self.attention = MultiHeadAttention(n_embd, n_head, block_size, dropout=dropout)
        self.norm2 = RMSNorm(n_embd)
        self.ffwd = FeedForward(n_embd)
        self.dropout = nn.Dropout(dropout) if dropout > 0 else nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.attention(self.norm1(x))
        x = x + self.dropout(self.ffwd(self.norm2(x)))
        return x
