import torch
import torch.nn as nn

from .layers import Block, FeedForward, Head, MultiHeadAttention


class _BaseLM(nn.Module):
    def __init__(self, vocab_size: int, block_size: int, n_embd: int):
        super().__init__()
        self.token_embedding_table = nn.Embedding(vocab_size, n_embd)
        self.position_embedding_table = nn.Embedding(block_size, n_embd)
        self.lm_head = nn.Linear(n_embd, vocab_size)

    def _embed(self, idx: torch.Tensor) -> torch.Tensor:
        _, T = idx.shape
        tok_emb = self.token_embedding_table(idx)
        pos_emb = self.position_embedding_table(torch.arange(T, device=idx.device))
        return tok_emb + pos_emb


class EmbeddingLM(_BaseLM):
    """Checkpoint 0: Token + position embeddings only."""

    def __init__(self, vocab_size: int, block_size: int, n_embd: int, **_):
        super().__init__(vocab_size, block_size, n_embd)

    def forward(self, idx: torch.Tensor) -> torch.Tensor:
        return self.lm_head(self._embed(idx))


class SingleHeadLM(_BaseLM):
    """Checkpoint 1: Single-head causal self-attention."""

    def __init__(self, vocab_size: int, block_size: int, n_embd: int, **_):
        super().__init__(vocab_size, block_size, n_embd)
        self.attention = Head(n_embd, n_embd, block_size)

    def forward(self, idx: torch.Tensor) -> torch.Tensor:
        x = self.attention(self._embed(idx))
        return self.lm_head(x)


class MultiHeadLM(_BaseLM):
    """Checkpoint 2: Multi-head causal self-attention."""

    def __init__(self, vocab_size: int, block_size: int, n_embd: int, n_head: int, **_):
        super().__init__(vocab_size, block_size, n_embd)
        self.attention = MultiHeadAttention(n_embd, n_head, block_size)

    def forward(self, idx: torch.Tensor) -> torch.Tensor:
        x = self.attention(self._embed(idx))
        return self.lm_head(x)


class MLPLM(_BaseLM):
    """Checkpoint 3: Multi-head attention + feed-forward MLP."""

    def __init__(self, vocab_size: int, block_size: int, n_embd: int, n_head: int, **_):
        super().__init__(vocab_size, block_size, n_embd)
        self.attention = MultiHeadAttention(n_embd, n_head, block_size)
        self.ffwd = FeedForward(n_embd)

    def forward(self, idx: torch.Tensor) -> torch.Tensor:
        x = self._embed(idx)
        x = self.attention(x)
        x = self.ffwd(x)
        return self.lm_head(x)


class ResidualLM(_BaseLM):
    """Checkpoint 4: Multi-head attention + MLP with residual connections."""

    def __init__(self, vocab_size: int, block_size: int, n_embd: int, n_head: int, **_):
        super().__init__(vocab_size, block_size, n_embd)
        self.attention = MultiHeadAttention(n_embd, n_head, block_size)
        self.ffwd = FeedForward(n_embd)

    def forward(self, idx: torch.Tensor) -> torch.Tensor:
        x = self._embed(idx)
        x = x + self.attention(x)
        x = x + self.ffwd(x)
        return self.lm_head(x)


class OneBlockLM(_BaseLM):
    """Checkpoint 5: LayerNorm + one full Transformer block."""

    def __init__(self, vocab_size: int, block_size: int, n_embd: int, n_head: int, **_):
        super().__init__(vocab_size, block_size, n_embd)
        self.block = Block(n_embd, n_head, block_size)
        self.ln_f = nn.LayerNorm(n_embd)

    def forward(self, idx: torch.Tensor) -> torch.Tensor:
        x = self.block(self._embed(idx))
        x = self.ln_f(x)
        return self.lm_head(x)


class StackedLM(_BaseLM):
    """Checkpoint 6: Stacked Transformer blocks (no dropout)."""

    def __init__(
        self, vocab_size: int, block_size: int, n_embd: int, n_head: int, n_layer: int, **_
    ):
        super().__init__(vocab_size, block_size, n_embd)
        self.blocks = nn.Sequential(
            *[Block(n_embd, n_head, block_size) for _ in range(n_layer)]
        )
        self.ln_f = nn.LayerNorm(n_embd)

    def forward(self, idx: torch.Tensor) -> torch.Tensor:
        x = self.blocks(self._embed(idx))
        x = self.ln_f(x)
        return self.lm_head(x)


class NousGPT(_BaseLM):
    """Checkpoint 7: Complete NousGPT V1 (stacked blocks + dropout)."""

    def __init__(
        self,
        vocab_size: int,
        block_size: int,
        n_embd: int,
        n_head: int,
        n_layer: int,
        dropout: float = 0.1,
    ):
        super().__init__(vocab_size, block_size, n_embd)
        self.blocks = nn.Sequential(
            *[Block(n_embd, n_head, block_size, dropout=dropout) for _ in range(n_layer)]
        )
        self.ln_f = nn.LayerNorm(n_embd)

    def forward(self, idx: torch.Tensor) -> torch.Tensor:
        x = self.blocks(self._embed(idx))
        x = self.ln_f(x)
        return self.lm_head(x)


MODEL_REGISTRY: dict[str, tuple[str, type[_BaseLM]]] = {
    "embedding": ("00_embedding", EmbeddingLM),
    "single_head": ("01_single_head", SingleHeadLM),
    "multi_head": ("02_multi_head", MultiHeadLM),
    "mlp": ("03_mlp", MLPLM),
    "residual": ("04_residual", ResidualLM),
    "one_block": ("05_one_block", OneBlockLM),
    "stacked": ("06_stacked", StackedLM),
    "final": ("07_final", NousGPT),
}


def build_model(name: str, vocab_size: int, cfg) -> _BaseLM:
    if name not in MODEL_REGISTRY:
        valid = ", ".join(MODEL_REGISTRY)
        raise ValueError(f"Unknown model {name!r}. Choose from: {valid}")
    _, cls = MODEL_REGISTRY[name]
    return cls(
        vocab_size=vocab_size,
        block_size=cfg.block_size,
        n_embd=cfg.n_embd,
        n_head=cfg.n_head,
        n_layer=cfg.n_layer,
        dropout=cfg.dropout,
    )
