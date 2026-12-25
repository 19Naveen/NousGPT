import torch
from torch import nn

from .layers import Block


class _BaseLM(nn.Module):
    def __init__(
        self,
        vocab_size: int,
        block_size: int,
        n_embd: int,
        lm_head_bias: bool = False,
        tie_weights: bool = True,
    ):
        super().__init__()
        self.token_embedding_table = nn.Embedding(vocab_size, n_embd)
        self.lm_head = nn.Linear(n_embd, vocab_size, bias=lm_head_bias)
        if tie_weights:
            # nn.Embedding defaults to std=1.0, which blows up tied lm_head logits (loss ~230!).
            nn.init.normal_(self.token_embedding_table.weight, mean=0.0, std=0.02)
            self.lm_head.weight = self.token_embedding_table.weight

    def _embed(self, idx: torch.Tensor) -> torch.Tensor:
        return self.token_embedding_table(idx)


class NousGPT(_BaseLM):
    """Complete NousGPT: stacked Transformer blocks with dropout."""

    def __init__(
        self,
        vocab_size: int,
        block_size: int,
        n_embd: int,
        n_head: int,
        n_layer: int,
        dropout: float = 0.1,
        lm_head_bias: bool = False,
        tie_weights: bool = True,
    ):
        super().__init__(
            vocab_size,
            block_size,
            n_embd,
            lm_head_bias=lm_head_bias,
            tie_weights=tie_weights,
        )
        self.blocks = nn.Sequential(
            *[Block(n_embd, n_head, block_size, dropout=dropout) for _ in range(n_layer)]
        )
        self.norm_f = nn.RMSNorm(n_embd, eps=1e-6)

    def forward(self, idx: torch.Tensor, cache: dict | None = None) -> torch.Tensor:
        x = self._embed(idx)
        for block in self.blocks:
            x = block(x, cache)
        x = self.norm_f(x)
        return self.lm_head(x)


def build_model(vocab_size: int, cfg) -> NousGPT:
    return NousGPT(
        vocab_size=vocab_size,
        block_size=cfg.block_size,
        n_embd=cfg.n_embd,
        n_head=cfg.n_head,
        n_layer=cfg.n_layer,
        dropout=cfg.dropout,
        lm_head_bias=getattr(cfg, "lm_head_bias", False),
        tie_weights=getattr(cfg, "tie_weights", True),
    )
