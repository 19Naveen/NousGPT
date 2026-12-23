import torch
from torch import nn

from .layers import Block, RMSNorm


class _BaseLM(nn.Module):
    def __init__(
        self,
        vocab_size: int,
        block_size: int,
        n_embd: int,
        lm_head_bias: bool = False,
    ):
        super().__init__()
        self.token_embedding_table = nn.Embedding(vocab_size, n_embd)
        self.position_embedding_table = nn.Embedding(block_size, n_embd)
        self.lm_head = nn.Linear(n_embd, vocab_size, bias=lm_head_bias)

    def _embed(self, idx: torch.Tensor) -> torch.Tensor:
        _, T = idx.shape
        tok_emb = self.token_embedding_table(idx)
        pos_emb = self.position_embedding_table(torch.arange(T, device=idx.device))
        return tok_emb + pos_emb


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
    ):
        super().__init__(vocab_size, block_size, n_embd, lm_head_bias=lm_head_bias)
        self.blocks = nn.Sequential(
            *[Block(n_embd, n_head, block_size, dropout=dropout) for _ in range(n_layer)]
        )
        self.norm_f = RMSNorm(n_embd)

    def forward(self, idx: torch.Tensor) -> torch.Tensor:
        x = self.blocks(self._embed(idx))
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
    )
