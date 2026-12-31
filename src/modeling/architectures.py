import math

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
        self.tie_weights = tie_weights
        if tie_weights:
            self.lm_head.weight = self.token_embedding_table.weight

    def _embed(self, idx: torch.Tensor) -> torch.Tensor:
        return self.token_embedding_table(idx)


class NousGPT(_BaseLM):
    """Complete NousGPT: stacked Transformer blocks with GPT-2 scaled residual init."""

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
        n_kv_head: int | None = None,
        qk_norm: bool = False,
        rope_base: float = 10000.0,
    ):
        super().__init__(
            vocab_size,
            block_size,
            n_embd,
            lm_head_bias=lm_head_bias,
            tie_weights=tie_weights,
        )
        self.n_kv_head = n_head if n_kv_head is None else n_kv_head
        self.qk_norm = qk_norm
        self.rope_base = rope_base
        self.blocks = nn.Sequential(
            *[
                Block(
                    n_embd,
                    n_head,
                    block_size,
                    dropout=dropout,
                    n_kv_head=self.n_kv_head,
                    qk_norm=qk_norm,
                    rope_base=rope_base,
                )
                for _ in range(n_layer)
            ]
        )
        self.norm_f = nn.RMSNorm(n_embd, eps=1e-6)
        self.apply(self._init_weights)
        # Scale residual branch outputs so variance stays steady across depth.
        resid_std = 0.02 / math.sqrt(2 * n_layer)
        for block in self.blocks:
            nn.init.normal_(block.attention.proj.weight, mean=0.0, std=resid_std)
            nn.init.normal_(block.ffwd.ffn.w_out.weight, mean=0.0, std=resid_std)

    @staticmethod
    def _init_weights(module: nn.Module) -> None:
        if isinstance(module, (nn.Linear, nn.Embedding)):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if isinstance(module, nn.Linear) and module.bias is not None:
                nn.init.zeros_(module.bias)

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
        n_kv_head=getattr(cfg, "n_kv_head", None),
        qk_norm=getattr(cfg, "qk_norm", False),
        rope_base=getattr(cfg, "rope_base", 10000.0),
    )
