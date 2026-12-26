import re
from collections.abc import Iterator

import torch
import torch.nn.functional as F
from torch import nn

from ..preprocessing import BPETokenizer, HFBPE


def load_tokenizer(saved: dict):
    """Return (encode, decode) for a loaded checkpoint."""
    tok_type = saved.get("tokenizer_type", "char")
    if tok_type == "hf_bpe":
        tokenizer = HFBPE.from_json(saved["tokenizer_json"])
        return tokenizer.encode, tokenizer.decode
    if tok_type == "bpe":
        tokenizer = BPETokenizer.from_merges(saved["merges"])

        def encode(text: str) -> list[int]:
            # The released checkpoints were trained on text split at whitespace before
            # BPE. Merging across it (":\n") lifts v1.5's loss from 1.89 to 11.3.
            return [
                i
                for part in re.findall(r"\s+|\S+", text)
                for i in tokenizer.encode(part)
            ]

        return encode, tokenizer.decode
    chars = saved["chars"]
    stoi = {ch: i for i, ch in enumerate(chars)}
    return (
        lambda s: [stoi[c] for c in s],
        lambda ids: "".join(chars[i] for i in ids),
    )


class Session:
    """A running token context whose KV cache survives between calls.

    Append to `ids` freely; `next_logits` only evaluates what is not cached yet
    (so there must be at least one new id, which sampling always leaves behind).
    """

    def __init__(self, model: nn.Module, block_size: int, device: str):
        self.model = model.eval()
        self.block_size = block_size
        self.device = device
        self.ids: list[int] = []
        self.cache: dict = {}
        self.cached = 0  # how many of `ids` are in the cache
        self.evaluated = 0  # total tokens run through the model

    def snapshot(self):
        # Cached tensors are never modified in place, so a shallow copy is enough.
        return self.ids[:], dict(self.cache), self.cached

    def restore(self, snap) -> None:
        ids, cache, self.cached = snap
        self.ids, self.cache = ids[:], dict(cache)

    @torch.no_grad()
    def next_logits(self) -> torch.Tensor:
        if len(self.ids) > self.block_size:
            # Keep the newest half and re-evaluate it, so a full context costs one
            # half-size pass every block_size/2 tokens instead of a full pass per token.
            self.ids = self.ids[-(self.block_size // 2) :]
            self.cache, self.cached = {}, 0
        new = self.ids[self.cached :]
        try:
            logits = self.model(torch.tensor([new], device=self.device), self.cache)
        except BaseException:  # Ctrl+C mid-pass leaves only some layers updated
            self.cache, self.cached = {}, 0
            raise
        self.cached = len(self.ids)
        self.evaluated += len(new)
        return logits[0, -1]

    def stream(
        self,
        count: int,
        temperature: float = 1.0,
        top_k: int = 0,
        rep_penalty: float = 1.0,
        rep_ignore: set[int] | None = None,
    ) -> Iterator[int]:
        """Sample up to `count` tokens, adding each to `ids` before yielding it."""
        for _ in range(count):
            logits = self.next_logits().clone()
            if rep_penalty != 1.0 and self.ids:
                recent = set(self.ids[-self.block_size :])
                if rep_ignore:
                    recent -= rep_ignore
                if recent:
                    seen = torch.tensor(list(recent), device=self.device)
                    vals = logits[seen]
                    logits[seen] = torch.where(
                        vals > 0, vals / rep_penalty, vals * rep_penalty
                    )
            if temperature <= 0:
                next_id = int(logits.argmax())
            else:
                logits = logits / temperature
                if 0 < top_k < logits.numel():
                    logits[logits < logits.topk(top_k).values[-1]] = float("-inf")
                next_id = int(torch.multinomial(F.softmax(logits, dim=-1), 1))
            self.ids.append(next_id)
            yield next_id


def generate(
    model: nn.Module,
    prompt: str,
    encode,
    decode,
    block_size: int,
    device: str,
    count: int = 100,
) -> str:
    session = Session(model, block_size, device)
    prompt_ids = encode(prompt)
    session.ids = prompt_ids[:]
    return decode(prompt_ids + list(session.stream(count)))
