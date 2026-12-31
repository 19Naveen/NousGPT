"""KV-cached inference must match a full forward pass (MHA, GQA, QK-Norm)."""

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import torch
from src.inference import Session
from src.modeling import NousGPT

BLOCK = 16


def full_logits(model, ids):
    with torch.no_grad():
        return model(torch.tensor([ids]))[0, -1]


class TestKVCache(unittest.TestCase):
    def test_cached_matches_full_forward(self) -> None:
        for n_kv_head, qk_norm in ((4, False), (2, False), (2, True)):  # MHA, GQA, GQA+QK-Norm
            torch.manual_seed(0)
            model = NousGPT(50, BLOCK, n_embd=32, n_head=4, n_layer=2, n_kv_head=n_kv_head, qk_norm=qk_norm).eval()
            ids = torch.randint(50, (BLOCK,)).tolist()

            # Uneven chunks: prompt, single token, multi-token turn on top of a cache.
            s = Session(model, BLOCK, "cpu")
            for lo, hi in ((0, 5), (5, 6), (6, 12), (12, BLOCK)):
                s.ids += ids[lo:hi]
                snap = s.snapshot()
                torch.testing.assert_close(
                    s.next_logits(), full_logits(model, ids[:hi]), atol=1e-5, rtol=1e-5
                )
                # Confirm KV cache stores compact n_kv_head tensors.
                k_cached = next(iter(s.cache.values()))[0]
                assert k_cached.shape[1] == n_kv_head, f"Expected {n_kv_head} KV heads, got {k_cached.shape[1]}"
            assert s.evaluated == BLOCK, "each token must be evaluated exactly once"

            # Restoring a snapshot replays identically.
            s.restore(snap)
            first = list(s.stream(BLOCK * 2, temperature=0))
            s.restore(snap)
            assert list(s.stream(BLOCK * 2, temperature=0)) == first

            # Overflow keeps the newest half and still matches a full pass over it.
            s.restore(snap)
            s.next_logits()
            s.ids.append(7)
            logits = s.next_logits()
            assert s.ids == (ids + [7])[-BLOCK // 2 :]
            torch.testing.assert_close(logits, full_logits(model, s.ids), atol=1e-5, rtol=1e-5)


if __name__ == "__main__":
    unittest.main()
