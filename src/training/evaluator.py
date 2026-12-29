import math

import torch
import torch.nn as nn
import torch.nn.functional as F


@torch.no_grad()
def validation_loss(
    model: nn.Module,
    val_batches: list[tuple[torch.Tensor, torch.Tensor]],
    vocab_size: int,
    use_amp: bool = False,
    amp_dtype: torch.dtype = torch.bfloat16,
) -> float:
    model.eval()
    losses = []
    for x, y in val_batches:
        with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=use_amp and x.is_cuda):
            logits = model(x)
            loss = F.cross_entropy(logits.reshape(-1, vocab_size), y.reshape(-1))
        losses.append(loss.item())
    return sum(losses) / len(losses)


@torch.no_grad()
def validation_loss_by_source(
    model: nn.Module,
    val_batches_by_source: dict[str, list[tuple[torch.Tensor, torch.Tensor]]],
    vocab_size: int,
    source_weights: dict[str, float] | None = None,
    use_amp: bool = False,
    amp_dtype: torch.dtype = torch.bfloat16,
) -> dict:
    """Compute per-source and weighted overall validation loss & perplexity."""
    per_source: dict[str, dict[str, float]] = {}
    for name, batches in val_batches_by_source.items():
        if not batches:
            continue
        loss = validation_loss(
            model, batches, vocab_size, use_amp=use_amp, amp_dtype=amp_dtype
        )
        per_source[name] = {
            "val_loss": loss,
            "ppl": math.exp(loss) if loss < 50 else float("inf"),
            "batches": len(batches),
        }

    if not per_source:
        return {"overall": {"val_loss": float("nan"), "ppl": float("nan")}, "per_source": {}}

    if source_weights:
        w_sum = sum(source_weights.get(name, 0.0) for name in per_source)
    else:
        w_sum = 0.0

    if w_sum > 0:
        overall_loss = sum(
            per_source[name]["val_loss"] * (source_weights.get(name, 0.0) / w_sum)
            for name in per_source
        )
    else:
        overall_loss = sum(v["val_loss"] for v in per_source.values()) / len(per_source)

    return {
        "overall": {
            "val_loss": overall_loss,
            "ppl": math.exp(overall_loss) if overall_loss < 50 else float("inf"),
        },
        "per_source": per_source,
    }


def causal_test(model: nn.Module, xb: torch.Tensor, vocab_size: int) -> None:
    """Verify that changing a future token does not alter earlier predictions."""
    model.eval()
    changed = xb.clone()
    changed[:, -1] = (changed[:, -1] + 1) % vocab_size
    with torch.no_grad():
        torch.testing.assert_close(
            model(xb)[:, :-1], model(changed)[:, :-1], atol=1e-5, rtol=1e-5
        )
