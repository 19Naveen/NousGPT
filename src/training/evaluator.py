import torch
import torch.nn as nn
import torch.nn.functional as F


@torch.no_grad()
def validation_loss(
    model: nn.Module,
    val_batches: list[tuple[torch.Tensor, torch.Tensor]],
    vocab_size: int,
    use_amp: bool = False,
) -> float:
    model.eval()
    losses = []
    for x, y in val_batches:
        with torch.amp.autocast("cuda", dtype=torch.float16, enabled=use_amp and x.is_cuda):
            logits = model(x)
            loss = F.cross_entropy(logits.reshape(-1, vocab_size), y.reshape(-1))
        losses.append(loss.item())
    return sum(losses) / len(losses)


def causal_test(model: nn.Module, xb: torch.Tensor, vocab_size: int) -> None:
    """Verify that changing a future token does not alter earlier predictions."""
    model.eval()
    changed = xb.clone()
    changed[:, -1] = (changed[:, -1] + 1) % vocab_size
    with torch.no_grad():
        torch.testing.assert_close(
            model(xb)[:, :-1], model(changed)[:, :-1], atol=1e-5, rtol=1e-5
        )
