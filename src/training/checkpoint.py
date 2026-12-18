from pathlib import Path
import torch
import torch.nn as nn

from ..modeling.architectures import MODEL_REGISTRY, build_model


def save_checkpoint(
    path: Path,
    model: nn.Module,
    model_name: str,
    chars: list[str],
    cfg,
    steps: int,
    val_loss: float,
) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "weights": model.state_dict(),
            "chars": chars,
            "model_name": model_name,
            "architecture": model.__class__.__name__,
            "dimensions": [cfg.block_size, cfg.n_embd, cfg.n_head, cfg.n_layer],
            "dropout": cfg.dropout,
            "steps": steps,
            "val_loss": val_loss,
        },
        path,
    )
    return path


def load_checkpoint(path: Path, device: str):
    saved = torch.load(path, map_location=device, weights_only=True)
    model_name = saved.get("model_name")
    if model_name is None:
        arch = saved["architecture"]
        model_name = next(k for k, (_, cls) in MODEL_REGISTRY.items() if cls.__name__ == arch)

    block_size, n_embd, n_head, n_layer = saved["dimensions"]

    class _Cfg:
        pass

    cfg = _Cfg()
    cfg.block_size = block_size
    cfg.n_embd = n_embd
    cfg.n_head = n_head
    cfg.n_layer = n_layer
    cfg.dropout = saved.get("dropout", 0.1)

    model = build_model(model_name, len(saved["chars"]), cfg).to(device)
    model.load_state_dict(saved["weights"])
    model.eval()
    return model, saved
