"""Export a NousGPT v2.x checkpoint to compact static files for GitHub Pages (`web/index.html`).

Reuses `src.training.load_checkpoint` to support both legacy MHA (`v2.0–v2.2`)
and GQA + QK-Norm (`v2.3+`). Quantizes 2D weight matrices with per-row symmetric
int8 so a 42–48M model shrinks to ~42–48 MB (under GitHub's 100 MB limit).

Usage:
    .venv/bin/python scripts/export_web.py models/v2/nousgpt_v2.3.pt --out web/model/v2.3
"""

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import numpy as np
import torch

from src.training import load_checkpoint


def _quantize_q8_rowwise(t: torch.Tensor) -> tuple[np.ndarray, np.ndarray]:
    """Symmetric per-row int8 quantization: returns (int8_weights, float32_scales)."""
    arr = t.detach().float().cpu().numpy()
    max_abs = np.max(np.abs(arr), axis=1)
    scales = np.where(max_abs > 0, max_abs / 127.0, 1.0).astype(np.float32)
    q = np.clip(np.rint(arr / scales[:, None]), -127, 127).astype(np.int8)
    return q, scales


def export_checkpoint(ckpt_path: Path, out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    model, saved = load_checkpoint(ckpt_path, "cpu")
    model.eval()
    sd = model.state_dict()

    block_size, n_embd, n_head, n_layer = saved["dimensions"]
    n_kv_head = int(saved.get("n_kv_head", n_head))
    qk_norm = bool(saved.get("qk_norm", False))
    vocab_size = int(saved["vocab_size"])
    head_dim = n_embd // n_head
    hidden_dim = int(sd["blocks.0.ffwd.ffn.w_gate.weight"].shape[0])

    tok_obj = json.loads(saved["tokenizer_json"])
    inv = [None] * len(tok_obj["model"]["vocab"])
    for tok_s, idx in tok_obj["model"]["vocab"].items():
        inv[idx] = tok_s
    merges = tok_obj["model"]["merges"]
    if merges and isinstance(merges[0], list):
        merges = [f"{a} {b}" for a, b in merges]
    added = [[a["id"], a["content"]] for a in tok_obj.get("added_tokens", [])]
    tok_compact = {"inv": inv, "m": merges, "a": added}
    tok_path = out_dir / "tokenizer.json"
    tok_path.write_text(
        json.dumps(tok_compact, separators=(",", ":"), ensure_ascii=False), encoding="utf-8"
    )

    bin_path = out_dir / "model.bin"
    tensors: dict[str, dict] = {}
    offset = 0

    with bin_path.open("wb") as f:
        def write_raw(name: str, arr: np.ndarray, dtype_str: str) -> None:
            nonlocal offset
            # 4-byte align for Float32Array / Int8Array typed views in JS
            pad = (-offset) % 4
            if pad:
                f.write(b"\x00" * pad)
                offset += pad
            raw = arr.tobytes(order="C")
            f.write(raw)
            tensors[name] = {
                "offset": offset,
                "shape": list(arr.shape),
                "dtype": dtype_str,
            }
            offset += len(raw)

        def write_q8(name: str, t: torch.Tensor) -> None:
            q, s = _quantize_q8_rowwise(t)
            write_raw(name, q, "q8")
            write_raw(f"{name}.scale", s, "f32")

        # Tied token embedding / lm_head
        write_q8("tok_emb", sd["token_embedding_table.weight"])
        for i in range(n_layer):
            p = f"blocks.{i}"
            write_raw(f"l{i}.norm1", sd[f"{p}.norm1.weight"].float().numpy(), "f32")
            write_q8(f"l{i}.qkv", sd[f"{p}.attention.qkv.weight"])
            if qk_norm:
                write_raw(f"l{i}.q_norm", sd[f"{p}.attention.q_norm.weight"].float().numpy(), "f32")
                write_raw(f"l{i}.k_norm", sd[f"{p}.attention.k_norm.weight"].float().numpy(), "f32")
            write_q8(f"l{i}.proj", sd[f"{p}.attention.proj.weight"])
            write_raw(f"l{i}.norm2", sd[f"{p}.norm2.weight"].float().numpy(), "f32")
            write_q8(f"l{i}.w_gate", sd[f"{p}.ffwd.ffn.w_gate.weight"])
            write_q8(f"l{i}.w_val", sd[f"{p}.ffwd.ffn.w_val.weight"])
            write_q8(f"l{i}.w_out", sd[f"{p}.ffwd.ffn.w_out.weight"])
        write_raw("norm_f", sd["norm_f.weight"].float().numpy(), "f32")

    params = sum(p.numel() for p in model.parameters())
    meta = {
        "model_name": ckpt_path.name,
        "stage": saved.get("stage", "pretrain"),
        "params": params,
        "vocab_size": vocab_size,
        "block_size": block_size,
        "n_embd": n_embd,
        "n_head": n_head,
        "n_kv_head": n_kv_head,
        "head_dim": head_dim,
        "n_layer": n_layer,
        "hidden_dim": hidden_dim,
        "qk_norm": qk_norm,
        "rms_eps": 1e-6,
        "rope_base": float(saved.get("rope_base") or 10000.0),
        "bin_file": "model.bin",
        "bin_bytes": bin_path.stat().st_size,
        "tokenizer_file": "tokenizer.json",
        "tensors": tensors,
    }
    meta_path = out_dir / "meta.json"
    meta_path.write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    print(
        f"Exported {ckpt_path.name} -> {out_dir}/ "
        f"(model.bin={bin_path.stat().st_size/1e6:.2f} MB q8, "
        f"tokenizer.json={tok_path.stat().st_size/1e3:.1f} KB, "
        f"L={n_layer}, H={n_head}, H_kv={n_kv_head}, qk_norm={qk_norm})"
    )


def main() -> None:
    p = argparse.ArgumentParser(description="Export NousGPT v2.x checkpoint for GitHub Pages browser chat.")
    p.add_argument("checkpoint", type=Path, help="Path to .pt checkpoint (e.g. models/v2/nousgpt_v2.3.pt).")
    p.add_argument("--out", type=Path, required=True, help="Output directory, e.g. web/model/v2.3 (register it in web/model/models.json).")
    args = p.parse_args()
    export_checkpoint(args.checkpoint, args.out)


if __name__ == "__main__":
    main()
