"""Chat-wrapped factual QA evaluator paired with unchanged raw completion probes.

Separates genuine factual forgetting from SFT formatting / stylistic drift.
Does NOT modify `eval/conv_suite_v1.jsonl`, `eval/fixed_suite_v1.jsonl`, or checkpoints.
"""

import argparse
import hashlib
import json
import math
import re
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import torch
import torch.nn.functional as F

from src.inference import Session, load_tokenizer
from src.training import load_checkpoint

DEFAULT_SUITE = Path("eval/factual_chat_suite_v1.jsonl")
DEFAULT_OUT_DIR = Path("eval/reports")

_BOILER_RE = re.compile(
    r"(?i)\b(as an ai|as a language model|i don't have access|certainly!|of course!|i'd be happy to help)\b"
)


def _load_suite(path: Path) -> tuple[list[dict], str]:
    raw = path.read_bytes()
    sha = hashlib.sha256(raw).hexdigest()
    items = [json.loads(line) for line in raw.decode("utf-8").splitlines() if line.strip()]
    return items, sha


def _contains_token_phrase(text: str, phrase: str) -> bool:
    pat = r"(?<![a-z0-9])" + re.escape(phrase.lower()) + r"(?![a-z0-9])"
    return bool(re.search(pat, text.lower()))


def _has_rep_loop(text: str, n: int = 4, min_repeats: int = 3) -> bool:
    words = text.lower().split()
    if len(words) < n * min_repeats:
        return False
    counts: dict[tuple[str, ...], int] = defaultdict(int)
    for i in range(len(words) - n + 1):
        g = tuple(words[i : i + n])
        counts[g] += 1
        if counts[g] >= min_repeats:
            return True
    return False


@torch.no_grad()
def _score_raw_probe(model, encode, decode, prompt: str, target: str, device: str) -> dict:
    p_ids = encode(prompt)
    t_ids = encode(target)
    x0 = torch.tensor([p_ids], dtype=torch.long, device=device)
    probs0 = torch.softmax(model(x0)[0, -1].float(), dim=-1)
    t0 = t_ids[0]
    rank0 = int((probs0 > probs0[t0]).sum().item()) + 1
    p0 = float(probs0[t0].item())
    top1_id = int(probs0.argmax().item())
    full = p_ids + t_ids
    xf = torch.tensor([full[:-1]], dtype=torch.long, device=device)
    yf = torch.tensor([full[1:]], dtype=torch.long, device=device)
    lf = model(xf)[0, len(p_ids) - 1 :].float()
    tf = yf[0, len(p_ids) - 1 :]
    nll = float(F.cross_entropy(lf, tf, reduction="sum").item())
    return {
        "rank": rank0,
        "prob": round(p0, 5),
        "nll": round(nll, 4),
        "top1": decode([top1_id]),
        "top1_hit": (top1_id == t0),
    }


@torch.no_grad()
def _score_chat_ref(
    model, encode, prompt: str, ref: str, end_tok: str, block_size: int, device: str
) -> tuple[float, int, int]:
    p_ids = encode(prompt)
    r_str = ref + end_tok
    r_ids = encode(r_str)
    full = p_ids + r_ids
    if len(full) > block_size:
        overflow = len(full) - block_size
        full = full[overflow:]
        p_len = max(1, len(p_ids) - overflow)
    else:
        p_len = len(p_ids)
    x = torch.tensor([full[:-1]], dtype=torch.long, device=device)
    y = torch.tensor([full[1:]], dtype=torch.long, device=device)
    logits = model(x)[0, max(0, p_len - 1) :].float()
    tgt = y[0, max(0, p_len - 1) :]
    nll = float(F.cross_entropy(logits, tgt, reduction="sum").item())
    return nll, int(tgt.numel()), len(r_str.encode("utf-8"))


def evaluate(
    ckpt_path: Path, suite_path: Path, device: str, max_new: int = 48, rep_penalty: float = 1.15
) -> dict:
    items, sha = _load_suite(suite_path)
    model, saved = load_checkpoint(ckpt_path, device)
    model.eval()
    encode, decode = load_tokenizer(saved)
    block_size = saved["dimensions"][0]
    use_chat = saved.get("tokenizer_type") == "hf_bpe" and len(encode("<|end|>")) == 1
    end_tok = "<|end|>" if use_chat else ""
    rep_ignore = (
        {encode(t)[0] for t in ("<|user|>", "<|assistant|>", "<|end|>")} if use_chat else None
    )

    cat = defaultdict(
        lambda: {
            "n": 0,
            "chat_acc": 0,
            "strict_acc": 0,  # contains accepted AND no distractor AND no rep_loop
            "stopped": 0,
            "rep_loop": 0,
            "boiler": 0,
            "concise": 0,  # <= 25 words
            "words": 0,
            "chat_nll": 0.0,
            "chat_toks": 0,
            "chat_bytes": 0,
            "raw_top1": 0,
            "raw_ranks": [],
            "raw_nlls": [],
        }
    )
    rows = []

    for it in items:
        chat_prompt = (
            f"<|user|>\n{it['user']}\n<|assistant|>\n"
            if use_chat
            else f"Q: {it['user']}\nA:"
        )
        s = Session(model, block_size, device)
        s.ids = encode(chat_prompt)
        out: list[int] = []
        stopped = False
        for tok in s.stream(
            max_new, temperature=0.0, rep_penalty=rep_penalty, rep_ignore=rep_ignore
        ):
            out.append(tok)
            txt = decode(out)
            if end_tok and end_tok in txt:
                txt = txt[: txt.index(end_tok)].rstrip("\n")
                stopped = True
                break
        else:
            txt = decode(out).strip()

        has_ans = any(_contains_token_phrase(txt, a) for a in it["accepted"])
        has_dist = any(_contains_token_phrase(txt, d) for d in it.get("distractors", []))
        rep_loop = _has_rep_loop(txt)
        boiler = bool(_BOILER_RE.search(txt))
        words = len(txt.split())
        concise = words > 0 and words <= 25
        strict = has_ans and (not has_dist) and (not rep_loop)

        chat_nll, chat_toks, chat_bytes = _score_chat_ref(
            model, encode, chat_prompt, it["expected_assistant"], end_tok, block_size, device
        )
        raw = _score_raw_probe(model, encode, decode, it["raw_prompt"], it["raw_target"], device)

        st = cat[it["category"]]
        st["n"] += 1
        st["chat_acc"] += int(has_ans)
        st["strict_acc"] += int(strict)
        st["stopped"] += int(stopped)
        st["rep_loop"] += int(rep_loop)
        st["boiler"] += int(boiler)
        st["concise"] += int(concise)
        st["words"] += words
        st["chat_nll"] += chat_nll
        st["chat_toks"] += chat_toks
        st["chat_bytes"] += chat_bytes
        st["raw_top1"] += int(raw["top1_hit"])
        st["raw_ranks"].append(raw["rank"])
        st["raw_nlls"].append(raw["nll"])

        rows.append(
            {
                "id": it["id"],
                "mirror_probe": it.get("mirror_probe"),
                "category": it["category"],
                "user": it["user"],
                "accepted": it["accepted"],
                "reply": txt,
                "chat_acc": has_ans,
                "distractor_hit": has_dist,
                "strict_acc": strict,
                "stopped": stopped,
                "rep_loop": rep_loop,
                "boiler": boiler,
                "words": words,
                "chat_ref_nll_per_tok": round(chat_nll / max(1, chat_toks), 4),
                "raw_probe": raw,
            }
        )

    def _agg(s: dict) -> dict:
        n = s["n"]
        return {
            "n": n,
            "chat_acc": round(s["chat_acc"] / n, 4),
            "strict_acc": round(s["strict_acc"] / n, 4),
            "stop_rate": round(s["stopped"] / n, 4),
            "rep_rate": round(s["rep_loop"] / n, 4),
            "boiler_rate": round(s["boiler"] / n, 4),
            "concise_rate": round(s["concise"] / n, 4),
            "avg_words": round(s["words"] / n, 1),
            "chat_ref_nll": round(s["chat_nll"] / max(1, s["chat_toks"]), 4),
            "chat_ref_bpb": round(s["chat_nll"] / (max(1, s["chat_bytes"]) * math.log(2)), 4),
            "raw_top1_acc": round(s["raw_top1"] / n, 4),
            "raw_mean_rank": round(sum(s["raw_ranks"]) / n, 1),
            "raw_mean_nll": round(sum(s["raw_nlls"]) / n, 4),
        }

    total = {
        "n": sum(v["n"] for v in cat.values()),
        "chat_acc": sum(v["chat_acc"] for v in cat.values()),
        "strict_acc": sum(v["strict_acc"] for v in cat.values()),
        "stopped": sum(v["stopped"] for v in cat.values()),
        "rep_loop": sum(v["rep_loop"] for v in cat.values()),
        "boiler": sum(v["boiler"] for v in cat.values()),
        "concise": sum(v["concise"] for v in cat.values()),
        "words": sum(v["words"] for v in cat.values()),
        "chat_nll": sum(v["chat_nll"] for v in cat.values()),
        "chat_toks": sum(v["chat_toks"] for v in cat.values()),
        "chat_bytes": sum(v["chat_bytes"] for v in cat.values()),
        "raw_top1": sum(v["raw_top1"] for v in cat.values()),
        "raw_ranks": [r for v in cat.values() for r in v["raw_ranks"]],
        "raw_nlls": [r for v in cat.values() for r in v["raw_nlls"]],
    }

    mirrored = [r for r in rows if r["mirror_probe"] is not None]
    m_summary = {
        "n": len(mirrored),
        "chat_acc": round(sum(r["chat_acc"] for r in mirrored) / max(1, len(mirrored)), 4),
        "strict_acc": round(sum(r["strict_acc"] for r in mirrored) / max(1, len(mirrored)), 4),
        "raw_top1_acc": round(sum(r["raw_probe"]["top1_hit"] for r in mirrored) / max(1, len(mirrored)), 4),
        "raw_mean_rank": round(sum(r["raw_probe"]["rank"] for r in mirrored) / max(1, len(mirrored)), 1),
    }

    return {
        "checkpoint": str(ckpt_path),
        "stage": saved.get("stage"),
        "dimensions": saved.get("dimensions"),
        "suite": str(suite_path),
        "suite_sha256": sha,
        "overall": _agg(total),
        "mirrored_16": m_summary,
        "by_category": {k: _agg(v) for k, v in sorted(cat.items())},
        "items": rows,
    }


def main():
    p = argparse.ArgumentParser()
    p.add_argument("checkpoints", nargs="+", type=Path)
    p.add_argument("--suite", type=Path, default=DEFAULT_SUITE)
    p.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--max-new", type=int, default=48)
    p.add_argument("--rep-penalty", type=float, default=1.15)
    args = p.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    summaries = []
    for ckpt in args.checkpoints:
        res = evaluate(ckpt, args.suite, args.device, args.max_new, args.rep_penalty)
        out_path = args.out_dir / f"factual_chat_{ckpt.stem}.json"
        out_path.write_text(json.dumps(res, indent=2), encoding="utf-8")
        summaries.append((ckpt.stem, res, out_path))

    print("\n=== Factual Chat vs Raw Probe Comparison (n=32; mirrored_16 matches conv_suite_v1 probes) ===")
    print(f"{'Checkpoint':<22} | {'ChatAcc':>7} | {'Strict':>6} | {'Stop':>5} | {'Rep':>5} | {'Conc':>5} | {'BPB':>5} | {'RawTop1':>7} | {'RawRank':>7}")
    print("-" * 96)
    for stem, r, _ in summaries:
        o = r["overall"]
        print(
            f"{stem:<22} | {o['chat_acc']*100:>6.1f}% | {o['strict_acc']*100:>5.1f}% | "
            f"{o['stop_rate']*100:>4.1f}% | {o['rep_rate']*100:>4.1f}% | {o['concise_rate']*100:>4.1f}% | "
            f"{o['chat_ref_bpb']:>5.3f} | {o['raw_top1_acc']*100:>6.1f}% | {o['raw_mean_rank']:>7.1f}"
        )
    print("\nSaved reports:")
    for stem, _, path in summaries:
        print(f"  {stem}: {path}")


if __name__ == "__main__":
    main()
