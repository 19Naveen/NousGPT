"""Held-out conversational & factual-regression evaluator for NousGPT checkpoints."""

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

DEFAULT_SUITE = Path("eval/conv_suite_v1.jsonl")


def _load_suite(path: Path) -> tuple[list[dict], str]:
    raw = path.read_bytes()
    sha = hashlib.sha256(raw).hexdigest()
    items = [
        json.loads(line) for line in raw.decode("utf-8").splitlines() if line.strip()
    ]
    return items, sha


def _has_rep_loop(text: str, n: int = 4, min_repeats: int = 3) -> bool:
    words = text.lower().split()
    if len(words) < n * min_repeats:
        return False
    counts: dict[tuple[str, ...], int] = defaultdict(int)
    for i in range(len(words) - n + 1):
        gram = tuple(words[i : i + n])
        counts[gram] += 1
        if counts[gram] >= min_repeats:
            return True
    return False


def _check_format(text: str, spec: str) -> bool:
    s = text.strip()
    if spec == "comma_list_3":
        parts = [p.strip() for p in s.rstrip(".").split(",") if p.strip()]
        return len(parts) == 3 and "\n" not in s and not re.search(r"^\d+\.", s)
    if spec == "one_sentence":
        enders = re.findall(r"[.!?]+", s)
        return len(enders) == 1 and "\n" not in s
    if spec == "numbered_3":
        return all(re.search(rf"(?m)^{k}\.\s+\S+", s) for k in (1, 2, 3))
    if spec == "bullets_3":
        bullets = re.findall(r"(?m)^[-*•]\s+\S+", s)
        return len(bullets) >= 3
    if spec == "uppercase":
        letters = [c for c in s if c.isalpha()]
        return bool(letters) and all(c.isupper() for c in letters)
    if spec.startswith("json_has_key:"):
        key = spec.split(":", 1)[1]
        m = re.search(r"\{.*\}", s, re.DOTALL)
        if not m:
            return False
        try:
            obj = json.loads(m.group(0))
            return isinstance(obj, dict) and key in obj
        except json.JSONDecodeError:
            return False
    return True


def _score_checks(reply: str, checks: dict) -> tuple[bool, list[str]]:
    fails: list[str] = []
    low = reply.lower()
    words = reply.split()
    if not words:
        return False, ["empty"]
    if "must_contain_any" in checks:
        if not any(kw.lower() in low for kw in checks["must_contain_any"]):
            fails.append("missing_keyword")
    if "must_not_contain" in checks:
        for kw in checks["must_not_contain"]:
            if kw.lower() in low:
                fails.append(f"forbidden:{kw}")
    if "max_words" in checks and len(words) > checks["max_words"]:
        fails.append(f"too_long:{len(words)}>{checks['max_words']}")
    if "format_check" in checks and not _check_format(reply, checks["format_check"]):
        fails.append(f"bad_format:{checks['format_check']}")
    return len(fails) == 0, fails


def _prompt_for_chat(messages: list[dict]) -> str:
    parts = []
    for m in messages:
        role = m["role"].lower()
        marker = "<|user|>" if role == "user" else "<|assistant|>"
        suffix = "<|end|>" if role == "assistant" else ""
        parts.append(f"{marker}\n{m['content']}{suffix}")
    parts.append("<|assistant|>")
    return "\n".join(parts) + "\n"


@torch.no_grad()
def _score_ref_nll(
    model,
    encode,
    prompt_text: str,
    ref_text: str,
    end_tok: str,
    block_size: int,
    device: str,
) -> tuple[float, int, int, int]:
    """Return (sum_nll_nats, n_tokens, n_utf8_bytes, n_chars) for ref_text + end_tok."""
    p_ids = encode(prompt_text)
    r_str = ref_text + end_tok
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
    logits = model(x)
    # Assistant tokens start at index p_len in `full`, which is target index p_len - 1 in `y`.
    start = max(0, p_len - 1)
    asst_logits = logits[0, start:].float()
    asst_y = y[0, start:]
    sum_nll = F.cross_entropy(asst_logits, asst_y, reduction="sum").item()
    return sum_nll, int(asst_y.numel()), len(r_str.encode("utf-8")), len(r_str)


@torch.no_grad()
def _eval_probe(model, encode, decode, prompt: str, target: str, device: str) -> dict:
    p_ids = encode(prompt)
    t_ids = encode(target)
    # First-token rank & prob
    x0 = torch.tensor([p_ids], dtype=torch.long, device=device)
    probs0 = torch.softmax(model(x0)[0, -1].float(), dim=-1)
    t0 = t_ids[0]
    rank0 = int((probs0 > probs0[t0]).sum().item()) + 1
    p0 = float(probs0[t0].item())
    top1_id = int(probs0.argmax().item())
    # Full sequence log-prob (fair for multi-token targets like " Celsius")
    full = p_ids + t_ids
    xf = torch.tensor([full[:-1]], dtype=torch.long, device=device)
    yf = torch.tensor([full[1:]], dtype=torch.long, device=device)
    lf = model(xf)[0, len(p_ids) - 1 :].float()
    tf = yf[0, len(p_ids) - 1 :]
    nll = float(F.cross_entropy(lf, tf, reduction="sum").item())
    return {
        "target": target,
        "target_tokens": len(t_ids),
        "first_tok_rank": rank0,
        "first_tok_prob": round(p0, 5),
        "full_prob": round(math.exp(-nll), 5),
        "nll": round(nll, 4),
        "top1": decode([top1_id]),
        "top1_hit": (top1_id == t0),
    }


def evaluate(
    ckpt_path: Path,
    suite_path: Path,
    device: str,
    max_new: int = 100,
    rep_penalty: float = 1.15,
) -> dict:
    items, sha = _load_suite(suite_path)
    model, saved = load_checkpoint(ckpt_path, device)
    model.eval()
    encode, decode = load_tokenizer(saved)
    block_size = saved["dimensions"][0]
    use_chat = saved.get("tokenizer_type") == "hf_bpe" and len(encode("<|end|>")) == 1
    end_tok = "<|end|>" if use_chat else ""
    rep_ignore = (
        {encode(t)[0] for t in ("<|user|>", "<|assistant|>", "<|end|>")}
        if use_chat
        else None
    )

    cat_stats = defaultdict(
        lambda: {
            "n": 0,
            "pass": 0,
            "stopped": 0,
            "rep_loop": 0,
            "words": 0,
            "nll": 0.0,
            "toks": 0,
            "bytes": 0,
            "chars": 0,
        }
    )
    conv_results = []
    probe_results = []

    for item in items:
        if item["track"] == "conv":
            prompt = (
                _prompt_for_chat(item["messages"])
                if use_chat
                else item["messages"][-1]["content"] + "\n"
            )
            s = Session(model, block_size, device)
            s.ids = encode(prompt)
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

            passed, fails = _score_checks(txt, item.get("checks", {}))
            rep_loop = _has_rep_loop(txt)
            if rep_loop:
                passed = False
                fails.append("rep_loop")
            nll, n_toks, n_bytes, n_chars = _score_ref_nll(
                model,
                encode,
                prompt,
                item["expected_assistant"],
                end_tok,
                block_size,
                device,
            )
            st = cat_stats[item["category"]]
            st["n"] += 1
            st["pass"] += int(passed)
            st["stopped"] += int(stopped)
            st["rep_loop"] += int(rep_loop)
            st["words"] += len(txt.split())
            st["nll"] += nll
            st["toks"] += n_toks
            st["bytes"] += n_bytes
            st["chars"] += n_chars
            conv_results.append(
                {
                    "id": item["id"],
                    "category": item["category"],
                    "pass": passed,
                    "fails": fails,
                    "stopped": stopped,
                    "rep_loop": rep_loop,
                    "reply": txt.strip(),
                    "ref_nll_per_tok": round(nll / max(1, n_toks), 4),
                }
            )
        else:
            pr = _eval_probe(
                model, encode, decode, item["prompt"], item["target"], device
            )
            pr.update(
                {
                    "id": item["id"],
                    "category": item["category"],
                    "prompt": item["prompt"],
                }
            )
            probe_results.append(pr)

    by_cat = {}
    tot_n = tot_pass = tot_stop = tot_rep = tot_toks = tot_bytes = tot_chars = 0
    tot_nll = 0.0
    for cat, st in sorted(cat_stats.items()):
        n = st["n"]
        by_cat[cat] = {
            "n": n,
            "pass_rate": round(st["pass"] / n, 4),
            "stop_rate": round(st["stopped"] / n, 4),
            "rep_rate": round(st["rep_loop"] / n, 4),
            "avg_words": round(st["words"] / n, 1),
            "ref_nll": round(st["nll"] / max(1, st["toks"]), 4),
            "ref_bpb": round(st["nll"] / math.log(2) / max(1, st["bytes"]), 4),
            "ref_bpc": round(st["nll"] / math.log(2) / max(1, st["chars"]), 4),
        }
        tot_n += n
        tot_pass += st["pass"]
        tot_stop += st["stopped"]
        tot_rep += st["rep_loop"]
        tot_nll += st["nll"]
        tot_toks += st["toks"]
        tot_bytes += st["bytes"]
        tot_chars += st["chars"]

    probe_by_cat = defaultdict(list)
    for pr in probe_results:
        probe_by_cat[pr["category"]].append(pr)
    probe_summary = {
        cat: {
            "n": len(rows),
            "top1_acc": round(sum(r["top1_hit"] for r in rows) / len(rows), 4),
            "mean_rank": round(sum(r["first_tok_rank"] for r in rows) / len(rows), 1),
            "mean_nll": round(sum(r["nll"] for r in rows) / len(rows), 4),
        }
        for cat, rows in sorted(probe_by_cat.items())
    }

    return {
        "checkpoint": str(ckpt_path),
        "stage": saved.get("stage", "pretrain"),
        "dimensions": saved["dimensions"],
        "vocab_size": saved["vocab_size"],
        "suite": str(suite_path),
        "suite_sha256": sha,
        "conv_overall": {
            "n": tot_n,
            "pass_rate": round(tot_pass / max(1, tot_n), 4),
            "stop_rate": round(tot_stop / max(1, tot_n), 4),
            "rep_rate": round(tot_rep / max(1, tot_n), 4),
            "ref_nll": round(tot_nll / max(1, tot_toks), 4),
            "ref_bpb": round(tot_nll / math.log(2) / max(1, tot_bytes), 4),
            "ref_bpc": round(tot_nll / math.log(2) / max(1, tot_chars), 4),
        },
        "conv_by_category": by_cat,
        "probe_overall": {
            "n": len(probe_results),
            "top1_acc": round(
                sum(r["top1_hit"] for r in probe_results) / max(1, len(probe_results)),
                4,
            ),
            "mean_rank": round(
                sum(r["first_tok_rank"] for r in probe_results)
                / max(1, len(probe_results)),
                1,
            ),
            "mean_nll": round(
                sum(r["nll"] for r in probe_results) / max(1, len(probe_results)), 4
            ),
        },
        "probe_by_category": probe_summary,
        "probes": probe_results,
        "conv_items": conv_results,
    }


def _print_report(res: dict) -> None:
    co = res["conv_overall"]
    po = res["probe_overall"]
    print(
        f"\n=== {res['checkpoint']} (stage={res['stage']}, dims={res['dimensions']}) ==="
    )
    print(
        f"CONV OVERALL ({co['n']} items): pass={co['pass_rate'] * 100:5.1f}% | "
        f"stop={co['stop_rate'] * 100:5.1f}% | rep={co['rep_rate'] * 100:4.1f}% | "
        f"ref_NLL={co['ref_nll']:.3f} | ref_BPB={co['ref_bpb']:.3f}"
    )
    print(
        f"{'Category':<15} {'Pass':>7} {'Stop':>7} {'Rep':>6} {'Words':>6} {'RefNLL':>7} {'RefBPB':>7}"
    )
    print("-" * 62)
    for cat, st in res["conv_by_category"].items():
        print(
            f"{cat:<15} {st['pass_rate'] * 100:6.1f}% {st['stop_rate'] * 100:6.1f}% "
            f"{st['rep_rate'] * 100:5.1f}% {st['avg_words']:6.1f} {st['ref_nll']:7.3f} {st['ref_bpb']:7.3f}"
        )
    print(
        f"\nPROBES ({po['n']} items): top1={po['top1_acc'] * 100:5.1f}% | "
        f"mean_rank={po['mean_rank']:.1f} | mean_NLL={po['mean_nll']:.3f}"
    )
    for cat, st in res["probe_by_category"].items():
        print(
            f"  {cat:<14} top1={st['top1_acc'] * 100:5.1f}% | mean_rank={st['mean_rank']:5.1f} | mean_NLL={st['mean_nll']:.3f}"
        )


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Evaluate NousGPT on conv_suite_v1.jsonl."
    )
    parser.add_argument("checkpoints", nargs="+", type=Path)
    parser.add_argument("--suite", type=Path, default=DEFAULT_SUITE)
    parser.add_argument(
        "--device", default="cuda" if torch.cuda.is_available() else "cpu"
    )
    parser.add_argument("--max-new", type=int, default=100)
    parser.add_argument("--rep-penalty", type=float, default=1.15)
    parser.add_argument("--out-dir", type=Path, default=Path("eval/reports"))
    args = parser.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    for ckpt in args.checkpoints:
        res = evaluate(ckpt, args.suite, args.device, args.max_new, args.rep_penalty)
        _print_report(res)
        out_file = args.out_dir / f"{ckpt.stem}_conv_v1.json"
        out_file.write_text(
            json.dumps(res, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
        )
        print(f"Saved report -> {out_file}")


if __name__ == "__main__":
    main()
