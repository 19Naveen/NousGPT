"""Unified evaluator for NousGPT checkpoints.

Supports four modes via `--suite` or `--manifest`:
  - `--suite fixed` (default)   : `eval/fixed_suite_v1.jsonl` (BPB/BPC by track)
  - `--suite conv`              : `eval/conv_suite_v1.jsonl` (104 conv + 16 raw probes)
  - `--suite factual`           : `eval/factual_chat_suite_v1.jsonl` (chat QA vs raw probes)
  - `--suite <path.jsonl>`      : explicit fixed-suite JSONL path
  - `--manifest <manifest.json>`: held-out shard manifest eval (per-source loss/PPL/BPB)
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
from src.training.eval_suite import (
    DEFAULT_SUITE_PATH,
    evaluate_checkpoint,
    evaluate_checkpoint_on_manifest,
)

CONV_SUITE_PATH = Path("eval/conv_suite_v1.jsonl")
FACTUAL_SUITE_PATH = Path("eval/factual_chat_suite_v1.jsonl")
ROUTING_SUITE_PATH = Path("eval/routing_suite_v1.jsonl")

_BOILER_RE = re.compile(
    r"(?i)\b(as an ai|as a language model|i don't have access|certainly!|of course!|i'd be happy to help)\b"
)


def _fmt(val: float | None, digits: int = 4) -> str:
    return "n/a" if val is None else f"{val:.{digits}f}"


def _load_suite_jsonl(path: Path) -> tuple[list[dict], str]:
    raw = path.read_bytes()
    sha = hashlib.sha256(raw).hexdigest()
    items = [json.loads(line) for line in raw.decode("utf-8").splitlines() if line.strip()]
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


def _contains_token_phrase(text: str, phrase: str) -> bool:
    pat = r"(?<![a-z0-9])" + re.escape(phrase.lower()) + r"(?![a-z0-9])"
    return bool(re.search(pat, text.lower()))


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


def _prompt_for_chat(
    messages: list[dict], user_prefix: str | None = None, tool_guide: str | None = None
) -> str:
    parts = []
    first_user = True
    for m in messages:
        role = m["role"].lower()
        content = m["content"]
        stripped = content.lstrip()
        if (
            role == "user"
            and user_prefix
            and not stripped.startswith(("[saved:", "[ok]", "[err]"))
        ):
            content = f"{user_prefix}\n{content}"
        if role == "user" and first_user:
            if tool_guide and not stripped.startswith(tool_guide):
                content = f"{tool_guide}\n{content}"
            first_user = False
        marker = "<|user|>" if role == "user" else "<|assistant|>"
        suffix = "<|end|>" if role == "assistant" else ""
        parts.append(f"{marker}\n{content}{suffix}")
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
    start = max(0, p_len - 1)
    asst_logits = logits[0, start:].float()
    asst_y = y[0, start:]
    sum_nll = F.cross_entropy(asst_logits, asst_y, reduction="sum").item()
    return sum_nll, int(asst_y.numel()), len(r_str.encode("utf-8")), len(r_str)


@torch.no_grad()
def _eval_raw_probe(model, encode, decode, prompt: str, target: str, device: str) -> dict:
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
        "target": target,
        "target_tokens": len(t_ids),
        "first_tok_rank": rank0,
        "first_tok_prob": round(p0, 5),
        "full_prob": round(math.exp(-nll), 5),
        "nll": round(nll, 4),
        "top1": decode([top1_id]),
        "top1_hit": (top1_id == t0),
    }


def _generate_reply(
    model, encode, decode, prompt: str, end_tok: str, block_size: int, device: str,
    max_new: int, rep_penalty: float, rep_ignore: set[int] | None,
) -> tuple[str, bool]:
    s = Session(model, block_size, device)
    s.ids = encode(prompt)
    out: list[int] = []
    stopped = False
    for tok in s.stream(max_new, temperature=0.0, rep_penalty=rep_penalty, rep_ignore=rep_ignore):
        out.append(tok)
        txt = decode(out)
        if end_tok and end_tok in txt:
            return txt[: txt.index(end_tok)].rstrip("\n"), True
    return decode(out).strip(), stopped


# ----------------------------- Conversational Suite -----------------------------

def evaluate_conv(
    ckpt_path: Path,
    suite_path: Path,
    device: str,
    max_new: int = 100,
    rep_penalty: float = 1.15,
    user_prefix: str | None = None,
    tool_guide: str | None = None,
) -> dict:
    items, sha = _load_suite_jsonl(suite_path)
    model, saved = load_checkpoint(ckpt_path, device)
    model.eval()
    encode, decode = load_tokenizer(saved)
    block_size = saved["dimensions"][0]
    use_chat = saved.get("tokenizer_type") == "hf_bpe" and len(encode("<|end|>")) == 1
    end_tok = "<|end|>" if use_chat else ""
    rep_ignore = {encode(t)[0] for t in ("<|user|>", "<|assistant|>", "<|end|>")} if use_chat else None

    cat_stats = defaultdict(
        lambda: {"n": 0, "pass": 0, "stopped": 0, "rep_loop": 0, "words": 0, "nll": 0.0, "toks": 0, "bytes": 0, "chars": 0}
    )
    conv_results, probe_results = [], []

    for item in items:
        if item["track"] == "conv":
            prompt = (
                _prompt_for_chat(item["messages"], user_prefix=user_prefix, tool_guide=tool_guide)
                if use_chat
                else item["messages"][-1]["content"] + "\n"
            )
            txt, stopped = _generate_reply(
                model, encode, decode, prompt, end_tok, block_size, device, max_new, rep_penalty, rep_ignore
            )
            passed, fails = _score_checks(txt, item.get("checks", {}))
            rep_loop = _has_rep_loop(txt)
            if rep_loop:
                passed = False
                fails.append("rep_loop")
            nll, n_toks, n_bytes, n_chars = _score_ref_nll(
                model, encode, prompt, item["expected_assistant"], end_tok, block_size, device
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
            conv_results.append({
                "id": item["id"],
                "category": item["category"],
                "pass": passed,
                "fails": fails,
                "stopped": stopped,
                "rep_loop": rep_loop,
                "reply": txt.strip(),
                "ref_nll_per_tok": round(nll / max(1, n_toks), 4),
            })
        else:
            pr = _eval_raw_probe(model, encode, decode, item["prompt"], item["target"], device)
            pr.update({"id": item["id"], "category": item["category"], "prompt": item["prompt"]})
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
            "top1_acc": round(sum(r["top1_hit"] for r in probe_results) / max(1, len(probe_results)), 4),
            "mean_rank": round(sum(r["first_tok_rank"] for r in probe_results) / max(1, len(probe_results)), 1),
            "mean_nll": round(sum(r["nll"] for r in probe_results) / max(1, len(probe_results)), 4),
        },
        "probe_by_category": probe_summary,
        "probes": probe_results,
        "conv_items": conv_results,
    }


def _print_conv_report(res: dict) -> None:
    co, po = res["conv_overall"], res["probe_overall"]
    print(f"\n=== {res['checkpoint']} (stage={res['stage']}, dims={res['dimensions']}) ===")
    print(
        f"CONV OVERALL ({co['n']} items): pass={co['pass_rate'] * 100:5.1f}% | "
        f"stop={co['stop_rate'] * 100:5.1f}% | rep={co['rep_rate'] * 100:4.1f}% | "
        f"ref_NLL={co['ref_nll']:.3f} | ref_BPB={co['ref_bpb']:.3f}"
    )
    print(f"{'Category':<15} {'Pass':>7} {'Stop':>7} {'Rep':>6} {'Words':>6} {'RefNLL':>7} {'RefBPB':>7}")
    print("-" * 62)
    for cat, st in res["conv_by_category"].items():
        print(
            f"{cat:<15} {st['pass_rate'] * 100:6.1f}% {st['stop_rate'] * 100:6.1f}% "
            f"{st['rep_rate'] * 100:5.1f}% {st['avg_words']:6.1f} {st['ref_nll']:7.3f} {st['ref_bpb']:7.3f}"
        )
    print(f"\nPROBES ({po['n']} items): top1={po['top1_acc'] * 100:5.1f}% | mean_rank={po['mean_rank']:.1f} | mean_NLL={po['mean_nll']:.3f}")
    for cat, st in res["probe_by_category"].items():
        print(f"  {cat:<14} top1={st['top1_acc'] * 100:5.1f}% | mean_rank={st['mean_rank']:5.1f} | mean_NLL={st['mean_nll']:.3f}")


# ------------------------- Factual Chat vs Raw Probe Suite -------------------------

def evaluate_factual(
    ckpt_path: Path,
    suite_path: Path,
    device: str,
    max_new: int = 48,
    rep_penalty: float = 1.15,
    user_prefix: str | None = None,
    tool_guide: str | None = None,
) -> dict:
    """Pair chat-wrapped factual QA with unchanged raw completion probes."""
    items, sha = _load_suite_jsonl(suite_path)
    model, saved = load_checkpoint(ckpt_path, device)
    model.eval()
    encode, decode = load_tokenizer(saved)
    block_size = saved["dimensions"][0]
    use_chat = saved.get("tokenizer_type") == "hf_bpe" and len(encode("<|end|>")) == 1
    end_tok = "<|end|>" if use_chat else ""
    rep_ignore = {encode(t)[0] for t in ("<|user|>", "<|assistant|>", "<|end|>")} if use_chat else None

    cat = defaultdict(
        lambda: {
            "n": 0, "chat_acc": 0, "strict_acc": 0, "stopped": 0, "rep_loop": 0,
            "boiler": 0, "concise": 0, "words": 0, "chat_nll": 0.0, "chat_toks": 0,
            "chat_bytes": 0, "raw_top1": 0, "raw_ranks": [], "raw_nlls": [],
        }
    )
    rows = []

    for it in items:
        user_text = (
            f"{user_prefix}\n{it['user']}"
            if use_chat and user_prefix and not it["user"].lstrip().startswith("[saved:")
            else it["user"]
        )
        if use_chat and tool_guide and not user_text.lstrip().startswith(tool_guide):
            user_text = f"{tool_guide}\n{user_text}"
        chat_prompt = f"<|user|>\n{user_text}\n<|assistant|>\n" if use_chat else f"Q: {it['user']}\nA:"
        txt, stopped = _generate_reply(
            model, encode, decode, chat_prompt, end_tok, block_size, device, max_new, rep_penalty, rep_ignore
        )
        has_ans = any(_contains_token_phrase(txt, a) for a in it["accepted"])
        has_dist = any(_contains_token_phrase(txt, d) for d in it.get("distractors", []))
        rep_loop = _has_rep_loop(txt)
        boiler = bool(_BOILER_RE.search(txt))
        words = len(txt.split())
        concise = 0 < words <= 25
        strict = has_ans and (not has_dist) and (not rep_loop)

        chat_nll, chat_toks, chat_bytes, _ = _score_ref_nll(
            model, encode, chat_prompt, it["expected_assistant"], end_tok, block_size, device
        )
        raw_full = _eval_raw_probe(model, encode, decode, it["raw_prompt"], it["raw_target"], device)
        raw = {
            "rank": raw_full["first_tok_rank"],
            "prob": raw_full["first_tok_prob"],
            "nll": raw_full["nll"],
            "top1": raw_full["top1"],
            "top1_hit": raw_full["top1_hit"],
        }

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

        rows.append({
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
        })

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
        k: sum(v[k] for v in cat.values())
        for k in ("n", "chat_acc", "strict_acc", "stopped", "rep_loop", "boiler", "concise", "words", "chat_nll", "chat_toks", "chat_bytes", "raw_top1")
    }
    total["raw_ranks"] = [r for v in cat.values() for r in v["raw_ranks"]]
    total["raw_nlls"] = [r for v in cat.values() for r in v["raw_nlls"]]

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


def _run_manifest(args: argparse.Namespace) -> None:
    results, skipped = [], []
    amp_dtype = torch.bfloat16 if (args.device == "cuda" and torch.cuda.is_bf16_supported()) else torch.float16
    for ckpt in args.checkpoints:
        try:
            results.append(
                evaluate_checkpoint_on_manifest(
                    ckpt, manifest_path=args.manifest, eval_batches=args.eval_batches,
                    batch_size=args.batch_size, eval_seed=args.eval_seed,
                    device=args.device, use_amp=args.amp, amp_dtype=amp_dtype,
                )
            )
        except ValueError as exc:
            skipped.append((str(ckpt), str(exc)))
            print(f"[SKIPPED] {ckpt}: {exc}", file=sys.stderr)
    if not results:
        raise SystemExit(1)

    m_sha = results[0]["manifest_sha256"][:12]
    print(f"\n=== Held-Out Manifest Eval ({args.manifest} | sha256={m_sha}) ===")
    print("Note: Only BPB/BPC are comparable across checkpoints with different tokenizers.\n")
    header = f"{'Checkpoint':<34} {'Tok':<7} {'V':>6} {'L':>3} {'Loss ↓':>8} {'PPL*':>8} {'BPB ↓':>8} {'BPC ↓':>8}"
    print(header)
    print("-" * len(header))
    for r in results:
        m, o = r["model"], r["overall"]
        print(
            f"{Path(m['checkpoint']).name:<34} {m['tokenizer_type']:<7} {m['vocab_size']:>6} {m['dimensions']['n_layer']:>3} "
            f"{_fmt(o['nll_nats_per_token']):>8} {_fmt(o['ppl_per_token'], 2):>8} "
            f"{_fmt(o['bits_per_byte']):>8} {_fmt(o['bits_per_char']):>8}"
        )
        for src, d in r["per_source"].items():
            print(
                f"  └─ {src:<31} {'':<7} {'':>6} {'':>3} "
                f"{_fmt(d['nll_nats_per_token']):>8} {_fmt(d['ppl_per_token'], 2):>8} "
                f"{_fmt(d['bits_per_byte']):>8} {_fmt(d['bits_per_char']):>8}"
            )
    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps({"results": results, "skipped": skipped}, indent=2) + "\n", encoding="utf-8")
        print(f"\nSaved evaluation report: {args.out}")


def _run_fixed(args: argparse.Namespace, suite_path: Path) -> None:
    results, skipped = [], []
    for ckpt in args.checkpoints:
        try:
            results.append(evaluate_checkpoint(ckpt, suite_path=suite_path, device=args.device, use_amp=args.amp))
        except ValueError as exc:
            skipped.append((str(ckpt), str(exc)))
            print(f"[SKIPPED] {ckpt}: {exc}", file=sys.stderr)
    if not results:
        raise SystemExit(1)

    suite_sha = results[0]["suite_sha256"][:12]
    print(f"\n=== NousGPT Fixed Eval Suite ({results[0]['suite_version']} | {suite_path} | sha256={suite_sha}) ===")
    print("Note: Only BPB (bits/byte) and BPC (bits/char) are comparable across tokenizers.")
    print("      Tracks are reported separately — never blend 'lm' and 'assistant_only'.\n")
    for track in sorted({t for r in results for t in r["tracks"]}):
        print(f"--- Track: {track} ---")
        header = f"{'Checkpoint':<34} {'Stage':<9} {'Tok':<7} {'V':>6} {'T':>5} {'BPB ↓':>8} {'BPC ↓':>8} {'PPL*':>8} {'Toks':>7}"
        print(header)
        print("-" * len(header))
        for r in results:
            if track not in r["tracks"]:
                continue
            m, o = r["model"], r["tracks"][track]["overall"]
            print(
                f"{Path(m['checkpoint']).name:<34} {m['stage']:<9} {m['tokenizer_type']:<7} "
                f"{m['vocab_size']:>6} {m['dimensions']['block_size']:>5} "
                f"{_fmt(o['bits_per_byte']):>8} {_fmt(o['bits_per_char']):>8} "
                f"{_fmt(o['ppl_per_token'], 2):>8} {o['tokens_scored']:>7}"
            )
            for domain, d in r["tracks"][track]["domains"].items():
                print(
                    f"  └─ {domain:<31} {'':<9} {'':<7} {'':>6} {'':>5} "
                    f"{_fmt(d['bits_per_byte']):>8} {_fmt(d['bits_per_char']):>8} "
                    f"{_fmt(d['ppl_per_token'], 2):>8} {d['tokens_scored']:>7}"
                )
        print("* PPL is per-token and only comparable between runs with the exact same tokenizer.\n")
    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps({"results": results, "skipped": skipped}, indent=2) + "\n", encoding="utf-8")
        print(f"Saved evaluation report: {args.out}")


# ------------------------- Multi-Turn Routing Suite -------------------------

def _routing_cmd_name(text: str) -> str:
    from tools import parse_tool_call

    call, err = parse_tool_call(text.strip())
    if err is not None:
        return "invalid_call"
    if call is None:
        return "none"
    t, a = call["tool"], call["action"]
    mapping = {
        ("personal_data", "memory.store"): "@mem.save",
        ("personal_data", "memory.retrieve"): "@mem.find",
        ("personal_data", "memory.update"): "@mem.update",
        ("personal_data", "memory.delete"): "@mem.del",
        ("personal_data", "task.create"): "@task.add",
        ("personal_data", "task.list"): "@task.list",
        ("personal_data", "task.complete"): "@task.done",
        ("calculator", "calculate"): "@calc",
        ("datetime", "now"): "@time",
        ("web_search", "search"): "@search",
    }
    return mapping.get((t, a), f"{t}.{a}")


def _check_routing_args(expected_cmd: str, actual_text: str, arg_contains: list[str] | None) -> bool:
    if not arg_contains:
        return True
    low = actual_text.lower()
    if expected_cmd == "@calc":
        compact = re.sub(r"\s+", "", low)
        return all(re.sub(r"\s+", "", a.lower()) in compact for a in arg_contains)
    return all(a.lower() in low for a in arg_contains)


def evaluate_routing(
    ckpt_path: Path,
    suite_path: Path,
    device: str,
    max_new: int = 80,
    rep_penalty: float = 1.1,
    header_mode: str = "every",
    tool_guide: str | None = None,
) -> dict:
    """Evaluate multi-turn tool selection, args, unnecessary calls, topic switches, and post-tool replies."""
    import tempfile
    from tools import format_index_header, format_tool_result, run_tool_call_text

    items, sha = _load_suite_jsonl(suite_path)
    model, saved = load_checkpoint(ckpt_path, device)
    model.eval()
    encode, decode = load_tokenizer(saved)
    block_size = saved["dimensions"][0]
    use_chat = saved.get("tokenizer_type") == "hf_bpe" and len(encode("<|end|>")) == 1
    end_tok = "<|end|>" if use_chat else ""
    rep_ignore = {encode(t)[0] for t in ("<|user|>", "<|assistant|>", "<|end|>")} if use_chat else None

    stats = {
        "scenarios": len(items),
        "turns": 0,
        "tool_sel_ok": 0,
        "arg_total": 0,
        "arg_ok": 0,
        "no_tool_turns": 0,
        "unnecessary_calls": 0,
        "tool_expected_turns": 0,
        "tp_tool": 0,
        "fp_tool": 0,
        "fn_tool": 0,
        "switch_turns": 0,
        "switch_ok": 0,
        "post_tool_turns": 0,
        "interp_ok": 0,
        "post_conv_ok": 0,
        "invalid_calls": 0,
    }
    by_tag = defaultdict(lambda: {"n": 0, "ok": 0})
    details = []

    for sc in items:
        with tempfile.TemporaryDirectory() as tmp:
            db = Path(tmp) / "personal_data.json"
            # Optional seed state for scenarios testing update/find/done/error directly.
            for seed_call in sc.get("seed_calls", []):
                run_tool_call_text(seed_call, data_path=db)

            def mock_search(payload, timeout, _sc=sc):
                q = payload.get("query", "").lower()
                fixtures = _sc.get("search_fixtures", {})
                for key, hits in fixtures.items():
                    if key.lower() in q:
                        return {"results": hits}
                return {
                    "results": [
                        {
                            "title": f"Info: {payload.get('query', '')}",
                            "url": "https://example.com/result",
                            "content": f"Summary for {payload.get('query', '')}.",
                        }
                    ]
                }

            ctx = ""
            sc_turns = []
            for ti, turn in enumerate(sc["turns"]):
                user_msg = turn["user"]
                use_hdr = (header_mode == "every") or (header_mode == "first" and ti == 0)
                if use_hdr:
                    hdr = format_index_header(db)
                    user_block = f"{hdr}\n{user_msg}"
                else:
                    hdr = None
                    user_block = user_msg
                if ti == 0 and tool_guide:
                    user_block = f"{tool_guide}\n{user_block}"

                ctx += f"<|user|>\n{user_block}\n<|assistant|>\n"
                reply, stopped = _generate_reply(
                    model, encode, decode, ctx, end_tok, block_size, device, max_new, rep_penalty, rep_ignore
                )
                ctx += f"{reply}{end_tok}\n"

                expected = turn["expected_tool"]
                actual = _routing_cmd_name(reply)
                sel_ok = actual == expected
                stats["turns"] += 1
                stats["tool_sel_ok"] += int(sel_ok)
                if actual == "invalid_call":
                    stats["invalid_calls"] += 1

                if expected == "none":
                    stats["no_tool_turns"] += 1
                    if actual != "none":
                        stats["unnecessary_calls"] += 1
                        stats["fp_tool"] += 1
                else:
                    stats["tool_expected_turns"] += 1
                    if actual == "none":
                        stats["fn_tool"] += 1
                    else:
                        stats["tp_tool"] += 1
                    if sel_ok and turn.get("arg_contains"):
                        stats["arg_total"] += 1
                        arg_ok = _check_routing_args(expected, reply, turn.get("arg_contains"))
                        stats["arg_ok"] += int(arg_ok)
                    elif sel_ok:
                        stats["arg_total"] += 1
                        stats["arg_ok"] += 1
                        arg_ok = True
                    else:
                        arg_ok = False
                if expected == "none":
                    arg_ok = sel_ok

                is_sw = bool(turn.get("switch"))
                if is_sw:
                    stats["switch_turns"] += 1
                    stats["switch_ok"] += int(sel_ok)

                tag = turn.get("tag", "general")
                by_tag[tag]["n"] += 1
                by_tag[tag]["ok"] += int(sel_ok)

                tool_wire = None
                final_reply = None
                interp_ok = None
                conv_ok = None
                if actual not in ("none", "invalid_call"):
                    tool_res = run_tool_call_text(reply, data_path=db, api_key="mock", search_transport=mock_search)
                    if tool_res is not None:
                        tool_wire = format_tool_result(tool_res)
                        ctx += f"<|user|>\n{tool_wire}\n<|assistant|>\n"
                        final_reply, f_stopped = _generate_reply(
                            model, encode, decode, ctx, end_tok, block_size, device, max_new, rep_penalty, rep_ignore
                        )
                        ctx += f"{final_reply}{end_tok}\n"
                        f_rep = _has_rep_loop(final_reply)
                        conv_ok = bool(f_stopped and not f_rep and final_reply.strip())
                        stats["post_tool_turns"] += 1
                        stats["post_conv_ok"] += int(conv_ok)
                        if sel_ok and turn.get("result_contains"):
                            low_f = final_reply.lower()
                            interp_ok = any(s.lower() in low_f for s in turn["result_contains"])
                            stats["interp_ok"] += int(interp_ok)
                        elif sel_ok:
                            interp_ok = conv_ok
                            stats["interp_ok"] += int(interp_ok)

                sc_turns.append({
                    "turn": ti + 1,
                    "user": user_msg,
                    "header": hdr,
                    "expected": expected,
                    "actual": actual,
                    "sel_ok": sel_ok,
                    "arg_ok": arg_ok,
                    "reply": reply.strip(),
                    "tool_wire": tool_wire,
                    "final_reply": final_reply.strip() if final_reply is not None else None,
                    "interp_ok": interp_ok,
                    "conv_ok": conv_ok,
                })
            details.append({"id": sc["id"], "category": sc.get("category", "mixed"), "turns": sc_turns})

    overall = {
        "scenarios": stats["scenarios"],
        "turns": stats["turns"],
        "tool_selection_acc": round(stats["tool_sel_ok"] / max(1, stats["turns"]), 4),
        "tool_precision": round(stats["tp_tool"] / max(1, stats["tp_tool"] + stats["fp_tool"]), 4),
        "tool_recall": round(stats["tp_tool"] / max(1, stats["tp_tool"] + stats["fn_tool"]), 4),
        "arg_acc_on_selected": round(stats["arg_ok"] / max(1, stats["arg_total"]), 4),
        "unnecessary_tool_rate": round(stats["unnecessary_calls"] / max(1, stats["no_tool_turns"]), 4),
        "topic_switch_acc": round(stats["switch_ok"] / max(1, stats["switch_turns"]), 4),
        "result_interp_acc": round(stats["interp_ok"] / max(1, stats["post_tool_turns"]), 4),
        "post_tool_conv_pass": round(stats["post_conv_ok"] / max(1, stats["post_tool_turns"]), 4),
        "invalid_calls": stats["invalid_calls"],
    }
    return {
        "suite": str(suite_path),
        "suite_sha256": sha,
        "checkpoint": str(ckpt_path),
        "header_mode": header_mode,
        "overall": overall,
        "by_tag": {k: {"n": v["n"], "acc": round(v["ok"] / max(1, v["n"]), 4)} for k, v in sorted(by_tag.items())},
        "raw_counts": stats,
        "scenarios": details,
    }


def _resolve_suite(spec: str) -> tuple[str, Path]:
    aliases = {
        "fixed": ("fixed", Path(DEFAULT_SUITE_PATH)),
        "conv": ("conv", CONV_SUITE_PATH),
        "factual": ("factual", FACTUAL_SUITE_PATH),
        "routing": ("routing", ROUTING_SUITE_PATH),
    }
    if spec in aliases:
        return aliases[spec]
    p = Path(spec)
    if p == CONV_SUITE_PATH or p.name.startswith("conv_"):
        return "conv", p
    if p == FACTUAL_SUITE_PATH or p.name.startswith("factual_"):
        return "factual", p
    if p == ROUTING_SUITE_PATH or p.name.startswith("routing_"):
        return "routing", p
    return "fixed", p


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate NousGPT checkpoints (fixed, conv, factual, or manifest).")
    parser.add_argument("checkpoints", nargs="+", type=Path, help="One or more checkpoint paths to evaluate.")
    parser.add_argument(
        "--suite",
        default="fixed",
        help="Suite alias ('fixed', 'conv', 'factual', 'routing') or explicit JSONL path (default: fixed).",
    )
    parser.add_argument("--manifest", type=Path, default=None, help="Held-out shard manifest.json.")
    parser.add_argument("--eval-batches", type=int, default=20, help="Batches per source (--manifest).")
    parser.add_argument("--batch-size", type=int, default=8, help="Batch size (--manifest).")
    parser.add_argument("--eval-seed", type=int, default=456, help="Eval RNG seed (--manifest).")
    parser.add_argument("--max-new", type=int, default=None, help="Max reply tokens (conv=100, factual=48).")
    parser.add_argument("--rep-penalty", type=float, default=1.15, help="Repetition penalty (conv/factual).")
    parser.add_argument(
        "--user-prefix",
        type=str,
        default=None,
        help="Optional prefix prepended to every non-tool user message (e.g. '[saved: none | tasks: 0]').",
    )
    parser.add_argument(
        "--header-mode",
        choices=("every", "first", "none"),
        default="every",
        help="Live '[saved: ... | tasks: N]' header placement for --suite routing (default: every).",
    )
    parser.add_argument(
        "--tool-guide",
        action="store_true",
        help="Prepend static tools.TOOL_GUIDE once at turn 1 (separate from per-turn state header).",
    )
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--amp", action="store_true", help="Enable mixed-precision autocast on CUDA.")
    parser.add_argument("--out", type=Path, default=None, help="Optional JSON report path (fixed/manifest).")
    parser.add_argument("--out-dir", type=Path, default=Path("eval/reports"), help="Report dir (conv/factual).")
    args = parser.parse_args()

    if args.manifest is not None:
        _run_manifest(args)
        return

    mode, suite_path = _resolve_suite(args.suite)
    guide_text = None
    if args.tool_guide:
        from tools import TOOL_GUIDE

        guide_text = TOOL_GUIDE
    if mode == "fixed":
        _run_fixed(args, suite_path)
    elif mode == "conv":
        max_new = args.max_new if args.max_new is not None else 100
        args.out_dir.mkdir(parents=True, exist_ok=True)
        for ckpt in args.checkpoints:
            res = evaluate_conv(
                ckpt, suite_path, args.device, max_new, args.rep_penalty, user_prefix=args.user_prefix, tool_guide=guide_text
            )
            _print_conv_report(res)
            out_file = args.out_dir / f"{ckpt.stem}_conv{'_guide' if guide_text else ''}_v1.json"
            out_file.write_text(json.dumps(res, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
            print(f"Saved report -> {out_file}")
    elif mode == "routing":
        max_new = args.max_new if args.max_new is not None else 80
        args.out_dir.mkdir(parents=True, exist_ok=True)
        for ckpt in args.checkpoints:
            res = evaluate_routing(
                ckpt,
                suite_path,
                args.device,
                max_new,
                args.rep_penalty,
                header_mode=args.header_mode,
                tool_guide=guide_text,
            )
            o = res["overall"]
            print(f"\n=== {ckpt} (routing, header_mode={args.header_mode}) ===")
            print(
                f"SCENARIOS={o['scenarios']} TURNS={o['turns']} | "
                f"ToolSel={o['tool_selection_acc']*100:5.1f}% | "
                f"Prec={o['tool_precision']*100:5.1f}% | "
                f"Rec={o['tool_recall']*100:5.1f}% | "
                f"ArgAcc={o['arg_acc_on_selected']*100:5.1f}% | "
                f"Unnec={o['unnecessary_tool_rate']*100:5.1f}% | "
                f"Switch={o['topic_switch_acc']*100:5.1f}% | "
                f"Interp={o['result_interp_acc']*100:5.1f}% | "
                f"PostConv={o['post_tool_conv_pass']*100:5.1f}% | "
                f"Invalid={o['invalid_calls']}"
            )
            for tag, st in res["by_tag"].items():
                print(f"  {tag:<22} {st['acc']*100:5.1f}% ({st['n']} turns)")
            out_file = args.out_dir / f"{ckpt.stem}_routing_{args.header_mode}{'_guide' if guide_text else ''}_v1.json"
            out_file.write_text(json.dumps(res, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
            print(f"Saved report -> {out_file}")
    else:
        max_new = args.max_new if args.max_new is not None else 48
        args.out_dir.mkdir(parents=True, exist_ok=True)
        summaries = []
        for ckpt in args.checkpoints:
            res = evaluate_factual(
                ckpt, suite_path, args.device, max_new, args.rep_penalty, user_prefix=args.user_prefix, tool_guide=guide_text
            )
            out_path = args.out_dir / f"factual_chat_{ckpt.stem}{'_guide' if guide_text else ''}.json"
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
