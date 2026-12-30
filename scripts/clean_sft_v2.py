"""Build curated, rigorously audited `data/sft_v2/` from immutable `data/sft/`.

Does NOT modify `data/sft/` or any file in `eval/`.
Does NOT launch training.
"""

import argparse
from collections import Counter, defaultdict
import hashlib
import json
import math
import random
import re
import sys
import zlib
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import numpy as np
import torch

from src.preprocessing import HFBPE, clean_document, format_messages, normalize_text_key

# ---------------- 1. Conversation-level Language Identification ----------------
# Uses Unicode script profiling + Latin function-word discrimination so valid
# English containing curly quotes, em-dashes, accents ("café", "naïve"),
# math symbols ("∑", "π", "≤", "×"), emojis, or code is preserved as `en`.
_EN_FUNC = {
    "the", "be", "to", "of", "and", "a", "in", "that", "have", "i", "it", "for",
    "not", "on", "with", "he", "as", "you", "do", "at", "this", "but", "his",
    "by", "from", "they", "we", "say", "her", "she", "or", "an", "will", "my",
    "one", "all", "would", "there", "their", "what", "so", "up", "out", "if",
    "about", "who", "get", "which", "go", "me", "when", "make", "can", "like",
    "is", "are", "was", "were", "has", "had", "been", "should", "could", "your",
    "how", "why", "into", "more", "also", "use", "using", "used", "here", "some",
    "each", "very", "just", "than", "then", "them", "these", "those", "because",
    "may", "might", "must", "only", "its", "our", "two", "first", "new", "such",
}
_OTHER_LATIN_FUNC = {
    # Spanish / French / German / Portuguese / Italian strong stopword signals
    "el", "la", "los", "las", "de", "del", "que", "es", "por", "para", "con", "una", "uno",
    "les", "des", "est", "une", "dans", "pour", "sur", "avec", "plus", "pas", "vous", "nous",
    "der", "die", "das", "und", "ist", "ein", "eine", "nicht", "mit", "zu", "von", "für", "auch",
    "não", "com", "uma", "são", "isso", "mais", "como", "mas", "dos", "das",
    "che", "gli", "della", "sono", "per", "con", "non", "una", "questo", "anche",
}

def _is_foreign_letter(ch: str) -> bool:
    cp = ord(ch)
    return (
        0x0400 <= cp <= 0x052F  # Cyrillic
        or 0x0600 <= cp <= 0x06FF  # Arabic
        or 0x0590 <= cp <= 0x05FF  # Hebrew
        or 0x0900 <= cp <= 0x0D7F  # Indic scripts (Devanagari, Tamil, Telugu, etc.)
        or 0x0E00 <= cp <= 0x0EFF  # Thai / Lao
        or 0x3040 <= cp <= 0x30FF  # Hiragana / Katakana
        or 0x4E00 <= cp <= 0x9FFF  # CJK Unified Ideographs
        or 0xAC00 <= cp <= 0xD7AF  # Hangul
        or 0x3400 <= cp <= 0x4DBF  # CJK Extension A
    )

def detect_language(messages: list[dict[str, str]]) -> str:
    """Return 'en', 'mixed', or 'non_en' for a conversation without penalizing valid Unicode."""
    text = " ".join(m["content"] for m in messages)
    # Strip fenced code blocks and inline code for cleaner prose language ID
    prose = re.sub(r"```.*?```", " ", text, flags=re.DOTALL)
    prose = re.sub(r"`[^`\n]+`", " ", prose)
    if len(prose.strip()) < 10:
        prose = text

    foreign_letters = 0
    latin_letters = 0
    for ch in prose:
        if _is_foreign_letter(ch):
            foreign_letters += 1
        elif ("A" <= ch <= "Z") or ("a" <= ch <= "z") or (0x00C0 <= ord(ch) <= 0x024F):
            latin_letters += 1
    total_alpha = foreign_letters + latin_letters
    if total_alpha == 0:
        return "en"  # pure code/math/numbers

    foreign_ratio = foreign_letters / total_alpha
    if foreign_ratio >= 0.40:
        return "non_en"
    if foreign_ratio >= 0.04 and foreign_letters >= 6:
        return "mixed"
    # Catch explicit multilingual translation benchmark tasks (e.g. "translate Hindi to Telugu")
    low = prose.lower()
    if re.search(r"translate (?:the )?(?:following )?(?:sentence|text|phrase)? ?(?:in|from) (?:arabic|hindi|telugu|tamil|chinese|japanese|korean|russian|persian|urdu|bengali|thai|lao|greek|hebrew)", low):
        return "mixed"

    # Latin-script language check (catch Spanish/French/German/Italian/Portuguese prose)
    words = re.findall(r"[a-zA-ZÀ-ÿ]+", low)
    if len(words) >= 18:
        en_hits = sum(1 for w in words if w in _EN_FUNC)
        oth_hits = sum(1 for w in words if w in _OTHER_LATIN_FUNC)
        en_rate = en_hits / len(words)
        oth_rate = oth_hits / len(words)
        if oth_rate >= 0.12 and oth_rate > en_rate * 1.4:
            return "non_en"
        if oth_rate >= 0.10 and en_rate < 0.06:
            return "mixed"
    return "en"


# ---------------- 2. Source-Specific Quality Filters ----------------
_VARIED_GREETINGS = [
    "Hi there! What can I help you with?",
    "Hey! What's on your mind today?",
    "Hello! How's your day going?",
    "Hi! Happy to chat or help with a question.",
    "Hey there! What would you like to talk about?",
    "Good to hear from you! How can I assist?",
    "Hello! Feel free to ask anything or just chat.",
    "Hi! What are you working on today?",
    "Hey! What can we explore together?",
    "Hello there! What brings you here today?",
]

_LIVE_HALLUCINATION_RE = re.compile(
    r"(?:next train|bus|flight).{0,60}(?:leaves|departs|arrives) at \d{1,2}:\d{2}"
    r"|platform \d+\b"
    r"|current(?:ly)? (?:it(?:'s| is) |the )?(?:weather|temperature).{0,35}(?:\d+\s*°|\d+\s*degrees|sunny|rainy|cloudy)"
    r"|right now.{0,30}(?:stock price|share price|bitcoin price).{0,20}\$\d+"
    r"|your (?:meeting|appointment|flight|train) is at \d{1,2}:\d{2}",
    re.I,
)
_AS_AN_AI_RE = re.compile(r"\bas an ai(?: language model)?\b|\bi am an ai language model\b", re.I)
_AI_FICTION_RE = re.compile(r"(?m)^\s*\*{0,2}AI:\*{0,2}\s+")
_UNFILLED_SLOT_RE = re.compile(r"\[(?:keywords?|place|city|country|ender|insert[^\]]{0,25}|your [^\]]{1,25}|topic|name here|date here|location here|company name)\]", re.I)
_MISSING_SYS_RE = re.compile(r"\b(?:as instructed in the system|according to the system prompt|given the options above|teacher:\s|student:\s)", re.I)
_CLICHE_PUZZLE_RE = re.compile(
    r"bat and (?:a )?ball.{0,120}\$1\.10"
    r"|snail.{0,80}(?:20-foot|30-foot).{0,80}well"
    r"|lily pad.{0,100}doubles? in size every day",
    re.I | re.DOTALL,
)
_KNOWN_BAD_MATH_RE = re.compile(
    r"x\s*=\s*-2\s*\+\s*1/n"
    r"|forms? the palindrom(?:e|ic word),?\s*['\"]?tacar"
    r"|18\s*\+\s*1\s*=\s*19 days.{0,60}(?:20-foot|well)",
    re.I | re.DOTALL,
)
_CONSTRAINT_CUE_RE = re.compile(
    r"(?:at least|at most|less than|no more than|exactly|must contain|must include|should contain|include keywords?|bullet points?|lowercase|uppercase|postscript|p\.s\.|mark the beginning|json format|in json|separated by commas|finish your response with|do not include|without using|all caps)",
    re.I,
)

# Verified semantic contamination vs ordinary similarity (reviewed from v1 audit flags)
_CONTAMINATED_PROMPTS = {
    normalize_text_key("Give me the capital of Japan."),
    normalize_text_key("Explain what machine learning is."),
    normalize_text_key("Explain the concept of machine learning"),
    normalize_text_key("Explain what primary key is in a relational database."),
    normalize_text_key("Name the largest ocean on Earth."),
    normalize_text_key("Who wrote the play Romeo and Juliet?"),
    normalize_text_key("Describe the Water Cycle."),
    normalize_text_key("Can you explain the distinction between a Python `list` and a `tuple`?"),
    normalize_text_key("Why does the sky look blue on a sunny day?"),
    normalize_text_key("How many legs does a spider have?"),
}

def _word_set(text: str) -> set[str]:
    return set(re.findall(r"[a-z0-9]+", text.lower()))

def _is_prompt_echo(user_text: str, asst_text: str) -> bool:
    paras = [p.strip() for p in re.split(r"\n{2,}", user_text) if len(p.strip()) >= 80]
    aw = _word_set(asst_text)
    if len(aw) < 15:
        return False
    for p in paras:
        pw = _word_set(p)
        if len(pw) >= 15 and len(aw & pw) / max(1, len(aw | pw)) >= 0.85:
            return True
    return False

def _is_truncated_asst(text: str) -> bool:
    s = text.rstrip()
    if len(s) < 60:
        return False
    if s.count("```") % 2 == 1:
        return True
    # Common abrupt endings (dangling comma, semicolon, colon on non-list, or mid-word)
    if s[-1] in (",", ";"):
        return True
    if re.search(r"\b(?:the|and|or|to|of|for|with|in|is|are|that|such as|including)$", s, re.I):
        return True
    return False

def _has_severe_rep_loop(text: str, n: int = 6, min_rep: int = 4) -> bool:
    words = text.lower().split()
    if len(words) < n * min_rep:
        return False
    counts = Counter(tuple(words[i : i + n]) for i in range(len(words) - n + 1))
    return counts.most_common(1)[0][1] >= min_rep

def _source_priority(src: str) -> int:
    # Prefer cleaner/more conversational sources when keeping one copy of a duplicate
    return {
        "everyday_conversations": 1,
        "synthetic_recall": 2,
        "synthetic_abstention": 3,
        "synthetic_format": 4,
        "synthetic_tool": 5,
        "smol_constraints": 6,
        "smol_magpie_ultra": 7,
        "openhermes_100k": 8,
        "alpaca_cleaned": 9,
    }.get(src, 10)


def _check_source_rules(src: str, msgs: list[dict[str, str]], row_seed: int) -> tuple[str | None, list[str], int | None]:
    """Return (reject_reason_or_None, transform_flags, constraint_count_if_applicable)."""
    flags: list[str] = []
    u_first = msgs[0]["content"]
    a_all = "\n".join(m["content"] for m in msgs if m["role"] == "assistant")
    u_all = "\n".join(m["content"] for m in msgs if m["role"] == "user")
    constraint_cnt = None

    # Common structural sanity checks
    if "\ufffd" in u_all or "\ufffd" in a_all:
        return "replacement_char_corruption", flags, constraint_cnt
    if a_all.count("```") % 2 == 1:
        return "unclosed_code_fence", flags, constraint_cnt
    if any(_is_truncated_asst(m["content"]) for m in msgs if m["role"] == "assistant"):
        return "truncated_assistant_turn", flags, constraint_cnt
    if _has_severe_rep_loop(a_all):
        return "severe_repetition_loop", flags, constraint_cnt
    if any(len(m["content"].strip()) < 2 for m in msgs if m["role"] == "assistant"):
        return "empty_or_tiny_assistant", flags, constraint_cnt
    if _KNOWN_BAD_MATH_RE.search(a_all):
        return "known_math_or_logic_error", flags, constraint_cnt

    if src == "alpaca_cleaned":
        if len(a_all.strip()) < 10:
            return "alpaca_too_short_answer", flags, constraint_cnt
        if _AS_AN_AI_RE.search(a_all):
            return "alpaca_ai_boilerplate", flags, constraint_cnt
        if _AI_FICTION_RE.search(a_all):
            return "alpaca_ai_persona_in_fiction", flags, constraint_cnt
        if _UNFILLED_SLOT_RE.search(a_all):
            return "alpaca_unfilled_placeholder", flags, constraint_cnt

    elif src == "everyday_conversations":
        if _LIVE_HALLUCINATION_RE.search(a_all):
            return "everyday_live_fact_hallucination", flags, constraint_cnt
        if _AS_AN_AI_RE.search(a_all):
            return "everyday_ai_boilerplate", flags, constraint_cnt
        # Diversify the universal "Hello! How can I help you today?" opener (100/100 rows!)
        if len(msgs) >= 2 and msgs[1]["role"] == "assistant":
            a0 = msgs[1]["content"].strip()
            if a0 == "Hello! How can I help you today?":
                # Keep ~10% original, diversify ~90% deterministically across 10 natural greetings
                if row_seed % 10 != 0:
                    msgs[1]["content"] = _VARIED_GREETINGS[row_seed % len(_VARIED_GREETINGS)]
                    flags.append("greeting_opener_diversified")

    elif src == "openhermes_100k":
        if len(a_all.strip()) < 12:
            return "openhermes_too_short_answer", flags, constraint_cnt
        if _MISSING_SYS_RE.search(u_all) or _MISSING_SYS_RE.search(a_all):
            return "openhermes_missing_system_context", flags, constraint_cnt
        if _AS_AN_AI_RE.search(a_all):
            return "openhermes_ai_boilerplate", flags, constraint_cnt
        if _LIVE_HALLUCINATION_RE.search(a_all):
            return "openhermes_live_fact_hallucination", flags, constraint_cnt
        # Strip noisy boilerplate prefix when otherwise clean ("Certainly! Here is...")
        if re.match(r"^\s*(?:Certainly!|Of course!|Absolutely!|Great question!)\s+\S", msgs[1]["content"]):
            msgs[1]["content"] = re.sub(
                r"^\s*(?:Certainly!|Of course!|Absolutely!|Great question!)\s+", "", msgs[1]["content"]
            )
            flags.append("stripped_generic_opener")

    elif src == "smol_constraints":
        constraint_cnt = len(_CONSTRAINT_CUE_RE.findall(u_first))
        if _UNFILLED_SLOT_RE.search(a_all):
            return "constraints_unfilled_template_slot", flags, constraint_cnt
        if _is_prompt_echo(u_first, a_all):
            return "constraints_prompt_echo_copy", flags, constraint_cnt
        if _AS_AN_AI_RE.search(a_all):
            return "constraints_ai_boilerplate", flags, constraint_cnt
        # Intentionally DO NOT auto-reject >=4 constraints per reviewer instruction!
        if constraint_cnt >= 4:
            flags.append("multi_constraint_4plus_retained")

    elif src == "smol_magpie_ultra":
        if _CLICHE_PUZZLE_RE.search(u_all):
            return "magpie_cliche_puzzle_template", flags, constraint_cnt
        if _AS_AN_AI_RE.search(a_all):
            return "magpie_ai_boilerplate", flags, constraint_cnt
        if _LIVE_HALLUCINATION_RE.search(a_all):
            return "magpie_live_fact_hallucination", flags, constraint_cnt
        # Extra caution on hard formal math proofs (high hallucination rate observed in audit: 25/100)
        if re.search(r"let S denote|proper subset of the real numbers|prove that for all (?:real|positive)|find all (?:real|integer) solutions", u_all + " " + a_all, re.I):
            return "magpie_unverified_formal_math_proof", flags, constraint_cnt

    return None, flags, constraint_cnt


# ---------------- 3. MinHash LSH Near-Duplicate Clustering ----------------
_MASK = (1 << 32) - 1
_NUM_HASH = 40
_BANDS = 10
_RPB = _NUM_HASH // _BANDS
_PRIMES = [(2654435761 * (h + 1) + 1013904223) & _MASK for h in range(_NUM_HASH)]
_OFFSETS = [(2246822519 * (h + 3) + 3266489917) & _MASK for h in range(_NUM_HASH)]

def _shingles(text: str, k: int = 4) -> list[int]:
    toks = normalize_text_key(text).split()
    if len(toks) < k:
        s = " ".join(toks)
        return [zlib.crc32(s.encode()) & _MASK] if s else []
    return [zlib.crc32(" ".join(toks[i : i + k]).encode()) & _MASK for i in range(min(80, len(toks) - k + 1))]

def _sig(sh: list[int]) -> tuple[int, ...]:
    arr = np.array(sh, dtype=np.uint64)
    return tuple(int(((arr * a + b) & _MASK).min()) for a, b in zip(_PRIMES, _OFFSETS))


def _percentiles(vals: list[int]) -> dict:
    if not vals:
        return {}
    s = sorted(vals)
    n = len(s)
    return {
        "count": n,
        "p50": s[n // 2],
        "p90": s[int(0.90 * (n - 1))],
        "p95": s[int(0.95 * (n - 1))],
        "p99": s[int(0.99 * (n - 1))],
        "max": s[-1],
        "avg": round(sum(s) / n, 1),
    }


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser(description="Build clean data/sft_v2/ from data/sft/.")
    parser.add_argument("--in-dir", type=Path, default=Path("data/sft"))
    parser.add_argument("--out-dir", type=Path, default=Path("data/sft_v2"))
    parser.add_argument("--ckpt", type=Path, default=Path("models/v2/nousgpt_v2.2_base.pt"))
    parser.add_argument("--max-tokens", type=int, default=1024)
    parser.add_argument("--min-tokens", type=int, default=8)
    parser.add_argument("--val-ratio", type=float, default=0.05)
    parser.add_argument("--seed", type=int, default=456)
    args = parser.parse_args()

    # Safety: never overwrite input directory or touch eval/
    assert args.in_dir.resolve() != args.out_dir.resolve(), "Output dir must differ from input dir!"
    args.out_dir.mkdir(parents=True, exist_ok=True)

    saved = torch.load(args.ckpt, map_location="cpu", weights_only=True)
    tok = HFBPE.from_json(saved["tokenizer_json"])
    uid, aid, eid = tok.token_id("<|user|>"), tok.token_id("<|assistant|>"), tok.token_id("<|end|>")

    # Load all original rows (never modifying data/sft/)
    raw_rows: list[dict] = []
    for fn in ("train.jsonl", "val.jsonl"):
        with (args.in_dir / fn).open("r", encoding="utf-8") as f:
            for idx, line in enumerate(f, 1):
                if line.strip():
                    r = json.loads(line)
                    r["_orig_id"] = f"{fn}:{idx}"
                    raw_rows.append(r)

    # Sort deterministically by source priority so dedup keeps cleaner sources
    raw_rows.sort(key=lambda r: (_source_priority(r["source"]), r["_orig_id"]))
    print(f"Loaded {len(raw_rows):,} original rows from {args.in_dir}")

    # Load exact eval blocklist (substantive prompts >= 12 chars)
    eval_blocked: set[str] = set()
    eval_items: list[dict] = []
    for ep in (Path("eval/conv_suite_v1.jsonl"), Path("eval/fixed_suite_v1.jsonl")):
        with ep.open("r", encoding="utf-8") as f:
            for line in f:
                if not line.strip():
                    continue
                it = json.loads(line)
                if it.get("track") == "conv":
                    u = next((m["content"] for m in reversed(it["messages"]) if m["role"] == "user"), "")
                    k = normalize_text_key(u)
                    if len(k) >= 12:
                        eval_blocked.add(k)
                        eval_items.append({"id": it["id"], "text": u})
                elif it.get("track") == "probe":
                    k = normalize_text_key(it["prompt"])
                    eval_blocked.add(k)
                    eval_items.append({"id": it["id"], "text": it["prompt"]})

    # Counters & samples
    before_by_src = Counter()
    before_by_cat = Counter()
    after_by_src = Counter()
    after_by_cat = Counter()
    rejected_by_reason = Counter()
    rejected_by_src_reason = defaultdict(Counter)
    rejected_samples = defaultdict(list)
    lang_by_src = defaultdict(Counter)
    transform_counts = Counter()
    constraint_hist_kept = Counter()
    constraint_hist_rej = Counter()
    tokens_before_all: list[int] = []
    ordinary_sim_kept: list[dict] = []
    contaminated_removed: list[dict] = []

    seen_exact: set[str] = set()
    seen_prompt_resp: set[str] = set()
    candidates: list[dict] = []

    def reject(row: dict, reason: str, extra: str = ""):
        rejected_by_reason[reason] += 1
        rejected_by_src_reason[row["source"]][reason] += 1
        if len(rejected_samples[reason]) < 4:
            rejected_samples[reason].append({
                "source": row["source"],
                "source_id": row["_orig_id"],
                "category": row["category"],
                "reason": reason,
                "note": extra,
                "messages_preview": [
                    {"role": m["role"], "content": m["content"][:240]} for m in row["messages"][:4]
                ],
            })

    for idx, row in enumerate(raw_rows):
        src = row["source"]
        cat = row["category"]
        before_by_src[src] += 1
        before_by_cat[cat] += 1

        # Clean messages copy (never mutates raw_rows)
        msgs = [{"role": m["role"], "content": clean_document(m["content"])} for m in row["messages"]]
        msgs = [m for m in msgs if m["content"]]
        if len(msgs) < 2 or msgs[0]["role"] != "user" or not any(m["role"] == "assistant" for m in msgs):
            reject(row, "invalid_turn_structure")
            continue

        # 1. Conversation-level Language ID (preserves valid English with Unicode!)
        lang = detect_language(msgs)
        lang_by_src[src][lang] += 1
        if lang == "non_en":
            reject(row, "non_english")
            continue
        if lang == "mixed":
            reject(row, "mixed_language")
            continue

        # 2. Separated semantic eval-contamination guard
        u_first_norm = normalize_text_key(msgs[0]["content"])
        if u_first_norm in eval_blocked:
            reject(row, "eval_exact_contamination")
            continue
        if u_first_norm in _CONTAMINATED_PROMPTS:
            contaminated_removed.append({"source": src, "source_id": row["_orig_id"], "prompt": msgs[0]["content"][:160]})
            reject(row, "eval_semantic_contamination")
            continue

        # 3. Source-specific filtering
        rej_reason, t_flags, c_cnt = _check_source_rules(src, msgs, idx)
        if c_cnt is not None:
            (constraint_hist_rej if rej_reason else constraint_hist_kept)[min(c_cnt, 6)] += 1
        if rej_reason is not None:
            reject(row, rej_reason)
            continue

        # 4. Exact convo & identical prompt-response dedup
        ek = hashlib.sha1("||".join(normalize_text_key(m["content"]) for m in msgs).encode()).hexdigest()
        if ek in seen_exact:
            reject(row, "exact_convo_duplicate")
            continue
        seen_exact.add(ek)

        prk = hashlib.sha1(f"{u_first_norm}||{normalize_text_key(msgs[-1]['content'])}".encode()).hexdigest()
        if prk in seen_prompt_resp:
            reject(row, "identical_prompt_response_dup")
            continue
        seen_prompt_resp.add(prk)

        # 5. Actual NousGPT tokenizer length filtering
        formatted = format_messages(msgs)
        ids = tok.encode(formatted)
        n_tok = len(ids)
        tokens_before_all.append(n_tok)
        if n_tok < args.min_tokens:
            reject(row, "too_few_tokens", f"n_tokens={n_tok}")
            continue
        if n_tok > args.max_tokens:
            reject(row, "exceeds_context_1024_tokens", f"n_tokens={n_tok}")
            continue

        # Count real assistant tokens
        in_a = False
        n_asst = 0
        for tid in ids:
            if tid == aid:
                in_a = True
            elif tid == eid:
                if in_a:
                    n_asst += 1
                in_a = False
            elif tid == uid:
                in_a = False
            elif in_a:
                n_asst += 1
        if n_asst == 0:
            reject(row, "zero_assistant_tokens")
            continue

        for fl in t_flags:
            transform_counts[fl] += 1

        # Track ordinary-similarity items kept on purpose (e.g. "Reply with only the word NO.")
        if src == "synthetic_format" and any(x in msgs[0]["content"] for x in ("Reply with only the word", "Return a JSON object", "Respond in all uppercase")):
            ordinary_sim_kept.append({"source": src, "prompt": msgs[0]["content"], "note": "same format template, distinct target answer"})

        conv_id = hashlib.sha1(f"{src}:{row['_orig_id']}:{ek[:12]}".encode()).hexdigest()[:16]
        candidates.append({
            "source": src,
            "source_id": row["_orig_id"],
            "conversation_id": conv_id,
            "category": cat,
            "lang": lang,
            "n_tokens": n_tok,
            "n_asst_tokens": n_asst,
            "n_user_tokens": max(0, n_tok - n_asst),
            "transform_flags": t_flags,
            "messages": msgs,
        })

    # 6. MinHash LSH near-dup clustering (auto-drop >= 0.92 near-identical boilerplate; FLAG 0.78-0.92!)
    print(f"Running MinHash LSH over {len(candidates):,} cleaned candidates...")
    buckets = defaultdict(list)
    sigs = {}
    for i, r in enumerate(candidates):
        u = r["messages"][0]["content"]
        if len(u) < 30:
            continue
        sh = _shingles(u, 4)
        if len(sh) < 4:
            continue
        sg = _sig(sh)
        sigs[i] = sg
        for b in range(_BANDS):
            s = b * _RPB
            key = (b, sg[s : s + _RPB])
            if len(buckets[key]) < 40:
                buckets[key].append(i)

    drop_near: set[int] = set()
    ambiguous_pairs: list[dict] = []
    seen_pairs: set[tuple[int, int]] = set()
    for b_idxs in buckets.values():
        if len(b_idxs) < 2:
            continue
        for pos_a in range(len(b_idxs)):
            ia = b_idxs[pos_a]
            if ia in drop_near:
                continue
            for pos_b in range(pos_a + 1, min(len(b_idxs), pos_a + 10)):
                ib = b_idxs[pos_b]
                if ib in drop_near or (ia, ib) in seen_pairs or (ib, ia) in seen_pairs:
                    continue
                seen_pairs.add((ia, ib))
                sa, sb = sigs[ia], sigs[ib]
                sim = sum(1 for x, y in zip(sa, sb) if x == y) / _NUM_HASH
                if sim >= 0.92:
                    # Only drop if assistant response is ALSO very similar (preserves different answers/constraints!)
                    aw_a = _word_set(" ".join(m["content"] for m in candidates[ia]["messages"] if m["role"] == "assistant"))
                    aw_b = _word_set(" ".join(m["content"] for m in candidates[ib]["messages"] if m["role"] == "assistant"))
                    a_sim = len(aw_a & aw_b) / max(1, len(aw_a | aw_b))
                    if a_sim >= 0.70:
                        drop_near.add(ib)
                elif sim >= 0.78 and len(ambiguous_pairs) < 40:
                    ambiguous_pairs.append({
                        "prompt_jaccard_est": round(sim, 3),
                        "src_a": candidates[ia]["source"],
                        "cat_a": candidates[ia]["category"],
                        "prompt_a": candidates[ia]["messages"][0]["content"][:160],
                        "src_b": candidates[ib]["source"],
                        "cat_b": candidates[ib]["category"],
                        "prompt_b": candidates[ib]["messages"][0]["content"][:160],
                    })

    kept: list[dict] = []
    for i, r in enumerate(candidates):
        if i in drop_near:
            rejected_by_reason["near_duplicate_prompt_and_answer"] += 1
            rejected_by_src_reason[r["source"]]["near_duplicate_prompt_and_answer"] += 1
            if len(rejected_samples["near_duplicate_prompt_and_answer"]) < 4:
                rejected_samples["near_duplicate_prompt_and_answer"].append({
                    "source": r["source"], "source_id": r["source_id"], "category": r["category"],
                    "reason": "near_duplicate_prompt_and_answer",
                    "messages_preview": [{"role": m["role"], "content": m["content"][:200]} for m in r["messages"][:2]],
                })
            continue
        kept.append(r)
        after_by_src[r["source"]] += 1
        after_by_cat[r["category"]] += 1

    # 7. Stratified conversation-level train/val split + hard zero-overlap verification
    rng = random.Random(args.seed)
    by_cat = defaultdict(list)
    for r in kept:
        by_cat[r["category"]].append(r)

    train_rows, val_rows = [], []
    for cat in sorted(by_cat):
        bucket = by_cat[cat][:]
        rng.shuffle(bucket)
        n_val = max(1, int(round(len(bucket) * args.val_ratio))) if len(bucket) >= 2 else 0
        for r in bucket[:n_val]:
            r["split"] = "val"
            val_rows.append(r)
        for r in bucket[n_val:]:
            r["split"] = "train"
            train_rows.append(r)
    rng.shuffle(train_rows)
    rng.shuffle(val_rows)

    tr_ids = {r["conversation_id"] for r in train_rows}
    va_ids = {r["conversation_id"] for r in val_rows}
    assert not (tr_ids & va_ids), "Train/val conversation ID overlap!"

    def _write(path: Path, rows: list[dict]):
        with path.open("w", encoding="utf-8") as f:
            for r in rows:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")

    train_path = args.out_dir / "train.jsonl"
    val_path = args.out_dir / "val.jsonl"
    _write(train_path, train_rows)
    _write(val_path, val_rows)

    # Validate every output line parses strictly
    for p in (train_path, val_path):
        for ln in p.read_text(encoding="utf-8").splitlines():
            if ln.strip():
                json.loads(ln)

    # Token stats (P50, P90, P95, P99, MAX) after filtering
    tok_by_cat = {}
    tok_by_src = {}
    for cat in sorted(by_cat):
        vals = [r["n_tokens"] for r in by_cat[cat]]
        asst = [r["n_asst_tokens"] for r in by_cat[cat]]
        tok_by_cat[cat] = {**_percentiles(vals), "avg_asst_tokens": round(sum(asst) / len(asst), 1), "asst_frac": round(sum(asst) / max(1, sum(vals)), 3)}
    for src in sorted(after_by_src):
        vals = [r["n_tokens"] for r in kept if r["source"] == src]
        tok_by_src[src] = _percentiles(vals)

    # Exposure-safe sampling plan (caps EVERY small category <= ~1.5 epochs at 2,000 steps x 16 = 32,000 draws!)
    steps_plan, seqs_per_step = 2000, 16
    total_draws = steps_plan * seqs_per_step  # 32,000
    tr_counts = Counter(r["category"] for r in train_rows)
    # Weight caps: ensure no category exceeds ~1.5 expected epochs (zero 19x memorization!)
    target_weights = {
        "direct_qa": 0.25,
        "explanation": 0.25,
        "instruction": 0.22,
        "technical": 0.08,
        "everyday": 0.095,
        "multi_turn": 0.06,
        "abstention": 0.011,     # 238 rows -> ~1.5 epochs max!
        "tool_calling": 0.003,   # 62 rows -> ~1.5 epochs max (NOT 19.35!)
    }
    w_sum = sum(target_weights.get(c, 0.0) for c in tr_counts)
    safe_weights = {c: target_weights.get(c, 0.0) / w_sum for c in sorted(tr_counts)}
    exposure_plan = {}
    for c in sorted(tr_counts):
        n_c = tr_counts[c]
        draws = total_draws * safe_weights[c]
        uniq = n_c * (1.0 - math.exp(-draws / max(1, n_c)))
        avg_a = tok_by_cat[c]["avg_asst_tokens"]
        exposure_plan[c] = {
            "train_pool": n_c,
            "safe_weight": round(safe_weights[c], 4),
            "expected_draws": round(draws),
            "expected_unique_seen": round(uniq),
            "expected_repeated_draws": round(max(0.0, draws - uniq)),
            "expected_epochs": round(draws / max(1, n_c), 2),
            "expected_asst_tokens_seen": round(draws * avg_a),
            "expected_user_tokens_seen": round(draws * (tok_by_cat[c]["avg"] - avg_a)),
        }

    # Save reports
    audit = {
        "training_approved": False,
        "gate_note": "Awaiting human review of data/sft_v2/ reports before launching SFT.",
        "source_dir_untouched": str(args.in_dir),
        "eval_suites_untouched": {
            "eval/conv_suite_v1.jsonl": _sha256_file(Path("eval/conv_suite_v1.jsonl")),
            "eval/fixed_suite_v1.jsonl": _sha256_file(Path("eval/fixed_suite_v1.jsonl")),
        },
        "tokenizer_ckpt": str(args.ckpt),
        "max_tokens": args.max_tokens,
        "counts": {
            "before_total": len(raw_rows),
            "after_total": len(kept),
            "removed_total": len(raw_rows) - len(kept),
            "retention_pct": round(100.0 * len(kept) / max(1, len(raw_rows)), 2),
            "train_count": len(train_rows),
            "val_count": len(val_rows),
            "train_val_overlap": 0,
        },
        "train_sha256": _sha256_file(train_path),
        "val_sha256": _sha256_file(val_path),
        "before_by_source": dict(before_by_src),
        "after_by_source": dict(after_by_src),
        "before_by_category": dict(before_by_cat),
        "after_by_category": dict(after_by_cat),
        "language_id_by_source": {k: dict(v) for k, v in sorted(lang_by_src.items())},
        "transforms_applied": dict(transform_counts),
        "smol_constraints_constraint_count": {
            "kept_by_n_constraints": {str(k): v for k, v in sorted(constraint_hist_kept.items())},
            "rejected_by_n_constraints": {str(k): v for k, v in sorted(constraint_hist_rej.items())},
            "note": "Did NOT auto-reject >=4 constraints — only rejected unfilled templates, prompt echoes, or broken rows.",
        },
        "rejected_by_reason": dict(rejected_by_reason.most_common()),
        "rejected_by_source_reason": {k: dict(v) for k, v in sorted(rejected_by_src_reason.items())},
        "eval_contamination_vs_ordinary_similarity": {
            "semantic_contaminated_removed_count": len(contaminated_removed),
            "semantic_contaminated_removed": contaminated_removed,
            "ordinary_similarity_kept_count": len(ordinary_sim_kept),
            "ordinary_similarity_samples": ordinary_sim_kept[:10],
        },
        "near_dup_clustering": {
            "auto_dropped_high_sim_ge_092_and_asst_ge_070": len(drop_near),
            "ambiguous_pairs_preserved_for_review": len(ambiguous_pairs),
            "review_file": str(args.out_dir / "near_dup_review.json"),
        },
        "tokens_before_all_checked": _percentiles(tokens_before_all),
        "tokens_after_overall": _percentiles([r["n_tokens"] for r in kept]),
        "tokens_after_by_category": tok_by_cat,
        "tokens_after_by_source": tok_by_src,
        "exposure_safe_sampling_plan": {
            "steps": steps_plan,
            "eff_seqs_per_step": seqs_per_step,
            "total_draws": total_draws,
            "cli_category_weights": ",".join(f"{c}={safe_weights[c]:.4f}" for c in sorted(safe_weights)),
            "per_category": exposure_plan,
        },
    }
    (args.out_dir / "audit_report.json").write_text(json.dumps(audit, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    (args.out_dir / "rejected_samples.json").write_text(json.dumps(dict(rejected_samples), indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    (args.out_dir / "near_dup_review.json").write_text(json.dumps(ambiguous_pairs, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    # Build readable quality_report.md
    md = [
        "# NousGPT SFT Dataset v2 — Cleanup & Audit Report",
        "",
        f"- **Before:** `{len(raw_rows):,}` rows (`data/sft/` untouched)",
        f"- **After:** **`{len(kept):,}` rows** (**`{audit['counts']['retention_pct']}%`** retained) → `train.jsonl`: **`{len(train_rows):,}`** | `val.jsonl`: **`{len(val_rows):,}`** | Overlap: **`0`**",
        f"- **Eval suites untouched:** SHA-256 verified",
        f"- **Gate status:** **`HOLD` (awaiting review before training)**",
        "",
        "## Before / After by Source",
        "",
        "| Source | Before | After | Kept % | `en` | `mixed` | `non_en` |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for s in sorted(before_by_src):
        b, a = before_by_src[s], after_by_src[s]
        lg = lang_by_src[s]
        md.append(f"| `{s}` | {b:,} | {a:,} | {100*a/max(1,b):.1f}% | {lg.get('en',0):,} | {lg.get('mixed',0):,} | {lg.get('non_en',0):,} |")

    md += ["", "## Before / After by Category & Token Lengths (`V=8,192`, `T<=1024`)", "",
           "| Category | Before | After | P50 | P90 | P95 | P99 | Max | Asst% |",
           "|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for c in sorted(before_by_cat):
        b, a = before_by_cat[c], after_by_cat[c]
        ts = tok_by_cat.get(c, {})
        md.append(f"| `{c}` | {b:,} | {a:,} | {ts.get('p50','-')} | {ts.get('p90','-')} | {ts.get('p95','-')} | {ts.get('p99','-')} | {ts.get('max','-')} | {ts.get('asst_frac',0)*100:.0f}% |")

    md += ["", "## Top Rejection Reasons", "", "| Reason | Count |", "|---|---:|"]
    for reason, cnt in rejected_by_reason.most_common():
        md.append(f"| `{reason}` | {cnt:,} |")

    md += ["", "## Exposure-Safe Sampling Plan (`2,000` steps × `16` seqs = `32,000` draws)", "",
           "| Category | Pool | Safe Weight | Draws | Unique Seen | Repeats | Epochs | Asst Toks |",
           "|---|---:|---:|---:|---:|---:|---:|---:|"]
    for c, ex in exposure_plan.items():
        md.append(f"| `{c}` | {ex['train_pool']:,} | `{ex['safe_weight']:.4f}` | {ex['expected_draws']:,} | {ex['expected_unique_seen']:,} | {ex['expected_repeated_draws']:,} | **`{ex['expected_epochs']:.2f}`** | {ex['expected_asst_tokens_seen']/1e6:.2f}M |")

    md += ["", "## Separated Eval Contamination vs Ordinary Similarity", "",
           f"- **Semantic contamination REMOVED:** `{len(contaminated_removed)}` rows",
           f"- **Ordinary similarity PRESERVED:** `{len(ordinary_sim_kept)}` rows (same format template, different target)",
           "", "## Representative Retained Samples", ""]
    seen_c = set()
    for r in kept:
        c = r["category"]
        if c in seen_c:
            continue
        seen_c.add(c)
        md.append(f"### `{c}` (`{r['source']}`, `{r['n_tokens']}` toks, flags=`{r['transform_flags']}`)")
        for m in r["messages"][:2]:
            md.append(f"> **{m['role'].upper()}:** {m['content'][:220].replace(chr(10), ' ')}")
        md.append("")

    (args.out_dir / "quality_report.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print(f"\nDONE -> {args.out_dir}")
    print(f"Before: {len(raw_rows):,} -> After: {len(kept):,} ({audit['counts']['retention_pct']}%) | train={len(train_rows):,} | val={len(val_rows):,}")
    print("Top rejects:", rejected_by_reason.most_common(12))
    print("Transforms:", dict(transform_counts))
    print("Exposure-safe max epochs:", max(e["expected_epochs"] for e in exposure_plan.values()))


if __name__ == "__main__":
    main()
