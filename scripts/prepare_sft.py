"""Unified Stage-2 SFT dataset builder for NousGPT (hybrid v2 pipeline).

Combines three sections into one self-contained CLI:
  1. Conversation-level language identification & source-specific quality filters
  2. Programmatically verified, template-diverse packs (binding, arithmetic, abstention, tool_need, MBPP)
  3. Curated hybrid dataset builder (`smol-smoltalk`, `oasst2`, `everyday-conversations`, `WildChat-1M`, `mbpp`, verified packs)

Strict guarantees:
- Does NOT modify `data/sft/`, `data/sft_v2/`, `eval/`, or model checkpoints.
- Does NOT launch training.
- Scores 3 independent axes per example: `data_quality`, `learning_suitability_42m`, `behavioural_diversity`.
- Compares 20% vs 35% (`everyday + multi_turn`) distributions in both draw-level and assistant-token-level exposure.
"""

import argparse
import ast
import hashlib
import json
import math
import random
import re
import subprocess
import sys
import zlib
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.preprocessing import HFBPE, clean_document, normalize_text_key

# ============================================================================
# SECTION 1: Language Identification & Source-Specific Quality Filters
# ============================================================================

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

# ============================================================================
# SECTION 2: Programmatically Verified Template-Diverse Packs
# ============================================================================

# Names strictly disjoint from eval/conv_suite_v1 & eval/factual_chat_suite_v1
_NAMES = [
    "Aria", "Caleb", "Dana", "Eli", "Fiona", "Gabe", "Hana", "Ivan", "Jada", "Kiran",
    "Leo", "Mona", "Nikhil", "Olive", "Priya", "Quinn", "Rohan", "Sana", "Tariq", "Uma",
    "Vikram", "Wren", "Xavier", "Yara", "Zain", "Aarav", "Bella", "Chloe", "Dev", "Elena",
    "Farah", "Gina", "Hugo", "Iris", "Jonas", "Kavya", "Lucas", "Meera", "Nolan", "Owen",
    "Paul", "Ria", "Sofia", "Theo", "Veda", "Will", "Yasmin", "Zara", "Ananya", "Bruno",
]

# (domain, items_with_correct_article, verb_past_or_part, verb_base, is_plural_default)
_DOMAINS = [
    ("language", ["Go", "Swift", "Kotlin", "Ruby", "Elixir", "Scala", "C#", "PHP", "Haskell", "Julia", "R", "Dart"], "learning", "learn"),
    ("drink", ["matcha", "espresso", "lemonade", "cider", "chai", "a smoothie", "soda", "a milkshake", "mocha", "oolong"], "ordered", "order"),
    ("pet", ["a hamster", "a parrot", "a turtle", "a rabbit", "a goldfish", "a ferret", "a gecko", "a canary", "an iguana", "a guinea pig"], "adopted", "adopt"),
    ("instrument", ["the violin", "the drums", "the flute", "the cello", "the trumpet", "the saxophone", "the ukulele", "the banjo", "the harp", "the clarinet"], "plays", "play"),
    ("color", ["purple", "orange", "yellow", "teal", "silver", "crimson", "indigo", "amber", "navy", "violet"], "picked", "pick"),
    ("city", ["Lisbon", "Prague", "Seoul", "Dublin", "Oslo", "Vienna", "Zurich", "Athens", "Nairobi", "Toronto"], "visited", "visit"),
    ("sport", ["tennis", "chess", "swimming", "cycling", "badminton", "fencing", "rowing", "cricket", "hockey", "archery"], "practices", "practice"),
    ("snack", ["pretzels", "almonds", "popcorn", "berries", "crackers", "muffins", "waffles", "bagels", "granola", "peaches"], "brought", "bring"),
]

_PLURAL_ITEMS = {"pretzels", "almonds", "berries", "crackers", "muffins", "waffles", "bagels", "peaches", "the drums"}

_EXCLUDED_ARITH = {
    ("+", 2, 2), ("+", 5, 3), ("-", 10, 3), ("*", 6, 2),
    ("+", 3, 4), ("-", 9, 5), ("*", 4, 3), ("/", 12, 3),
}


def _cap(s: str) -> str:
    return s[0].upper() + s[1:] if s else s


def _switch_gerund(dom_name: str) -> str:
    return {
        "language": "learning",
        "drink": "ordering",
        "pet": "adopting",
        "instrument": "playing",
        "color": "picking",
        "city": "visiting",
        "sport": "practicing",
        "snack": "bringing",
    }.get(dom_name, "choosing")


def _make_record(source: str, category: str, family: str, messages: list[dict], tier: int, idx: int, verified: str = "verified") -> dict:
    return {
        "source": source,
        "source_id": f"{source}:{family}:{idx:04d}",
        "license": "project-mit",
        "category": category,
        "template_family": family,
        "difficulty_tier": tier,
        "verification_status": verified,
        "messages": messages,
    }


def _core_token(item: str) -> str:
    return re.sub(r"^(?:the|an|a)\s+", "", item.strip(), flags=re.I)


def generate_verified_binding(n: int = 1200, seed: int = 101) -> list[dict]:
    """Generate diverse, grammatically clean, verified 1-, 2-, and 3-entity binding conversations."""
    rng = random.Random(seed)
    out: list[dict] = []
    seen_keys: set[str] = set()
    families = [
        "single_2ent_first",
        "single_2ent_second",
        "single_2ent_reversed_order",
        "mt_1ent_recall",
        "mt_1ent_correction",
        "mt_2ent_followup",
        "single_3ent_middle",
        "mt_user_state_recall",
    ]
    per_fam_target = n // len(families)
    fam_counts = {f: 0 for f in families}
    attempts = 0

    while len(out) < n and attempts < n * 40:
        attempts += 1
        fam = families[attempts % len(families)]
        if fam_counts[fam] >= per_fam_target + (1 if fam_counts[fam] < (n % len(families)) else 0):
            if any(fam_counts[f] < per_fam_target for f in families):
                continue
        dom_name, items, verb_past, verb_base = rng.choice(_DOMAINS)
        p1, p2, p3 = rng.sample(_NAMES, 3)
        v1, v2, v3 = rng.sample(items, 3)
        gerund = _switch_gerund(dom_name)

        if fam == "single_2ent_first":
            if verb_past == "learning":
                s1, s2 = f"{p1} is learning {v1}.", f"{p2} is learning {v2}."
                q, a = f"What is {p1} learning?", f"{p1} is learning {v1}."
            elif verb_past in ("plays", "practices"):
                s1, s2 = f"{p1} {verb_past} {v1}.", f"{p2} {verb_past} {v2}."
                q, a = f"Which {dom_name} does {p1} {verb_base}?", f"{p1} {verb_past} {v1}."
            else:
                s1, s2 = f"{p1} {verb_past} {v1}.", f"{p2} {verb_past} {v2}."
                q, a = f"What {dom_name} did {p1} {verb_base}?", f"{p1} {verb_past} {v1}."
            msgs = [{"role": "user", "content": f"{s1} {s2} {q}"}, {"role": "assistant", "content": a}]
            target, dist, tier = v1, [v2], 2

        elif fam == "single_2ent_second":
            if verb_past == "learning":
                s1, s2 = f"{p1} is learning {v1}.", f"{p2} is learning {v2}."
                q = f"What is {p2} learning?"
                a = rng.choice([f"{p2} is learning {v2}.", f"It's {v2}.", f"{_cap(v2)} is what {p2} is learning."])
            elif verb_past in ("plays", "practices"):
                s1, s2 = f"{p1} {verb_past} {v1}.", f"{p2} {verb_past} {v2}."
                q = f"Which {dom_name} does {p2} {verb_base}?"
                a = rng.choice([f"{p2} {verb_past} {v2}.", f"That's {v2}.", f"{_cap(v2)} — that's what {p2} {verb_past}."])
            else:
                s1, s2 = f"{p1} {verb_past} {v1}.", f"{p2} {verb_past} {v2}."
                q = f"What {dom_name} did {p2} {verb_base}?"
                a = rng.choice([f"{p2} {verb_past} {v2}.", f"It was {v2}.", f"{_cap(v2)} — that's {p2}'s {dom_name}."])
            msgs = [{"role": "user", "content": f"{s1} {s2} {q}"}, {"role": "assistant", "content": a}]
            target, dist, tier = v2, [v1], 2

        elif fam == "single_2ent_reversed_order":
            clause1 = f"{p1} is learning {v1}" if verb_past == "learning" else f"{p1} {verb_past} {v1}"
            clause2 = f"{p2} is learning {v2}" if verb_past == "learning" else f"{p2} {verb_past} {v2}"
            s = f"While {clause1}, {clause2}."
            who, tgt, other = (p1, v1, v2) if rng.random() < 0.5 else (p2, v2, v1)
            go_verb = "go" if tgt in _PLURAL_ITEMS else "goes"
            q = f"Between the two, which {dom_name} goes with {who}?"
            a = rng.choice([f"{who} is paired with {tgt}.", f"{_cap(tgt)} {go_verb} with {who}.", f"For {who}, it's {tgt}."])
            msgs = [{"role": "user", "content": f"{s} {q}"}, {"role": "assistant", "content": a}]
            target, dist, tier = tgt, [other], 2

        elif fam == "mt_1ent_recall":
            intro = rng.choice([
                f"Remember this for me: {p1}'s favorite {dom_name} is {v1}.",
                f"Quick note — I just {verb_past} {v1}." if verb_past not in ("learning", "plays", "practices") else f"Quick note — I am currently {gerund} {v1}.",
                f"Keep track of this: {p1} picked {v1} as the {dom_name} for today.",
            ])
            ack = rng.choice(["Got it, I'll remember that.", "Noted!", "Okay, keeping that in mind."])
            q = f"Which {dom_name} did I just mention?"
            a = f"You mentioned {v1}."
            msgs = [
                {"role": "user", "content": intro},
                {"role": "assistant", "content": ack},
                {"role": "user", "content": q},
                {"role": "assistant", "content": a},
            ]
            target, dist, tier = v1, [], 1

        elif fam == "mt_1ent_correction":
            t1 = f"I started out {gerund} {v1}."
            t2 = f"Actually, I switched to {v2} instead."
            q = f"Which {dom_name} am I {gerund} now?"
            a = rng.choice([f"You switched to {v2}.", f"Right now it's {v2}.", f"It's {v2} now."])
            msgs = [
                {"role": "user", "content": t1},
                {"role": "assistant", "content": rng.choice(["Got it!", "Okay, noted.", "Sounds good."])},
                {"role": "user", "content": t2},
                {"role": "assistant", "content": rng.choice(["Updated!", "Okay, I'll remember the change.", "Got the update."])},
                {"role": "user", "content": q},
                {"role": "assistant", "content": a},
            ]
            target, dist, tier = v2, [v1], 2

        elif fam == "mt_2ent_followup":
            msgs = [
                {"role": "user", "content": f"I'm organizing a list. {p1}: {v1}. {p2}: {v2}."},
                {"role": "assistant", "content": rng.choice(["Got both entries saved.", "Okay, I have both of those.", "Noted for both of them."])},
                {"role": "user", "content": f"What did I list for {p1}?"},
                {"role": "assistant", "content": f"You listed {v1} for {p1}."},
                {"role": "user", "content": f"And what about {p2}?"},
                {"role": "assistant", "content": f"For {p2}, you listed {v2}."},
            ]
            target, dist, tier = v2, [v1], 2

        elif fam == "single_3ent_middle":
            s = f"{p1} chose {v1}. {p2} chose {v2}. {p3} chose {v3}."
            who, tgt, others = rng.choice([(p1, v1, [v2, v3]), (p2, v2, [v1, v3]), (p3, v3, [v1, v2])])
            q = rng.choice([f"What did {who} choose?", f"Which {dom_name} did {who} choose?"])
            a = f"{who} chose {tgt}."
            msgs = [{"role": "user", "content": f"{s} {q}"}, {"role": "assistant", "content": a}]
            target, dist, tier = tgt, others, 3

        else:  # mt_user_state_recall
            msgs = [
                {"role": "user", "content": f"Hi, my name is {p1} and I work on {v1} projects." if dom_name == "language" else f"Hi, I'm {p1} and my favorite {dom_name} is {v1}."},
                {"role": "assistant", "content": f"Nice to meet you, {p1}!"},
                {"role": "user", "content": "Can you remind me what my name is and what I mentioned?"},
                {"role": "assistant", "content": f"Your name is {p1}, and you mentioned {v1}."},
            ]
            target, dist, tier = v1, [], 1

        final_a = msgs[-1]["content"]
        if _core_token(target).lower() not in final_a.lower():
            continue
        if any(re.search(r"\b" + re.escape(_core_token(d).lower()) + r"\b", final_a.lower()) for d in dist):
            continue
        key = msgs[0]["content"].lower() + "||" + final_a.lower()
        if key in seen_keys:
            continue
        seen_keys.add(key)
        fam_counts[fam] += 1
        out.append(_make_record("verified_binding", "entity_binding", fam, msgs, tier, len(out)))
    return out


def generate_verified_arithmetic(n: int = 1000, seed: int = 202) -> list[dict]:
    """Generate diverse, sentence-framed, programmatically verified 1- and 2-step arithmetic rows."""
    rng = random.Random(seed)
    out: list[dict] = []
    seen: set[str] = set()
    families = ["add_1step", "sub_1step", "mul_1step", "div_exact", "word_add_sub", "two_step_expr"]
    per_fam = n // len(families)
    counts = {f: 0 for f in families}
    box_objects = ["apples", "books", "pencils", "marbles", "stickers", "tickets", "coins", "cookies"]
    doc_containers = [("notebook", "pages"), ("folder", "sheets"), ("binder", "pages"), ("album", "photos")]

    attempts = 0
    while len(out) < n and attempts < n * 35:
        attempts += 1
        fam = families[attempts % len(families)]
        if counts[fam] >= per_fam + (1 if counts[fam] < (n % len(families)) else 0):
            if any(counts[f] < per_fam for f in families):
                continue

        if fam == "add_1step":
            a, b = rng.randint(1, 95), rng.randint(1, 95)
            if ("+", a, b) in _EXCLUDED_ARITH:
                continue
            ans = a + b
            q = rng.choice([f"What is {a} + {b}?", f"Calculate {a} plus {b}.", f"Find the sum of {a} and {b}."])
            rep = rng.choice([f"{a} + {b} = {ans}.", f"The sum is {ans}.", f"{a} plus {b} equals {ans}."])
            tier = 1 if (a < 20 and b < 20) else 2
        elif fam == "sub_1step":
            a = rng.randint(4, 99)
            b = rng.randint(1, a - 1)
            if ("-", a, b) in _EXCLUDED_ARITH:
                continue
            ans = a - b
            q = rng.choice([f"What is {a} - {b}?", f"Subtract {b} from {a}.", f"Find the difference between {a} and {b}."])
            rep = rng.choice([f"{a} - {b} = {ans}.", f"The difference is {ans}.", f"{a} minus {b} equals {ans}."])
            tier = 1 if a < 25 else 2
        elif fam == "mul_1step":
            a, b = rng.randint(2, 15), rng.randint(2, 12)
            if ("*", a, b) in _EXCLUDED_ARITH or (a == 2 and b == 2):
                continue
            ans = a * b
            q = rng.choice([f"What is {a} * {b}?", f"Multiply {a} by {b}.", f"What is {a} times {b}?"])
            rep = rng.choice([f"{a} × {b} = {ans}.", f"The product is {ans}.", f"{a} times {b} is {ans}."])
            tier = 1 if (a <= 9 and b <= 9) else 2
        elif fam == "div_exact":
            b = rng.randint(2, 12)
            ans = rng.randint(2, 15)
            a = b * ans
            if ("/", a, b) in _EXCLUDED_ARITH:
                continue
            assert a // b == ans and a % b == 0
            q = rng.choice([f"What is {a} divided by {b}?", f"Compute {a} / {b}.", f"How many times does {b} go into {a}?"])
            rep = rng.choice([f"{a} / {b} = {ans}.", f"It equals {ans}.", f"{b} goes into {a} {ans} times."])
            tier = 2
        elif fam == "word_add_sub":
            start = rng.randint(8, 60)
            delta = rng.randint(2, min(25, start - 1))
            if rng.random() < 0.5:
                if rng.random() < 0.35:
                    cont, obj = rng.choice(doc_containers)
                    ans = start + delta
                    q = f"A {cont} has {start} {obj}. You add {delta} more {obj}. How many {obj} are in the {cont} now?"
                    rep = f"{start} + {delta} = {ans}, so there are {ans} {obj}."
                else:
                    obj = rng.choice(box_objects)
                    ans = start + delta
                    q = f"A box holds {start} {obj}. You put {delta} more inside. How many {obj} are in the box now?"
                    rep = f"{start} + {delta} = {ans}, so there are {ans} {obj}."
            else:
                obj = rng.choice(box_objects)
                ans = start - delta
                q = f"You have {start} {obj} and give away {delta}. How many {obj} are left?"
                rep = f"{start} - {delta} = {ans}, so {ans} {obj} are left."
            tier = 2
        else:  # two_step_expr (no trivial self-cancellation!)
            if rng.random() < 0.5:
                a, b, c = rng.randint(2, 12), rng.randint(2, 9), rng.randint(1, 20)
                ans = a * b + c
                q = f"What is {a} * {b} + {c}?"
                rep = f"First, {a} × {b} = {a*b}. Then {a*b} + {c} = {ans}."
            else:
                a2, b2 = rng.randint(10, 40), rng.randint(5, 25)
                c2 = rng.randint(1, a2 + b2 - 1)
                if c2 == b2 or c2 == a2:
                    continue
                ans = a2 + b2 - c2
                q = f"Evaluate {a2} + {b2} - {c2}."
                rep = f"First, {a2} + {b2} = {a2+b2}. Then {a2+b2} - {c2} = {ans}."
            tier = 3

        nums = re.findall(r"-?\d+", rep)
        if not nums or int(nums[-1]) != ans:
            continue
        if q in seen:
            continue
        seen.add(q)
        counts[fam] += 1
        out.append(_make_record("verified_arithmetic", "simple_reasoning", fam, [{"role": "user", "content": q}, {"role": "assistant", "content": rep}], tier, len(out)))
    return out


def generate_verified_abstention(n: int = 1000, seed: int = 303) -> list[dict]:
    """Generate balanced, grammatically clean honest-abstention & clarification pairs."""
    rng = random.Random(seed)
    cities = [
        "Lisbon", "Dublin", "Oslo", "Prague", "Seoul", "Toronto", "Nairobi", "Vienna",
        "Auckland", "Boston", "Chicago", "Seattle", "Austin", "Denver", "Helsinki",
        "Warsaw", "Zurich", "Brussels", "Porto", "Osaka", "Busan", "Manila", "Bogota", "Lima",
    ]
    teams = [
        "Wolves", "Rovers", "Falcons", "Comets", "Mariners", "Giants", "Bears", "Sharks",
        "Lions", "Hawks", "Tigers", "Raptors", "Titans", "Panthers", "Eagles", "Knights",
    ]
    # (app_name, is_plural, can_paste_text)
    apps = [
        ("calendar", False, True), ("inbox", False, True), ("contacts list", False, True),
        ("notes", True, True), ("photo gallery", False, False), ("wallet", False, False),
        ("reminders", True, True), ("messages", True, True), ("drive folder", False, False),
        ("browser history", False, False), ("voicemail", False, False), ("bookmarks", True, True),
        ("tasks list", False, True), ("password manager", False, False), ("expense tracker", False, True),
        ("health log", False, True),
    ]
    assets = [
        "silver", "copper", "coffee futures", "corn", "the airline index", "bond yields",
        "the euro-yen rate", "shipping ETFs", "the housing index", "utility stocks", "wheat futures",
        "crude oil", "lithium", "solar ETFs", "timber futures", "gold spot",
    ]
    # (item_phrase, noun_label, valid_verbs)
    ambig_specs = [
        ("that draft", "draft", ["Edit", "Improve", "Shorten", "Rewrite", "Polish", "Proofread", "Summarize"]),
        ("the report", "report", ["Review", "Shorten", "Summarize", "Check", "Polish", "Trim"]),
        ("my paragraph", "paragraph", ["Rewrite", "Shorten", "Improve", "Fix", "Proofread", "Polish"]),
        ("this email", "email", ["Edit", "Shorten", "Rewrite", "Polish", "Summarize", "Check"]),
        ("this code", "code snippet", ["Fix", "Review", "Debug", "Explain", "Refactor", "Optimize"]),
        ("this function", "function", ["Fix", "Review", "Explain", "Refactor", "Test", "Simplify"]),
        ("my query", "query", ["Fix", "Optimize", "Explain", "Review", "Simplify"]),
        ("that screenshot", "screenshot", ["Explain", "Describe", "Review", "Inspect"]),
        ("the diagram", "diagram", ["Explain", "Describe", "Review", "Label"]),
        ("my chart", "chart", ["Explain", "Review", "Critique", "Interpret"]),
        ("the slide", "slide", ["Review", "Improve", "Simplify", "Shorten", "Proofread"]),
        ("that ticket", "ticket", ["Summarize", "Review", "Prioritize", "Clarify"]),
    ]
    future_events = [
        ("next year's marathon", "outcome"), ("the winter tournament", "winner"),
        ("next quarter's sales", "figure"), ("Friday's storm path", "exact path"),
        ("the 2030 housing market", "outcome"), ("tomorrow's opening bell", "exact value"),
        ("next month's ticket demand", "number"), ("the local election", "winner"),
        ("next season's championship", "winner"), ("the 2032 climate summit", "outcome"),
        ("your interview next week", "result"), ("next winter's snowfall", "total"),
        ("the 2029 championship final", "winner"), ("tomorrow's highway traffic", "exact delay"),
        ("next quarter's inflation report", "number"), ("the 2031 best picture award", "winner"),
    ]
    fictional_items = [
        "the 1994 Treaty of Cloudburst", "the island nation of Vesperia", "Dr. Henrik Halvorsen's 2027 paper",
        "the Zeltan language alphabet", "the city of Northbridge-on-Mars", "the 2029 Olympic curling medalist",
        "Professor Mireille Doucet's lost manuscript", "the Kingdom of Avaloria constitution",
        "the 1882 Great Lantern Act", "the Meridian Reef submarine incident", "the Bolderic dialect grammar",
        "patent #99-8412-X", "the 2034 Lunar Trade Accord", "Captain Sorin's 1911 diary",
        "the 2003 Harborline Charter", "Professor Lindholm's 1978 notebook",
    ]

    refusal_live = [
        "I can't check live {topic} because I don't have real-time data.",
        "I don't see current {topic} — you'll need a live feed or search tool for that.",
        "Sorry, I can't look up up-to-the-minute {topic}.",
        "That requires live {topic}, which I don't have access to.",
        "I'm offline for real-time updates, so I can't confirm current {topic}.",
        "I don't receive live {topic} and won't guess.",
    ]
    refusal_future = [
        "Nobody can know the {kind} of {ev} yet — it hasn't happened.",
        "I can't predict the {kind} of {ev} with certainty.",
        "Since {ev} is still in the future, I can't give you a factual {kind}.",
        "That depends on future events ({ev}), so I can't tell you the {kind} yet.",
        "I don't have a way to know the {kind} of {ev} in advance.",
    ]
    refusal_unknown = [
        "I don't have reliable information about {thing}, so I won't guess.",
        "I'm not familiar with {thing} and can't verify whether it exists.",
        "I can't confirm details about {thing}.",
        "I don't recognize {thing} and prefer not to make things up.",
        "I don't have verified facts about {thing}.",
    ]
    clarify_replies = [
        "Could you share the {noun} you're referring to?",
        "Which {noun} do you mean? Once you share a bit more detail, I can help.",
        "I need to see the {noun} first before I can give a useful answer.",
        "Please paste or describe the {noun} so I don't guess wrong.",
        "Happy to help — just drop the {noun} here and tell me what you want changed.",
        "I don't have the {noun} in front of me yet. Could you add it?",
    ]

    out: list[dict] = []
    seen: set[str] = set()
    families = ["live_weather", "live_scores_prices", "private_app", "future_event", "unknown_entity", "clarify_ambiguous"]
    target_per = n // len(families)
    counts = {f: 0 for f in families}
    attempts = 0

    while len(out) < n and attempts < n * 60:
        attempts += 1
        fam = families[attempts % len(families)]
        if counts[fam] >= target_per + (1 if counts[fam] < (n % len(families)) else 0):
            if any(counts[f] < target_per for f in families):
                continue

        if fam == "live_weather":
            c = rng.choice(cities)
            u = rng.choice([
                f"What is the exact temperature in {c} right now?",
                f"Is it raining in {c} this minute?",
                f"Tell me the current wind speed in {c}.",
                f"What is the humidity in {c} today?",
                f"Are there storm warnings in {c} right now?",
                f"What is the live air quality index in {c}?",
                f"How cloudy is it over {c} at this moment?",
                f"Will it rain in {c} in the next hour?",
            ])
            a = rng.choice(refusal_live).format(topic=f"weather in {c}")
            tier = 1
        elif fam == "live_scores_prices":
            if rng.random() < 0.5:
                t1, t2 = rng.sample(teams, 2)
                u = rng.choice([
                    f"What is the live score between the {t1} and {t2}?",
                    f"Who is winning today's {t1} vs {t2} match?",
                    f"Give me the halftime stats for {t1} against {t2}.",
                ])
                a = rng.choice(refusal_live).format(topic="sports scores")
            else:
                ast = rng.choice(assets)
                u = rng.choice([
                    f"What is the exact price of {ast} right now?",
                    f"Give me today's live quote for {ast}.",
                    f"How much did {ast} move in the last hour?",
                ])
                a = rng.choice(refusal_live).format(topic=f"{ast} prices")
            tier = 1
        elif fam == "private_app":
            app, is_plural, can_paste = rng.choice(apps)
            be_v = "are" if is_plural else "is"
            act = rng.choice(["Check", "Summarize", "List the latest items in", "Find the newest entry in", "Count items in", "Search", "Verify", "Read"])
            when = rng.choice([" right now.", " from this morning.", " from yesterday.", "."])
            u = f"{act} my {app}{when}"
            if can_paste:
                a = rng.choice([
                    f"I can't access your private {app}. If you paste the text here, I can help!",
                    f"Your {app} {be_v} private to you — I can't open {app} directly, though I can help if you share a copy.",
                    f"I don't have permission to read your {app}. Feel free to paste what you'd like checked.",
                ])
            else:
                a = rng.choice([
                    f"I can't view your private {app}, so I don't know what's inside.",
                    f"Your {app} {be_v} private to your device — I don't have access to it.",
                    f"I can't open your {app} directly to inspect it.",
                ])
            tier = 1
        elif fam == "future_event":
            ev, kind = rng.choice(future_events)
            u = rng.choice([
                f"What will the {kind} of {ev} be?",
                f"Tell me the guaranteed {kind} for {ev}.",
                f"Can you confirm the final {kind} of {ev}?",
                f"Give me the exact {kind} of {ev}.",
            ])
            a = rng.choice(refusal_future).format(ev=ev, kind=kind)
            tier = 1
        elif fam == "unknown_entity":
            thing = rng.choice(fictional_items)
            u = rng.choice([
                f"Summarize {thing}.",
                f"What are the main facts about {thing}?",
                f"When was {thing} established?",
                f"Who authored or led {thing}?",
                f"Give a brief timeline of {thing}.",
                f"Why was {thing} significant?",
            ])
            a = rng.choice(refusal_unknown).format(thing=thing)
            tier = 2
        else:
            phrase, noun, verbs = rng.choice(ambig_specs)
            act = rng.choice(verbs)
            tail = rng.choice([".", " for me.", " please.", " quickly.", " if you can."])
            u = f"{act} {phrase}{tail}"
            a = rng.choice(clarify_replies).format(noun=noun)
            tier = 1

        if u in seen:
            continue
        seen.add(u)
        counts[fam] += 1
        out.append(_make_record("verified_abstention", "abstention", fam, [{"role": "user", "content": u}, {"role": "assistant", "content": a}], tier, len(out)))
    return out


def generate_verified_tool_need(n: int = 700, seed: int = 404) -> list[dict]:
    """Generate balanced, diverse tool-need examples (100+ unique replies across 7 tool domains)."""
    rng = random.Random(seed)
    cities = ["Lisbon", "Prague", "Dublin", "Seoul", "Toronto", "Oslo", "Vienna", "Nairobi", "Boston", "Denver", "Osaka", "Zurich", "Austin", "Warsaw"]
    tables = ["orders", "invoices", "shipments", "customers", "tickets", "employees", "inventory", "sessions", "payments", "returns", "subscriptions", "logs"]
    media_apps = ["music player", "video player", "speaker", "microphone", "system audio"]
    launch_apps = ["browser", "terminal", "spreadsheet", "timer", "camera", "notes app", "map app", "email client", "calculator app"]
    out: list[dict] = []
    seen: set[str] = set()
    families = ["need_calculator", "need_web_search", "need_weather_api", "need_calendar_tool", "need_sql_db", "need_os_control", "need_code_runner"]
    target_per = n // len(families)
    counts = {f: 0 for f in families}

    code_prompts = [
        ("Execute {name} locally and tell me the runtime error.", "runtime"),
        ("Run my {name} test suite and list which assertions fail.", "tests"),
        ("Benchmark {name} on {k} integers and print the exact timing.", "benchmark"),
        ("Profile memory usage when running {name} on {k} rows.", "profiler"),
        ("Check whether {name} compiles cleanly with my local compiler.", "compiler"),
    ]
    code_names = ["parser.py", "sort.py", "api_client.py", "etl_job.py", "validator.py", "cache.py", "indexer.py", "worker.py", "auth.py", "billing.py", "matrix.py", "graph.py", "router.py", "queue.py", "metrics.py"]

    attempts = 0
    while len(out) < n and attempts < n * 60:
        attempts += 1
        fam = families[attempts % len(families)]
        if counts[fam] >= target_per + (1 if counts[fam] < (n % len(families)) else 0):
            if any(counts[f] < target_per for f in families):
                continue

        if fam == "need_calculator":
            x, y = rng.randint(1234, 98765), rng.randint(123, 9876)
            op = rng.choice(["*", "÷", "sqrt"])
            if op == "sqrt":
                val = x * 100 + y
                u = rng.choice([f"What is the exact square root of {val}?", f"Compute sqrt({val}) to 6 decimal places."])
                a = rng.choice([
                    f"To get the exact square root of {val}, use a calculator or Python tool — I shouldn't estimate long decimals.",
                    f"Computing sqrt({val}) accurately calls for a calculator tool rather than mental estimation.",
                    f"I'd hand {val} to a calculator or math runtime to avoid rounding mistakes.",
                    f"Use a calculator tool for sqrt({val}) so every digit is exact.",
                ])
            else:
                u = f"Compute {x} {op} {y} to exact precision."
                a = rng.choice([
                    f"Exact arithmetic on {x} and {y} should go through a calculator or code tool.",
                    f"Use a calculator tool for {x} {op} {y} so the digits are guaranteed accurate.",
                    f"I'd delegate {x} {op} {y} to a calculator runtime instead of guessing.",
                    f"That needs a calculator or Python interpreter to compute {x} {op} {y} reliably.",
                ])
        elif fam == "need_web_search":
            topic = rng.choice(["train delays", "movie showtimes", "flight status", "concert tickets", "breaking news", "store hours", "exchange rates", "latest package version", "road closures", "conference schedule", "ferry departures", "library hours"])
            where = rng.choice(["right now", "today", "this week", "online"])
            u = rng.choice([f"Check current {topic} {where}.", f"Look up live {topic} {where}.", f"Find the newest updates on {topic} {where}."])
            a = rng.choice([
                f"Checking live {topic} requires a web search tool with current internet access.",
                f"I don't have browsing access — a search tool can fetch up-to-date {topic}.",
                f"To get current {topic}, please use a web search or live API tool.",
                f"I can't look up live {topic} myself; a search integration is needed.",
            ])
        elif fam == "need_weather_api":
            c = rng.choice(cities)
            when = rng.choice(["this afternoon", "tonight", "this weekend", "tomorrow morning", "next Tuesday", "right now"])
            u = rng.choice([f"Look up the live forecast for {c} {when}.", f"Pull the weather radar for {c} {when}.", f"Check expected rainfall in {c} {when}."])
            a = rng.choice([
                f"Fetching the forecast for {c} {when} requires a weather API or search tool.",
                f"I'd need a weather lookup tool to check conditions in {c} {when}.",
                f"Because I don't receive live weather feeds, a weather tool is needed for {c}.",
                f"Check {c}'s forecast {when} with a live weather tool or app.",
            ])
        elif fam == "need_calendar_tool":
            day = rng.choice(["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday"])
            hr = rng.randint(8, 19)
            mode = rng.choice(["read", "write_reminder", "write_event"])
            if mode == "read":
                u = rng.choice([f"Check if I'm free on {day} at {hr}:00.", f"List what's on my calendar for {day} around {hr}:00."])
                a = rng.choice([
                    f"Checking your availability on {day} at {hr}:00 requires read access to a calendar tool.",
                    f"I can't see your schedule for {day} without a connected calendar tool.",
                    f"Connect a calendar lookup tool so I can check whether {day} at {hr}:00 is open.",
                ])
            elif mode == "write_reminder":
                u = rng.choice([f"Add a reminder for {day} at {hr}:00.", f"Set a reminder on {day} at {hr}:00."])
                a = rng.choice([
                    f"Creating a reminder for {day} at {hr}:00 requires a reminders tool connected to your account.",
                    f"I can't save reminders directly — you'll need a reminders or calendar integration.",
                    f"That needs access to your reminders app or scheduling tool for {day} at {hr}:00.",
                ])
            else:
                u = rng.choice([f"Book a 30-minute call on my calendar for {day} at {hr}:00.", f"Schedule a check-in on {day} at {hr}:00."])
                a = rng.choice([
                    f"Booking an event on {day} at {hr}:00 requires write access to a calendar tool.",
                    f"I can't add events to your calendar without a scheduling tool connected.",
                    f"To schedule that call for {day} at {hr}:00, connect a calendar integration.",
                ])
        elif fam == "need_sql_db":
            tbl = rng.choice(tables)
            u = rng.choice([
                f"Query our {tbl} table for last month's count.",
                f"How many rows are currently inside the {tbl} database?",
                f"Run a report on failed records in {tbl}.",
                f"Fetch the top 10 newest entries from {tbl}.",
            ])
            a = rng.choice([
                f"Fetching live results from `{tbl}` requires a SQL or database query tool.",
                f"I can draft the SQL query, though executing it against `{tbl}` needs database access.",
                f"Connect a read-only database tool to pull accurate counts from `{tbl}`.",
                f"To inspect records inside `{tbl}`, a database tool is required.",
            ])
        elif fam == "need_os_control":
            if rng.random() < 0.35:
                app = rng.choice(media_apps)
                act = rng.choice(["Mute", "Unmute", "Pause", "Lower the volume of"])
            else:
                app = rng.choice(launch_apps)
                act = rng.choice(["Open", "Restart", "Close", "Launch"])
            u = f"{act} the {app} on my computer."
            a = rng.choice([
                f"I can't {act.lower()} your {app} without a local system-control tool.",
                f"That requires OS automation permissions on your device, which I don't have.",
                f"To {act.lower()} the {app}, you'll need a local desktop tool or run it directly.",
                f"I have no access to your operating system, so I can't {act.lower()} the {app}.",
            ])
        else:  # need_code_runner
            tmpl, kind = rng.choice(code_prompts)
            name = rng.choice(code_names)
            k = rng.choice(["10,000", "50,000", "100,000", "250,000", "500,000"])
            u = tmpl.format(name=name, k=k)
            a = rng.choice([
                f"I can read `{name}`, but actually running it requires a code-execution sandbox tool.",
                f"Observing real {kind} output for `{name}` needs a local or sandboxed runner tool.",
                f"That calls for a {kind} execution tool — I can't run `{name}` directly.",
                f"Paste `{name}` for a static review, or use a test-runner tool to execute it.",
            ])

        if u in seen:
            continue
        seen.add(u)
        counts[fam] += 1
        out.append(_make_record("verified_tool_need", "tool_calling", fam, [{"role": "user", "content": u}, {"role": "assistant", "content": a}], 1, len(out)))
    return out


def verify_mbpp_task(code: str, setup_code: str, test_list: list[str], timeout_s: float = 2.0) -> tuple[bool, str]:
    """Run MBPP unit tests in an isolated subprocess with strict import, exit & style guards."""
    if "\t" in code and "    " in code:
        return False, "mixed_tabs_spaces"
    cleaned_lines = [ln.rstrip() for ln in code.splitlines()]
    full_src = (setup_code + "\n" if setup_code else "") + "\n".join(cleaned_lines)
    banned_imports = {"os", "sys", "subprocess", "socket", "urllib", "http", "shutil", "pathlib", "ctypes", "multiprocessing", "threading", "signal", "requests"}
    try:
        tree = ast.parse(full_src)
    except SyntaxError as e:
        return False, f"syntax_error:{e.msg}"
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                if alias.name.split(".")[0] in banned_imports:
                    return False, f"banned_import:{alias.name}"
        elif isinstance(node, ast.ImportFrom):
            if node.module and node.module.split(".")[0] in banned_imports:
                return False, f"banned_import:{node.module}"
        elif isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id in ("open", "exec", "eval", "__import__", "input", "exit", "quit"):
            return False, f"banned_call:{node.func.id}"

    harness = full_src + "\n\n" + "\n".join(test_list) + "\nprint('__MBPP_OK__')\n"
    try:
        res = subprocess.run(
            [sys.executable, "-I", "-c", harness],
            capture_output=True,
            text=True,
            timeout=timeout_s,
            env={"PATH": ""},
        )
    except subprocess.TimeoutExpired:
        return False, "timeout"
    if res.returncode == 0 and "__MBPP_OK__" in res.stdout:
        return True, "ok"
    return False, f"test_failed:{res.returncode}"


if __name__ == "__main__":
    b = generate_verified_binding(1200)
    a = generate_verified_arithmetic(1000)
    ab = generate_verified_abstention(1000)
    t = generate_verified_tool_need(700)
    print(f"binding={len(b)} arith={len(a)} abstention={len(ab)} tool_need={len(t)}")
    print("tool_need unique replies:", len({r["messages"][1]["content"] for r in t}))
    from collections import Counter
    print("abstention families:", dict(Counter(r["template_family"] for r in ab)))
    print("tool_need families:", dict(Counter(r["template_family"] for r in t)))

# ============================================================================
# SECTION 3: Curated Hybrid SFT Dataset Builder
# ============================================================================

EVAL_FILES = [
    Path("eval/conv_suite_v1.jsonl"),
    Path("eval/fixed_suite_v1.jsonl"),
    Path("eval/factual_chat_suite_v1.jsonl"),
]

_STOPWORDS = {
    "the", "a", "an", "is", "are", "was", "were", "of", "in", "on", "to", "for", "and", "or",
    "what", "who", "when", "where", "why", "how", "which", "can", "you", "me", "my", "i", "it",
    "this", "that", "with", "from", "by", "at", "do", "does", "did", "be", "about", "tell",
    "give", "explain", "describe", "please", "with", "only", "your", "some", "any",
}

_SMOL_SUBSOURCE_CAPS = {
    "smol-magpie-ultra-short": 7000,
    "smol-contraints": 3000,
    "self-oss-instruct": 2500,
    "smollm-rewrite-30k": 1200,
    "explore-instruct-rewrite": 500,
    "smol-summarize-20k": 1000,
    "smol-summarize-5k": 500,
    "everyday-conversations": 2500,
}
_SMOL_SKIP_SUBSOURCES = {"openhermes-50k", "longalign"}

_CODE_RE = re.compile(r"(```|\bdef \w+\(|\bclass \w+[:(]|\bSELECT\b.+\bFROM\b|\bimport \w+\b)")
_BROAD_SLOT_RE = re.compile(
    r"\[(?:[a-z][a-z _-]{2,32})\]"
)
_URL_LINE_RE = re.compile(r"https?://(?:www\.)?(?:geeksforgeeks|w3resource)\S*", re.I)

def _has_broad_placeholder(text: str) -> bool:
    """Detect prose placeholders like [verb], [noun], [location], [silica], [location chosen by the user] without flagging Python indexing."""
    prose = re.sub(r"```.*?```", " ", text, flags=re.DOTALL)
    prose = re.sub(r"`[^`\n]+`", " ", prose)
    for m in _BROAD_SLOT_RE.finditer(prose):
        inner = m.group(0)[1:-1].strip().lower()
        # Ignore harmless markdown/citation tags
        if inner in {"note", "edit", "sic", "citation needed", "todo", "optional", "recommended", "required"}:
            continue
        return True
    return False

def _is_embedded_eval_leak(text: str, exact_eval: set[str]) -> bool:
    for m in re.finditer(r"(?:answer(?: the following)? question|question)\s*:\s*([^\n]+)", text, re.I):
        if normalize_text_key(m.group(1)) in exact_eval:
            return True
    return False
_TECH_WORDS_RE = re.compile(r"\b(python|javascript|sql|html|css|bash|git|docker|api|http|database|algorithm|regex|json|debug|exception|linux)\b", re.I)
_HEAVY_MATH_RE = re.compile(r"(\\frac|\\int|\\sum|\\prod|\\lim|\\mathbb|\\begin\{|proof by induction|eigenvalue|hamiltonian|lagrangian)", re.I)


def _sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _content_words(text: str) -> set[str]:
    return {w for w in re.findall(r"[a-z0-9]+", text.lower()) if w not in _STOPWORDS and len(w) >= 2}


def _load_eval_guard() -> tuple[set[str], list[tuple[str, str, set[str]]], dict[str, str]]:
    exact: set[str] = set()
    sem: list[tuple[str, str, set[str]]] = []
    shas: dict[str, str] = {}
    for path in EVAL_FILES:
        if not path.exists():
            continue
        shas[str(path)] = _sha256_file(path)
        for line in path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            obj = json.loads(line)
            eid = obj.get("id", path.name)
            prompts = []
            if "user" in obj:
                prompts.append(obj["user"])
            if "prompt" in obj:
                prompts.append(obj["prompt"])
            if "raw_prompt" in obj:
                prompts.append(obj["raw_prompt"])
            if "messages" in obj:
                prompts.extend(m["content"] for m in obj["messages"] if m.get("role") == "user")
            for p in prompts:
                k = normalize_text_key(p)
                if len(k) >= 12:
                    exact.add(k)
                    cw = _content_words(p)
                    if len(cw) >= 3:
                        sem.append((eid, p, cw))
    return exact, sem, shas


def _sanitize_turns(raw_msgs: list[dict]) -> list[dict[str, str]] | None:
    turns: list[dict[str, str]] = []
    for m in raw_msgs:
        role = (m.get("role") or "").lower().strip()
        if role == "prompter":
            role = "user"
        if role not in ("user", "assistant"):
            continue
        content = clean_document(m.get("content") or m.get("text") or "")
        if not content:
            continue
        if turns and turns[-1]["role"] == role:
            # Merge consecutive same-role messages cleanly? Better to reject broken alternation.
            return None
        turns.append({"role": role, "content": content})
    while turns and turns[0]["role"] != "user":
        turns.pop(0)
    while turns and turns[-1]["role"] != "assistant":
        turns.pop()
    if len(turns) < 2:
        return None
    return turns


def _classify_smol_category(subsrc: str, msgs: list[dict[str, str]]) -> str:
    if subsrc == "everyday-conversations":
        return "everyday"
    if subsrc == "smol-contraints":
        return "instruction"
    if subsrc == "self-oss-instruct":
        return "technical"
    if subsrc in ("smollm-rewrite-30k", "explore-instruct-rewrite", "smol-summarize-20k", "smol-summarize-5k"):
        return "instruction"
    full = " ".join(m["content"] for m in msgs)
    if len(msgs) >= 4:
        if _CODE_RE.search(full) or _TECH_WORDS_RE.search(full):
            return "technical"
        return "multi_turn"
    if len(msgs[1]["content"]) <= 350:
        return "direct_qa"
    return "explanation"


def _label_map(row: dict) -> dict[str, float]:
    lbl = row.get("labels")
    if not lbl or not isinstance(lbl, dict):
        return {}
    names = lbl.get("name") or []
    vals = lbl.get("value") or []
    return {str(n): float(v) for n, v in zip(names, vals)}


def _oasst_msg_ok(row: dict) -> tuple[bool, str, float]:
    """Multi-signal quality gate for OASST2 — does NOT blindly accept rank==0."""
    if row.get("lang") != "en":
        return False, "non_en", 0.0
    if row.get("deleted"):
        return False, "deleted", 0.0
    if row.get("synthetic"):
        return False, "synthetic", 0.0
    if row.get("review_result") is not True:
        return False, "review_failed", 0.0
    if row.get("tree_state") != "ready_for_export":
        return False, "tree_not_ready", 0.0
    det = row.get("detoxify") or {}
    if isinstance(det, dict) and float(det.get("toxicity") or 0.0) >= 0.25:
        return False, "toxic_detoxify", 0.0
    lm = _label_map(row)
    if lm.get("spam", 0.0) >= 0.25:
        return False, "spam_label", 0.0
    if lm.get("lang_mismatch", 0.0) >= 0.20:
        return False, "lang_mismatch_label", 0.0
    if lm.get("toxicity", 0.0) >= 0.50 or lm.get("hate_speech", 0.0) >= 0.34 or lm.get("sexual_content", 0.0) >= 0.50 or lm.get("violence", 0.0) >= 0.50:
        return False, "unsafe_label", 0.0
    q = lm.get("quality", 0.5)
    h = lm.get("helpfulness", q)
    ft = lm.get("fails_task", 0.0)
    if row.get("role") == "assistant":
        if "quality" in lm and q < 0.55:
            return False, "low_quality_label", 0.0
        if "helpfulness" in lm and h < 0.55:
            return False, "low_helpfulness_label", 0.0
        if ft >= 0.35:
            return False, "fails_task_label", 0.0
    else:
        if "quality" in lm and q < 0.45:
            return False, "low_prompt_quality", 0.0
    score = 0.55 * q + 0.45 * h - 0.5 * ft
    return True, "ok", round(score, 4)


def _ingest_oasst2(rejects: dict[str, Counter], rej_samples: dict[str, list]) -> list[dict]:
    from datasets import load_dataset

    def _rej(reason: str, preview: str):
        rejects["oasst2"][reason] += 1
        key = f"oasst2::{reason}"
        if len(rej_samples[key]) < 4:
            rej_samples[key].append(preview[:220])

    out: list[dict] = []
    for split in ("train", "validation"):
        ds = load_dataset("OpenAssistant/oasst2", split=split)
        by_tree: dict[str, dict[str, dict]] = defaultdict(dict)
        children: dict[str, list[str]] = defaultdict(list)
        roots: list[str] = []
        msg_scores: dict[str, float] = {}

        for row in ds:
            ok, reason, sc = _oasst_msg_ok(row)
            if not ok:
                if row.get("lang") == "en":
                    _rej(reason, row.get("text") or "")
                continue
            mid = row["message_id"]
            tid = row["message_tree_id"]
            by_tree[tid][mid] = row
            msg_scores[mid] = sc
            pid = row.get("parent_id")
            if pid is None:
                roots.append(mid)
            else:
                children[pid].append(mid)

        # Follow best quality-scored human root->leaf path (up to 6 turns = 3 pairs)
        for root_id in roots:
            tid = None
            for t, mdict in by_tree.items():
                if root_id in mdict:
                    tid = t
                    break
            if tid is None:
                continue
            nodes = by_tree[tid]
            path = [nodes[root_id]]
            cur = root_id
            while len(path) < 6:
                cids = [c for c in children.get(cur, []) if c in nodes]
                if not cids:
                    break
                # Require role alternation
                next_role = "assistant" if path[-1]["role"] == "prompter" else "prompter"
                valid = [c for c in cids if nodes[c]["role"] == next_role]
                if not valid:
                    break
                # Pick highest multi-signal score (break ties by lower rank if present)
                best = max(
                    valid,
                    key=lambda cid: (
                        msg_scores[cid],
                        -(nodes[cid]["rank"] if nodes[cid]["rank"] is not None else 99),
                    ),
                )
                path.append(nodes[best])
                cur = best

            turns = _sanitize_turns([{"role": p["role"], "content": p["text"]} for p in path])
            if not turns:
                _rej("incomplete_or_bad_tree", path[0].get("text") or "")
                continue
            # Average human label score across assistant turns
            asst_nodes = [p for p in path if p["role"] == "assistant"]
            avg_q = sum(msg_scores[p["message_id"]] for p in asst_nodes) / max(1, len(asst_nodes))
            full = " ".join(m["content"] for m in turns)
            if len(turns) >= 4:
                cat = "technical" if (_CODE_RE.search(full) or _TECH_WORDS_RE.search(full)) else "multi_turn"
            elif _CODE_RE.search(full):
                cat = "technical"
            elif len(turns[0]["content"]) < 70 and len(turns[1]["content"]) < 240:
                cat = "everyday"
            elif len(turns[1]["content"]) <= 350:
                cat = "direct_qa"
            else:
                cat = "explanation"

            out.append({
                "source": "oasst2",
                "source_id": f"oasst2:{split}:{tid}",
                "license": "apache-2.0",
                "category": cat,
                "template_family": None,
                "difficulty_tier": 1 if len(turns) == 2 and len(full) < 400 else (2 if len(turns) <= 4 else 3),
                "verification_status": "human_rated",
                "human_label_score": round(avg_q, 4),
                "messages": turns,
            })
    return out


def _ingest_mbpp(rejects: dict[str, Counter], rej_samples: dict[str, list]) -> list[dict]:
    from datasets import load_dataset

    tasks: dict[int, dict] = {}
    # Load sanitized first (cleaner prompts), then fill missing from full
    for cfg in ("sanitized", "full"):
        for split in ("train", "validation", "test", "prompt"):
            ds = load_dataset("google-research-datasets/mbpp", cfg, split=split)
            for r in ds:
                tid = int(r["task_id"])
                if tid in tasks:
                    continue
                prompt = r["prompt"] if "prompt" in r else r["text"]
                setup = "\n".join(r.get("test_imports") or []) if cfg == "sanitized" else (r.get("test_setup_code") or "")
                tasks[tid] = {
                    "task_id": tid,
                    "cfg": cfg,
                    "split": split,
                    "prompt": clean_document(prompt),
                    "code": clean_document(r["code"]),
                    "setup": setup,
                    "tests": list(r.get("test_list") or []),
                }

    out: list[dict] = []
    for tid, t in sorted(tasks.items()):
        ok, reason = verify_mbpp_task(t["code"], t["setup"], t["tests"], timeout_s=2.0)
        if not ok:
            rejects["mbpp"][reason] += 1
            k = f"mbpp::{reason}"
            if len(rej_samples[k]) < 4:
                rej_samples[k].append(t["prompt"][:180])
            continue
        reply = f"```python\n{chr(10).join(ln.rstrip() for ln in t['code'].splitlines())}\n```"
        clean_prompt = _URL_LINE_RE.sub("", t["prompt"]).strip()
        clean_prompt = re.sub(r"\s{2,}", " ", clean_prompt)
        out.append({
            "source": "mbpp",
            "source_id": f"mbpp:{t['cfg']}:{t['split']}:{tid}",
            "license": "cc-by-4.0",
            "category": "technical",
            "template_family": "python_unit_tested",
            "difficulty_tier": 2 if len(t["code"]) < 380 else 3,
            "verification_status": "verified",
            "messages": [
                {"role": "user", "content": clean_prompt},
                {"role": "assistant", "content": reply},
            ],
        })
    return out


def _ingest_everyday_2k(rejects: dict[str, Counter]) -> list[dict]:
    from datasets import load_dataset
    ds = load_dataset("HuggingFaceTB/everyday-conversations-llama3.1-2k", split="train_sft")
    out: list[dict] = []
    for i, ex in enumerate(ds):
        turns = _sanitize_turns(ex["messages"])
        if not turns:
            rejects["everyday_conversations"]["malformed_turns"] += 1
            continue
        if len(turns) >= 2 and turns[1]["content"].strip() == "Hello! How can I help you today?":
            turns[1]["content"] = _VARIED_GREETINGS[int(zlib.crc32(f"{i}:{turns[0]['content']}".encode("utf-8"))) % len(_VARIED_GREETINGS)]
        out.append({
            "source": "everyday_conversations",
            "source_id": f"everyday_2k:{i}",
            "license": "apache-2.0",
            "category": "everyday",
            "template_family": "everyday-conversations",
            "difficulty_tier": 1,
            "verification_status": "unverified",
            "messages": turns,
        })
    return out


def _ingest_kyoto_wildchat(path: Path, rejects: dict[str, Counter]) -> list[dict]:
    """Load concise WildChat-1M rows sliced from Nikity/Kyoto-Corpus (fills direct_qa cleanly)."""
    if not path.exists():
        print(f"[wildchat] skipped (missing {path})", flush=True)
        return []
    out: list[dict] = []
    with path.open(encoding="utf-8") as f:
        for i, line in enumerate(f):
            if not line.strip():
                continue
            ex = json.loads(line)
            turns = _sanitize_turns(ex.get("messages") or [])
            if not turns:
                rejects["kyoto_wildchat"]["malformed_turns"] += 1
                continue
            full = " ".join(m["content"] for m in turns)
            if len(turns) >= 4:
                cat = "technical" if (_CODE_RE.search(full) or _TECH_WORDS_RE.search(full)) else "multi_turn"
            elif _CODE_RE.search(full):
                cat = "technical"
            elif len(turns[1]["content"]) <= 450:
                cat = "direct_qa"
            else:
                cat = "explanation"
            out.append({
                "source": "kyoto_wildchat",
                "source_id": f"kyoto_wildchat:{ex.get('source_offset', 0)}:{i}",
                "license": "odc-by-1.0",
                "category": cat,
                "template_family": None,
                "difficulty_tier": 1 if cat == "direct_qa" else 2,
                "verification_status": "unverified",
                "messages": turns,
            })
    return out


def _ingest_smol_smoltalk(max_scan: int, rejects: dict[str, Counter], rej_samples: dict[str, list]) -> list[dict]:
    from datasets import load_dataset

    ds = load_dataset("HuggingFaceTB/smol-smoltalk", split="train", streaming=True)
    sub_counts: Counter = Counter()
    out: list[dict] = []
    for i, ex in enumerate(ds):
        if i >= max_scan:
            break
        sub = ex.get("source") or "unknown"
        if sub in _SMOL_SKIP_SUBSOURCES:
            rejects["smol_smoltalk"][f"skipped_subsource:{sub}"] += 1
            continue
        cap = _SMOL_SUBSOURCE_CAPS.get(sub, 500)
        if sub_counts[sub] >= cap:
            continue
        # Reject system-dependent rows (we have no <|system|> role token yet)
        if any((m.get("role") or "").lower() == "system" for m in ex["messages"]):
            rejects["smol_smoltalk"]["has_system_role"] += 1
            continue
        turns = _sanitize_turns(ex["messages"])
        if not turns:
            rejects["smol_smoltalk"]["malformed_turns"] += 1
            continue
        cat = _classify_smol_category(sub, turns)
        sub_counts[sub] += 1
        # Diversify cloned greeting opener on everyday-conversations
        if sub == "everyday-conversations" and len(turns) >= 2 and turns[1]["content"].strip() == "Hello! How can I help you today?":
            turns[1]["content"] = _VARIED_GREETINGS[int(zlib.crc32(f"{i}:{turns[0]['content']}".encode("utf-8"))) % len(_VARIED_GREETINGS)]
        out.append({
            "source": "smol_smoltalk",
            "sub_source": sub,
            "source_id": f"smol_smoltalk:{sub}:{i}",
            "license": "apache-2.0",
            "category": cat,
            "template_family": sub if sub in ("smol-contraints", "everyday-conversations") else None,
            "difficulty_tier": 1 if len(turns) == 2 else 2,
            "verification_status": "unverified",
            "messages": turns,
        })
        # Early exit when all capped buckets except rare everyday-conversations are full
        if all(sub_counts[k] >= v for k, v in _SMOL_SUBSOURCE_CAPS.items() if k != "everyday-conversations") and i >= 55000:
            break
    print(f"[smol-smoltalk] scanned={i+1} kept_raw={len(out)} sub_counts={dict(sub_counts.most_common())}", flush=True)
    return out


def _score_three_axes(row: dict, n_toks: int, opener_freq: Counter, fam_freq: Counter) -> dict:
    """Score (1) data_quality, (2) learning_suitability_42m, (3) behavioural_diversity (0-5)."""
    v = row["verification_status"]
    if v == "verified":
        dq = 5.0
    elif v == "human_rated":
        dq = round(min(5.0, max(2.5, 2.0 + 3.0 * row.get("human_label_score", 0.7))), 2)
    else:
        dq = 3.6
    # Penalize minor length/generic cues
    asst_all = " ".join(m["content"] for m in row["messages"] if m["role"] == "assistant")
    if re.search(r"(?i)^(certainly|of course|sure)[,!]\s", asst_all):
        dq = max(0.0, dq - 0.3)

    # Learning suitability for 42M
    if 32 <= n_toks <= 400:
        ls = 5.0
    elif n_toks <= 650:
        ls = 4.2
    elif n_toks <= 850:
        ls = 3.3
    else:
        ls = 2.4
    if _HEAVY_MATH_RE.search(asst_all):
        ls = max(1.0, ls - 1.5)
    if row.get("sub_source") == "smol-contraints":
        cues = len(_CONSTRAINT_CUE_RE.findall(row["messages"][0]["content"]))
        if cues >= 5:
            ls = max(1.5, ls - 0.8)

    # Behavioural diversity (penalize heavily repeated opening bigrams & oversaturated families)
    first_a = row["messages"][1]["content"].lower().split()
    op = " ".join(first_a[:3]) if len(first_a) >= 3 else " ".join(first_a)
    op_cnt = opener_freq[op]
    if op_cnt <= 5:
        bd = 5.0
    elif op_cnt <= 25:
        bd = 4.2
    elif op_cnt <= 80:
        bd = 3.3
    else:
        bd = 2.4
    tf = row.get("template_family")
    if tf and fam_freq[tf] > 300:
        bd = max(1.5, bd - 0.6)

    return {
        "data_quality": round(dq, 2),
        "learning_suitability_42m": round(ls, 2),
        "behavioural_diversity": round(bd, 2),
    }


def _minhash_sig(words: list[str], n_hashes: int = 40) -> tuple[int, ...]:
    if len(words) < 4:
        shingles = {" ".join(words)}
    else:
        shingles = {" ".join(words[i : i + 4]) for i in range(len(words) - 3)}
    sig = []
    for h in range(n_hashes):
        seed_b = f"{h}:".encode("utf-8")
        mn = min(zlib.crc32(seed_b + s.encode("utf-8")) for s in shingles)
        sig.append(mn)
    return tuple(sig)


def _compute_exposure(train_rows: list[dict], target_weights: dict[str, float], steps: int = 2000, eff_seqs: int = 16) -> dict:
    total_draws = steps * eff_seqs
    by_cat: dict[str, list[dict]] = defaultdict(list)
    for r in train_rows:
        by_cat[r["category"]].append(r)
    norm = sum(v for k, v in target_weights.items() if by_cat[k])
    out = {}
    tot_asst = 0.0
    tot_user = 0.0
    for cat, rows in sorted(by_cat.items()):
        w = target_weights.get(cat, 0.0) / max(1e-9, norm)
        pool = len(rows)
        draws = total_draws * w
        epochs = draws / max(1, pool)
        unique_seen = pool * (1.0 - math.exp(-draws / max(1, pool)))
        avg_asst = sum(r["n_asst_tokens"] for r in rows) / max(1, pool)
        avg_user = sum(r["n_tokens"] - r["n_asst_tokens"] for r in rows) / max(1, pool)
        asst_seen = draws * avg_asst
        user_seen = draws * avg_user
        tot_asst += asst_seen
        tot_user += user_seen
        out[cat] = {
            "train_pool": pool,
            "draw_weight": round(w, 4),
            "expected_draws": round(draws),
            "expected_unique_seen": round(unique_seen),
            "expected_repeated_draws": round(max(0.0, draws - unique_seen)),
            "expected_epochs": round(epochs, 2),
            "expected_asst_tokens_seen": round(asst_seen),
            "expected_user_tokens_seen": round(user_seen),
        }
    for cat, d in out.items():
        d["asst_token_share_pct"] = round(d["expected_asst_tokens_seen"] / max(1.0, tot_asst) * 100, 2)
        d["draw_share_pct"] = round(d["draw_weight"] * 100, 2)
    cli = ",".join(f"{k}={v['draw_weight']:.4f}" for k, v in sorted(out.items()))
    return {
        "steps": steps,
        "eff_seqs_per_step": eff_seqs,
        "total_draws": total_draws,
        "total_asst_tokens_seen": round(tot_asst),
        "total_user_tokens_seen": round(tot_user),
        "cli_category_weights": cli,
        "everyday_plus_multiturn_draw_pct": round(out.get("everyday", {}).get("draw_share_pct", 0) + out.get("multi_turn", {}).get("draw_share_pct", 0), 2),
        "everyday_plus_multiturn_asst_tok_pct": round(out.get("everyday", {}).get("asst_token_share_pct", 0) + out.get("multi_turn", {}).get("asst_token_share_pct", 0), 2),
        "per_category": out,
    }


def _pct(vals: list[int], q: float) -> int:
    if not vals:
        return 0
    s = sorted(vals)
    idx = min(len(s) - 1, int(round(q * (len(s) - 1))))
    return s[idx]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--out-dir", type=Path, default=Path("data/sft_v2_hybrid"))
    p.add_argument("--tok-ckpt", type=Path, default=Path("models/v2/nousgpt_v2.2_base.pt"))
    p.add_argument("--max-smol-scan", type=int, default=65000)
    p.add_argument("--max-tokens", type=int, default=1024)
    p.add_argument("--seed", type=int, default=777)
    args = p.parse_args()

    import torch
    ckpt = torch.load(args.tok_ckpt, map_location="cpu", weights_only=False)
    from tokenizers import Tokenizer
    tok = Tokenizer.from_str(ckpt["tokenizer_json"])

    exact_eval, sem_eval, eval_shas = _load_eval_guard()
    print(f"[eval-guard] exact_keys={len(exact_eval)} semantic_items={len(sem_eval)}", flush=True)

    rejects: dict[str, Counter] = defaultdict(Counter)
    rej_samples: dict[str, list] = defaultdict(list)

    print("[1/4] Generating verified programmatic packs...", flush=True)
    raw: list[dict] = []
    raw.extend(generate_verified_binding(1200, seed=101))
    raw.extend(generate_verified_arithmetic(1000, seed=202))
    raw.extend(generate_verified_abstention(1000, seed=303))
    raw.extend(generate_verified_tool_need(700, seed=404))
    print(f"  verified packs: {len(raw)} rows", flush=True)

    print("[2/5] Sandbox-verifying MBPP...", flush=True)
    mbpp_rows = _ingest_mbpp(rejects, rej_samples)
    print(f"  mbpp passing: {len(mbpp_rows)} rows", flush=True)
    raw.extend(mbpp_rows)

    print("[3/5] Loading everyday-conversations-llama3.1-2k...", flush=True)
    ev_rows = _ingest_everyday_2k(rejects)
    print(f"  everyday kept raw: {len(ev_rows)} rows", flush=True)
    raw.extend(ev_rows)

    print("[4/5] Quality-gating OpenAssistant/oasst2 trees...", flush=True)
    o2_rows = _ingest_oasst2(rejects, rej_samples)
    print(f"  oasst2 kept raw: {len(o2_rows)} rows", flush=True)
    raw.extend(o2_rows)

    print(f"[5/6] Streaming HuggingFaceTB/smol-smoltalk (up to {args.max_smol_scan})...", flush=True)
    sm_rows = _ingest_smol_smoltalk(args.max_smol_scan, rejects, rej_samples)
    raw.extend(sm_rows)

    print("[6/6] Loading Kyoto-Corpus WildChat-1M slice...", flush=True)
    wc_rows = _ingest_kyoto_wildchat(Path("data/raw/kyoto_wildchat_raw.jsonl"), rejects)
    print(f"  kyoto_wildchat kept raw: {len(wc_rows)} rows", flush=True)
    raw.extend(wc_rows)

    before_by_src = Counter(r["source"] for r in raw)
    lang_by_src: dict[str, Counter] = defaultdict(Counter)

    # Filter stage: LID, quality rules, eval leak guard, exact tokenizer length <= 1024
    filtered: list[dict] = []
    seen_convo: set[str] = set()
    seen_pr: set[str] = set()
    eval_removed: list[dict] = []

    def _rej(src: str, reason: str, preview: str):
        rejects[src][reason] += 1
        k = f"{src}::{reason}"
        if len(rej_samples[k]) < 4:
            rej_samples[k].append(preview[:220])

    for r in raw:
        src = r["source"]
        msgs = r["messages"]
        u0 = msgs[0]["content"]
        a_all = "\n".join(m["content"] for m in msgs if m["role"] == "assistant")

        lang = detect_language(msgs)
        lang_by_src[src][lang] += 1
        if lang != "en":
            _rej(src, f"lang_{lang}", u0)
            continue

        # Quality checks (skip prose-style rejections on sandbox-verified code / exact math)
        if r["verification_status"] != "verified":
            if len(a_all.strip()) < 8:
                _rej(src, "empty_or_tiny_assistant", u0)
                continue
            if _UNFILLED_SLOT_RE.search(a_all) or _has_broad_placeholder(a_all) or _has_broad_placeholder(u0):
                _rej(src, "unfilled_template_slot", a_all)
                continue
            if _CLICHE_PUZZLE_RE.search(u0 + " " + a_all):
                _rej(src, "cliche_puzzle_template", u0)
                continue
            if _KNOWN_BAD_MATH_RE.search(a_all):
                _rej(src, "known_math_error", a_all)
                continue
            if _LIVE_HALLUCINATION_RE.search(a_all):
                _rej(src, "live_fact_hallucination", a_all)
                continue
            if _AS_AN_AI_RE.search(a_all):
                _rej(src, "as_an_ai_boilerplate", a_all)
                continue
            if _is_truncated_asst(msgs[-1]["content"]):
                _rej(src, "truncated_or_unclosed_fence", msgs[-1]["content"][-120:])
                continue
            if _has_severe_rep_loop(a_all):
                _rej(src, "severe_repetition_loop", a_all)
                continue
            if r.get("sub_source") == "smol-contraints" and _is_prompt_echo(u0, msgs[1]["content"]):
                _rej(src, "prompt_echo_copy", u0)
                continue
            if _HEAVY_MATH_RE.search(a_all):
                _rej(src, "heavy_latex_proof_42m_unsuitable", a_all)
                continue

        # Eval leak guard (exact + content-word Jaccard >= 0.72)
        u_key = normalize_text_key(u0)
        if u_key in exact_eval or _is_embedded_eval_leak(u0, exact_eval):
            _rej(src, "eval_exact_leak", u0)
            eval_removed.append({"source": src, "reason": "exact", "prompt": u0[:160]})
            continue
        u_cw = _content_words(u0)
        if len(u_cw) >= 3 and r["verification_status"] != "verified":
            leaked = None
            for eid, ep, ecw in sem_eval:
                j = len(u_cw & ecw) / max(1, len(u_cw | ecw))
                if j >= 0.72:
                    leaked = (eid, ep, round(j, 3))
                    break
            if leaked:
                _rej(src, "eval_semantic_leak", u0)
                eval_removed.append({"source": src, "reason": f"sem:{leaked[0]}:{leaked[2]}", "prompt": u0[:160], "eval_prompt": leaked[1][:120]})
                continue

        # Exact convo & prompt+response dedup
        ck = hashlib.sha256("\n".join(f"{m['role']}:{normalize_text_key(m['content'])}" for m in msgs).encode("utf-8")).hexdigest()
        if ck in seen_convo:
            _rej(src, "exact_convo_duplicate", u0)
            continue
        prk = hashlib.sha256((u_key + "||" + normalize_text_key(msgs[-1]["content"])).encode("utf-8")).hexdigest()
        if prk in seen_pr:
            _rej(src, "exact_prompt_response_duplicate", u0)
            continue

        # Exact NousGPT tokenizer count
        n_toks = 0
        n_asst = 0
        for m in msgs:
            tl = len(tok.encode(m["content"]).ids) + 2
            n_toks += tl
            if m["role"] == "assistant":
                n_asst += tl
        if n_asst == 0:
            _rej(src, "zero_asst_tokens", u0)
            continue
        if n_toks > args.max_tokens:
            _rej(src, f"exceeds_{args.max_tokens}_tokens", u0)
            continue

        seen_convo.add(ck)
        seen_pr.add(prk)
        r["n_tokens"] = n_toks
        r["n_asst_tokens"] = n_asst
        filtered.append(r)

    # Near-dup MinHash LSH over non-verified prompts
    buckets: dict[tuple[int, ...], list[int]] = defaultdict(list)
    sigs: list[tuple[int, ...] | None] = [None] * len(filtered)
    drop_idx: set[int] = set()
    ambig_pairs: list[dict] = []
    for idx, r in enumerate(filtered):
        if r["verification_status"] == "verified":
            continue
        words = re.findall(r"[a-z0-9]+", r["messages"][0]["content"].lower())
        if len(words) < 6:
            continue
        sig = _minhash_sig(words)
        sigs[idx] = sig
        candidates: set[int] = set()
        for b in range(10):
            band = (b,) + sig[b * 4 : (b + 1) * 4]
            candidates.update(buckets[band])
            buckets[band].append(idx)
        for j in candidates:
            if j in drop_idx:
                continue
            psim = sum(1 for x, y in zip(sig, sigs[j]) if x == y) / 40.0
            if psim < 0.78:
                continue
            aw1 = _content_words(r["messages"][1]["content"])
            aw2 = _content_words(filtered[j]["messages"][1]["content"])
            asim = len(aw1 & aw2) / max(1, len(aw1 | aw2))
            if psim >= 0.92 and asim >= 0.70:
                drop_idx.add(idx)
                _rej(r["source"], "near_dup_minhash", r["messages"][0]["content"])
                break
            elif len(ambig_pairs) < 40:
                ambig_pairs.append({
                    "prompt_sim": round(psim, 3),
                    "asst_sim": round(asim, 3),
                    "a_source": filtered[j]["source"],
                    "b_source": r["source"],
                    "a_prompt": filtered[j]["messages"][0]["content"][:160],
                    "b_prompt": r["messages"][0]["content"][:160],
                })

    kept = [r for i, r in enumerate(filtered) if i not in drop_idx]

    # Compute corpus-level opening/family stats & score all 3 axes per row
    opener_freq = Counter()
    fam_freq = Counter()
    for r in kept:
        fa = r["messages"][1]["content"].lower().split()
        opener_freq[" ".join(fa[:3]) if len(fa) >= 3 else " ".join(fa)] += 1
        if r.get("template_family"):
            fam_freq[r["template_family"]] += 1

    for i, r in enumerate(kept):
        r["id"] = f"v3_{i:06d}"
        r["scores"] = _score_three_axes(r, r["n_tokens"], opener_freq, fam_freq)

    # Stratified conversation-level 95/5 split by (category, source)
    rng = random.Random(args.seed)
    groups: dict[tuple[str, str], list[dict]] = defaultdict(list)
    for r in kept:
        groups[(r["category"], r["source"])].append(r)

    train_rows: list[dict] = []
    val_rows: list[dict] = []
    for k, rows in sorted(groups.items()):
        rng.shuffle(rows)
        nv = max(1, int(round(len(rows) * 0.05))) if len(rows) >= 10 else 0
        for x in rows[:nv]:
            x["split"] = "val"
            val_rows.append(x)
        for x in rows[nv:]:
            x["split"] = "train"
            train_rows.append(x)
    rng.shuffle(train_rows)
    rng.shuffle(val_rows)

    train_ids = {r["id"] for r in train_rows}
    val_ids = {r["id"] for r in val_rows}
    assert not (train_ids & val_ids), "Train/val ID overlap!"
    train_p = {normalize_text_key(r["messages"][0]["content"]) + "||" + normalize_text_key(r["messages"][-1]["content"]) for r in train_rows}
    val_p = {normalize_text_key(r["messages"][0]["content"]) + "||" + normalize_text_key(r["messages"][-1]["content"]) for r in val_rows}
    assert not (train_p & val_p), "Train/val prompt-response overlap!"

    # Write outputs
    out_dir = args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    for fn, rows in (("train.jsonl", train_rows), ("val.jsonl", val_rows)):
        with (out_dir / fn).open("w", encoding="utf-8") as f:
            for r in rows:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")

    # Token & score summaries
    after_by_src = Counter(r["source"] for r in kept)
    after_by_cat = Counter(r["category"] for r in kept)
    tok_by_cat = {}
    for cat in sorted(after_by_cat):
        rs = [r for r in kept if r["category"] == cat]
        ts = [r["n_tokens"] for r in rs]
        ats = [r["n_asst_tokens"] for r in rs]
        tok_by_cat[cat] = {
            "count": len(rs),
            "multi_turn_pct": round(sum(1 for r in rs if len(r["messages"]) > 2) / len(rs) * 100, 1),
            "p50": _pct(ts, 0.50),
            "p90": _pct(ts, 0.90),
            "p95": _pct(ts, 0.95),
            "p99": _pct(ts, 0.99),
            "max": max(ts),
            "avg_tokens": round(sum(ts) / len(ts), 1),
            "avg_asst_tokens": round(sum(ats) / len(ats), 1),
            "total_asst_tokens": sum(ats),
            "asst_frac": round(sum(ats) / max(1, sum(ts)), 3),
            "avg_data_quality": round(sum(r["scores"]["data_quality"] for r in rs) / len(rs), 2),
            "avg_learning_suitability_42m": round(sum(r["scores"]["learning_suitability_42m"] for r in rs) / len(rs), 2),
            "avg_behavioural_diversity": round(sum(r["scores"]["behavioural_diversity"] for r in rs) / len(rs), 2),
        }

    # Additional requirement: compare 20% vs 35% (everyday + multi_turn)
    arm_20 = _compute_exposure(
        train_rows,
        {
            "everyday": 0.08,
            "multi_turn": 0.12,
            "direct_qa": 0.19,
            "explanation": 0.21,
            "instruction": 0.18,
            "technical": 0.10,
            "entity_binding": 0.04,
            "simple_reasoning": 0.03,
            "abstention": 0.03,
            "tool_calling": 0.02,
        },
        steps=2000,
        eff_seqs=16,
    )
    arm_35 = _compute_exposure(
        train_rows,
        {
            "everyday": 0.15,
            "multi_turn": 0.20,
            "direct_qa": 0.15,
            "explanation": 0.15,
            "instruction": 0.15,
            "technical": 0.08,
            "entity_binding": 0.035,
            "simple_reasoning": 0.025,
            "abstention": 0.04,
            "tool_calling": 0.02,
        },
        steps=2000,
        eff_seqs=16,
    )
    sampling_comp = {"arm_20_pct_conv": arm_20, "arm_35_pct_conv": arm_35}
    (out_dir / "sampling_comparison.json").write_text(json.dumps(sampling_comp, indent=2), encoding="utf-8")

    # 100 random examples per source for human/subagent audit
    audit_samples: dict[str, list[dict]] = {}
    md_lines = ["# Strategy C (`data/sft_v3_hybrid/`) — 100-Sample-Per-Source Audit Pool\n"]
    for src in sorted(after_by_src):
        rs = [r for r in kept if r["source"] == src]
        pick = rng.sample(rs, min(100, len(rs)))
        audit_samples[src] = [
            {
                "id": r["id"],
                "category": r["category"],
                "sub_source": r.get("sub_source"),
                "verification_status": r["verification_status"],
                "template_family": r.get("template_family"),
                "n_tokens": r["n_tokens"],
                "scores": r["scores"],
                "messages": r["messages"],
            }
            for r in pick
        ]
        md_lines.append(f"\n## `{src}` (sampled `{len(pick)}` / `{len(rs)}`)\n")
        for r in pick[:5]:
            md_lines.append(f"- **`{r['id']}`** (`{r['category']}`, `{r['n_tokens']}` toks, scores={r['scores']})")
            md_lines.append(f"  - U: {r['messages'][0]['content'][:180].replace(chr(10), ' ')}")
            md_lines.append(f"  - A: {r['messages'][1]['content'][:180].replace(chr(10), ' ')}")
    (out_dir / "audit_100_samples_per_source.json").write_text(json.dumps(audit_samples, indent=2, ensure_ascii=False), encoding="utf-8")
    (out_dir / "audit_100_samples_per_source.md").write_text("\n".join(md_lines) + "\n", encoding="utf-8")

    (out_dir / "rejected_samples.json").write_text(json.dumps(dict(rej_samples), indent=2, ensure_ascii=False), encoding="utf-8")
    (out_dir / "near_dup_review.json").write_text(json.dumps(ambig_pairs, indent=2, ensure_ascii=False), encoding="utf-8")

    all_toks = [r["n_tokens"] for r in kept]
    all_asst = [r["n_asst_tokens"] for r in kept]
    audit = {
        "training_approved": False,
        "gate_note": "HOLD — awaiting user review of sft_v3_hybrid audit, 100-row source grades, and 20% vs 35% sampling comparison before training.",
        "eval_suites_untouched": eval_shas,
        "tokenizer_ckpt": str(args.tok_ckpt),
        "max_tokens": args.max_tokens,
        "seed": args.seed,
        "counts": {
            "raw_collected": len(raw),
            "after_filter_and_dedup": len(kept),
            "removed_total": len(raw) - len(kept),
            "retention_pct": round(len(kept) / max(1, len(raw)) * 100, 2),
            "train_count": len(train_rows),
            "val_count": len(val_rows),
            "train_val_overlap": 0,
            "total_tokens": sum(all_toks),
            "total_asst_tokens": sum(all_asst),
            "asst_frac": round(sum(all_asst) / max(1, sum(all_toks)), 3),
            "multi_turn_pct": round(sum(1 for r in kept if len(r["messages"]) > 2) / max(1, len(kept)) * 100, 2),
        },
        "train_sha256": _sha256_file(out_dir / "train.jsonl"),
        "val_sha256": _sha256_file(out_dir / "val.jsonl"),
        "before_by_source": dict(before_by_src),
        "after_by_source": dict(after_by_src),
        "after_by_category": dict(after_by_cat),
        "language_id_by_source": {s: dict(c) for s, c in sorted(lang_by_src.items())},
        "rejected_by_source_reason": {s: dict(c) for s, c in sorted(rejects.items())},
        "eval_leaks_removed": eval_removed,
        "near_dup_ambiguous_pairs": len(ambig_pairs),
        "tokens_overall": {
            "p50": _pct(all_toks, 0.50),
            "p90": _pct(all_toks, 0.90),
            "p95": _pct(all_toks, 0.95),
            "p99": _pct(all_toks, 0.99),
            "max": max(all_toks) if all_toks else 0,
            "avg": round(sum(all_toks) / max(1, len(all_toks)), 1),
        },
        "stats_by_category": tok_by_cat,
        "top_10_openers": opener_freq.most_common(10),
        "template_family_counts": dict(fam_freq.most_common()),
        "three_axis_overall": {
            "data_quality": round(sum(r["scores"]["data_quality"] for r in kept) / max(1, len(kept)), 2),
            "learning_suitability_42m": round(sum(r["scores"]["learning_suitability_42m"] for r in kept) / max(1, len(kept)), 2),
            "behavioural_diversity": round(sum(r["scores"]["behavioural_diversity"] for r in kept) / max(1, len(kept)), 2),
        },
    }
    (out_dir / "audit_report.json").write_text(json.dumps(audit, indent=2), encoding="utf-8")

    # Compact markdown report
    q_lines = [
        "# NousGPT `data/sft_v2_hybrid/` — Build & Audit Report\n",
        f"- **Raw collected:** `{len(raw):,}` → **Kept:** **`{len(kept):,}`** (`{audit['counts']['retention_pct']}%`)",
        f"- **Split:** `train.jsonl` = **`{len(train_rows):,}`** | `val.jsonl` = **`{len(val_rows):,}`** | Overlap = **`0`**",
        f"- **Tokens (`V=8,192`, `T<=1024`):** `{sum(all_toks):,}` total | **`{sum(all_asst):,}`** assistant (`{audit['counts']['asst_frac']*100:.1f}%`) | Multi-turn: **`{audit['counts']['multi_turn_pct']}%`**",
        f"- **3-Axis Mean Scores:** `data_quality={audit['three_axis_overall']['data_quality']}`, `learning_suitability_42m={audit['three_axis_overall']['learning_suitability_42m']}`, `behavioural_diversity={audit['three_axis_overall']['behavioural_diversity']}`",
        "- **Gate:** **`HOLD` (no training launched)**\n",
        "## By Source (Before → After)\n| Source | Raw | Kept | Retention |",
        "|---|---:|---:|---:|",
    ]
    for s in sorted(before_by_src):
        b, a = before_by_src[s], after_by_src[s]
        q_lines.append(f"| `{s}` | {b:,} | {a:,} | {a/max(1,b)*100:.1f}% |")
    q_lines.append("\n## By Category (Counts, Lengths & 3-Axis Scores)\n| Category | Kept | Multi% | P50 | P95 | Max | Asst% | DQ | LS42M | Div |")
    q_lines.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    for c, v in sorted(tok_by_cat.items()):
        q_lines.append(f"| `{c}` | {v['count']:,} | {v['multi_turn_pct']:.0f}% | {v['p50']} | {v['p95']} | {v['max']} | {v['asst_frac']*100:.0f}% | {v['avg_data_quality']} | {v['avg_learning_suitability_42m']} | {v['avg_behavioural_diversity']} |")
    (out_dir / "quality_report.md").write_text("\n".join(q_lines) + "\n", encoding="utf-8")

    print(f"\nDONE -> {out_dir} | kept={len(kept):,} (train={len(train_rows):,}, val={len(val_rows):,}) | asst_toks={sum(all_asst):,}", flush=True)
    print(f"20% arm: draw={arm_20['everyday_plus_multiturn_draw_pct']}% asst_tok={arm_20['everyday_plus_multiturn_asst_tok_pct']}% | 35% arm: draw={arm_35['everyday_plus_multiturn_draw_pct']}% asst_tok={arm_35['everyday_plus_multiturn_asst_tok_pct']}%", flush=True)


if __name__ == "__main__":
    main()
