"""Build immutable `data/sft_v3_hybrid/` (Strategy C: Curated Hybrid SFT dataset).

Sources:
- HuggingFaceTB/smol-smoltalk (excluding `openhermes-50k` & `longalign`)
- OpenAssistant/oasst2 (multi-signal quality-gated English human trees, NOT blind rank==0)
- google-research-datasets/mbpp (sandbox-executed unit-test-verified Python only)
- Diverse verified programmatic packs (binding, arithmetic, abstention, tool_need)

Strict guarantees:
- Does NOT modify `data/sft/`, `data/sft_v2/`, `eval/`, or model checkpoints.
- Does NOT launch training.
- Scores 3 independent axes per example: `data_quality`, `learning_suitability_42m`, `behavioural_diversity`.
- Compares 20% vs 35% (`everyday + multi_turn`) distributions in both draw-level and assistant-token-level exposure.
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

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from scripts.data.clean_sft_v2 import (
    _AS_AN_AI_RE,
    _CLICHE_PUZZLE_RE,
    _CONSTRAINT_CUE_RE,
    _KNOWN_BAD_MATH_RE,
    _LIVE_HALLUCINATION_RE,
    _UNFILLED_SLOT_RE,
    _VARIED_GREETINGS,
    _has_severe_rep_loop,
    _is_prompt_echo,
    _is_truncated_asst,
    detect_language,
)
from scripts.data.sft_v2_packs import (
    generate_verified_abstention,
    generate_verified_arithmetic,
    generate_verified_binding,
    generate_verified_tool_need,
    verify_mbpp_task,
)
from src.preprocessing import HFBPE, clean_document, normalize_text_key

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
