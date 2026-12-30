"""Programmatically verified, template-diverse packs for the v2 hybrid SFT dataset.

Design constraints from audit & review:
- Strictly disjoint from ALL eval suites (conv_suite_v1, factual_chat_suite_v1, fixed_suite_v1).
- Multiple distinct phrasing families & response structures per category (no CASUAL_TURNS cloning).
- Explicit `template_family` tag on every row + balanced family caps so nothing dominates.
- Fixes all grammar/fluency/monoculture flaws caught in the 400-row subagent audit:
  * Proper indefinite articles ("a parrot", "an iguana"), capitalization, and plural verb agreement.
  * Domain-accurate follow-up questions ("Which pet did I switch to?", never "using now?").
  * Zero bare-integer replies, zero trivial `a + b - b` cancellations, proper word-problem containers.
  * Zero pronoun flips, zero "Your notes is", zero awkward determiner quotes, valid verb-noun pairs.
  * Balanced tool_need families (no 57% calculator monoculture) and 100+ distinct assistant replies.
"""

import ast
import random
import re
import subprocess
import sys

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
