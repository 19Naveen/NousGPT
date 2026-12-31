"""Stage-2 SFT: cleaning, splits, loss masking, and scaler resume."""

import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import torch

from scripts.data.prepare_sft import (
    _check_source_rules,
    _is_prompt_echo,
    _load_eval_guard,
    _sanitize_turns,
    detect_language,
)
from scripts.sft import pack_by_category, split_conversations
from src.preprocessing import HFBPE, clean_document, format_messages, normalize_text_key
from src.training import load_resume_checkpoint, save_resume_checkpoint


class TestSFT(unittest.TestCase):
    def test_clean_and_format(self) -> None:
        dirty = "Hello\u200b\xa0world\r\n\r\n\r\n<|end|>test<|assistant|>"
        assert clean_document(dirty) == "Hello world\n\ntest"

        # System role and empty turns must be dropped (never become <|assistant|>).
        bad_msgs = [
            {"role": "system", "content": "You are system."},
            {"role": "user", "content": "Hi"},
            {"role": "assistant", "content": "   "},
            {"role": "assistant", "content": "Hello!<|end|>"},
        ]
        formatted = format_messages(bad_msgs)
        assert "system" not in formatted.lower()
        assert formatted == "<|user|>\nHi\n<|assistant|>\nHello!<|end|>"
        assert format_messages([{"role": "user", "content": "Only user"}]) == ""

        # _sanitize_turns enforces user-first, assistant-last, and drops broken alternation.
        c = _sanitize_turns([
            {"role": "assistant", "content": "orphan"},
            {"role": "user", "content": "q1"},
            {"role": "assistant", "content": "a1"},
            {"role": "user", "content": "dangling"},
        ])
        assert c == [{"role": "user", "content": "q1"}, {"role": "assistant", "content": "a1"}]
        assert _sanitize_turns([
            {"role": "user", "content": "q1"},
            {"role": "user", "content": "q2"},
            {"role": "assistant", "content": "a1"},
        ]) is None

    def test_split_and_leak_guard(self) -> None:
        rows = [
            {"source": "s", "category": "everyday", "messages": [{"role": "user", "content": f"hi {i}"}, {"role": "assistant", "content": f"hello {i}"}]}
            for i in range(20)
        ] + [
            {"source": "s", "category": "direct_qa", "messages": [{"role": "user", "content": f"q {i}"}, {"role": "assistant", "content": f"a {i}"}]}
            for i in range(20)
        ]
        tr, va = split_conversations(rows, val_ratio=0.1, seed=456)
        tr_k = {(r["messages"][0]["content"], r["messages"][-1]["content"]) for r in tr}
        va_k = {(r["messages"][0]["content"], r["messages"][-1]["content"]) for r in va}
        assert not (tr_k & va_k), "Leak between train and val!"
        assert len(va) == 4 and len(tr) == 36

        exact_blocked, _, _ = _load_eval_guard()
        assert normalize_text_key("What is the capital of France?") in exact_blocked
        assert normalize_text_key("Tell me about bicycles in Amsterdam.") not in exact_blocked
        assert normalize_text_key("Hi!!!") == "hi"

    def test_pack_by_category_masking(self) -> None:
        tok = HFBPE.train(["<|user|>\nhello\n<|assistant|>\nhi there!<|end|>"] * 20, vocab_size=512)
        rows = [
            {"category": "everyday", "messages": [{"role": "user", "content": "hello"}, {"role": "assistant", "content": "hi there!"}]},
            {"category": "everyday", "messages": [{"role": "user", "content": "hey"}, {"role": "assistant", "content": "hello!"}]},
        ]
        end_id = tok.token_id("<|end|>")
        user_id = tok.token_id("<|user|>")
        packed, stats = pack_by_category(rows, tok, block_size=64, pad_id=end_id)
        ids_mat, msk_mat = packed["everyday"]
        assert ids_mat.shape == (2, 65)
        assert msk_mat.shape == (2, 65)
        assert (ids_mat[:, 0] == user_id).all(), "Every conversation must start at <|user|>!"
        assert stats["everyday"]["kept"] == 2
        # Padding tail must be masked out.
        assert not msk_mat[0, -1].item()
        # Assistant mask must be non-empty on shifted target slice.
        assert msk_mat[0, 1:].any().item()

    def test_scaler_resume_roundtrip(self) -> None:
        model = torch.nn.Linear(4, 4)
        opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
        sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: 1.0)
        scaler = torch.amp.GradScaler("cuda", enabled=torch.cuda.is_available(), init_scale=256.0)
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "resume.pt"
            save_resume_checkpoint(p, model, opt, sched, step=7, elapsed=12.5, scaler=scaler)
            scaler2 = torch.amp.GradScaler("cuda", enabled=torch.cuda.is_available(), init_scale=16.0)
            step, elapsed = load_resume_checkpoint(p, model, opt, sched, "cpu", scaler=scaler2)
            assert step == 7 and elapsed == 12.5
            if torch.cuda.is_available():
                assert scaler2.get_scale() == 256.0

    def test_v2_lang_id_and_filters(self) -> None:
        # Valid English containing Unicode punctuation, accents, math symbols, and emoji MUST stay 'en'.
        en_unicode = [{"role": "user", "content": "Explain why résumé & café use accents — plus ∑_{i=1}^n x_i ≤ π × r²! 😊"},
                      {"role": "assistant", "content": "Those marks come from French loanwords, and the formula uses standard math symbols."}]
        assert detect_language(en_unicode) == "en"

        # Non-English (CJK / Spanish) and mixed translation prompts MUST be separated.
        assert detect_language([{"role": "user", "content": "我希望把抖音的数据维度设计为一个综合指标"}, {"role": "assistant", "content": "可以采用以下步骤。"}]) == "non_en"
        assert detect_language([{"role": "user", "content": "El gato es muy rápido y corre por la casa con una pelota para jugar con los niños."}, {"role": "assistant", "content": "Sí, es un gato muy activo en la casa."}]) == "non_en"
        assert detect_language([{"role": "user", "content": "Translate from Arabic to Japanese: مرحبا كيف حالك اليوم"}, {"role": "assistant", "content": "こんにちは"}]) in ("mixed", "non_en")
        assert detect_language([{"role": "user", "content": "Please translate this English greeting to Chinese in a polite business tone for my colleague: Hello, how are you doing today?"}, {"role": "assistant", "content": "你好，请问你今天过得怎么样？"}]) == "mixed"

        # everyday_conversations: diversify repeated greeting & reject live hallucinations.
        ev_greet = [{"role": "user", "content": "Hi"}, {"role": "assistant", "content": "Hello! How can I help you today?"}]
        rej, flags, _ = _check_source_rules("everyday_conversations", ev_greet, row_seed=1)
        assert rej is None and "greeting_opener_diversified" in flags and ev_greet[1]["content"] != "Hello! How can I help you today?"
        ev_live = [{"role": "user", "content": "When is the train?"}, {"role": "assistant", "content": "The next train leaves at 3:00 PM on Platform 5."}]
        rej, _, _ = _check_source_rules("everyday_conversations", ev_live, row_seed=2)
        assert rej == "everyday_live_fact_hallucination"

        # smol_constraints: reject unfilled [keywords] & prompt echo, KEEP clean >=4-constraint rows.
        sc_bad = [{"role": "user", "content": "Write about [place]."}, {"role": "assistant", "content": "Visitors enjoy the [keywords] at [place]."}]
        assert _check_source_rules("smol_constraints", sc_bad, 0)[0] == "constraints_unfilled_template_slot"
        para = "Always double-check your submission documents carefully before mailing them to avoid costly administrative delays at the main office."
        assert _is_prompt_echo(f"Use 2 sentences.\n\n{para}", para)
        sc_4 = [{"role": "user", "content": "Write at least 3 sentences. Must contain the word sun. Include keywords light and warm. Finish your response with Bye."},
                {"role": "assistant", "content": "The sun gives us light every day. It keeps the Earth warm and bright. Plants rely on it to grow strong. Bye."}]
        rej4, flags4, cnt4 = _check_source_rules("smol_constraints", sc_4, 0)
        assert rej4 is None and cnt4 >= 4 and "multi_constraint_4plus_retained" in flags4


if __name__ == "__main__":
    unittest.main()
