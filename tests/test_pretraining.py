"""Stage-1 pipeline: config, corpus shards, LR schedule, and exact resume."""

import json
import math
import random
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np
import torch
import torch.nn.functional as F

from configs.default import Config
from src.modeling import build_model
from src.preprocessing import (
    HF_SOURCES,
    ShardedTextDataset,
    clean_document,
    prepare_sharded_corpus,
)
from src.training import (
    build_lr_scheduler,
    build_optimizer,
    evaluate_checkpoint_on_manifest,
    load_resume_checkpoint,
    resolve_precision,
    save_checkpoint,
    save_resume_checkpoint,
    validation_loss_by_source,
)


class TestPretraining(unittest.TestCase):
    def test_config_and_sources(self) -> None:
        cfg = Config()
        assert cfg.version == "v2.3"
        assert cfg.n_layer == 15
        assert cfg.batch_size * cfg.grad_accum * cfg.block_size == 32_768
        assert cfg.train_steps == 76_800
        assert cfg.train_steps * 32_768 == 2_516_582_400
        assert abs(sum(cfg.data_weights) - 1.0) < 1e-9
        assert cfg.lr_schedule == "wsd"
        assert cfg.precision == "bf16"

        # Real FineWeb must be distinct from FineWeb-Edu-Dedup.
        assert HF_SOURCES["fineweb"][0] == "HuggingFaceFW/fineweb"
        assert HF_SOURCES["fineweb_edu"][1] == "fineweb-edu-dedup"
        assert HF_SOURCES["wikipedia"][0] == "wikimedia/wikipedia"
        assert HF_SOURCES["cosmopedia"][1] == "cosmopedia-v2"
        assert HF_SOURCES["python_code"][0] == "codeparrot/codeparrot-clean"
        assert HF_SOURCES["python_code"][2] == "content"
        assert HF_SOURCES["finemath"][0] == "HuggingFaceTB/finemath"
        assert HF_SOURCES["gutenberg"][0] == "sedthh/gutenberg_english"
        assert HF_SOURCES["gutenberg"][2] == "TEXT"

        # Exact v2.3 15L GQA + QK-Norm model size (47.46M, group_size=2).
        assert cfg.n_layer == 15
        assert cfg.n_kv_head == 4
        assert cfg.qk_norm is True
        model = build_model(cfg.bpe_vocab_size, cfg)
        params = sum(p.numel() for p in model.parameters())
        assert 47_200_000 < params < 47_700_000, f"Unexpected param count: {params}"

        # Literal special markers stripped from raw docs.
        assert "<|end|>" not in clean_document("hello <|end|> world <|user|>")

    def test_wsd_scheduler_and_precision(self) -> None:
        param = torch.nn.Parameter(torch.zeros(1))
        opt = torch.optim.SGD([param], lr=1.0)
        sched = build_lr_scheduler(
            opt, total_steps=100, schedule="wsd", warmup_ratio=0.10, decay_ratio=0.20, min_lr_ratio=0.10
        )
        lrs = []
        for _ in range(100):
            lrs.append(sched.get_last_lr()[0])
            opt.step()
            sched.step()
        assert abs(lrs[0] - 0.1) < 1e-6  # step 0 of 10-step warmup
        assert abs(lrs[9] - 1.0) < 1e-6  # end of warmup
        assert all(abs(lr - 1.0) < 1e-6 for lr in lrs[10:80])  # flat stable plateau
        assert lrs[85] < lrs[80] and lrs[99] < lrs[90]  # monotonic decay
        assert abs(sched.get_last_lr()[0] - 0.1) < 1e-6  # ends at min_lr_ratio

        use_amp, dtype, use_scaler, label = resolve_precision("bf16", "cpu")
        assert (use_amp, dtype, use_scaler, label) == (False, torch.float32, False, "fp32")
        use_amp, dtype, use_scaler, label = resolve_precision("fp32", "cuda")
        assert (use_amp, dtype, use_scaler, label) == (False, torch.float32, False, "fp32")

    def test_sharded_dedup_eval_and_resume(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            out_dir = Path(tmp) / "shards"
            dup_doc = "Shared duplicate article about planetary orbits and tidal forces. " * 6
            sources = ["fineweb", "fineweb_edu", "wikipedia"]
            weights = [0.60, 0.20, 0.20]

            def make_iter(tag: str):
                def _it():
                    yield dup_doc
                    for i in range(40):
                        yield f"{tag} document number {i}. Science, history, math, and prose examples keep growing. " * 5
                return _it

            manifest_path = prepare_sharded_corpus(
                out_dir=out_dir,
                sources=sources,
                weights=weights,
                target_total_tokens=20_000,
                vocab_size=320,
                val_ratio=0.25,
                shard_tokens=5_000,
                tokenizer_sample_chars=20_000,
                min_doc_chars=20,
                source_iterators={s: make_iter(s) for s in sources},
            )
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            # dup_doc appeared in all 3 sources -> 2 cross-source duplicates skipped!
            assert manifest["dedup"]["skipped_dup"] >= 2
            assert manifest["dtype"] == "uint16"
            assert (out_dir / "tokenizer.json").exists()

            ds = ShardedTextDataset(manifest_path, block_size=16, batch_size=4, device="cpu")
            assert ds.source_names == sources
            assert ds.train_data_len > 0 and ds.val_data_len > 0

            # Tampering with a shard must fail hash verification.
            bad_shard = out_dir / manifest["sources"][0]["train_shards"][0]["path"]
            orig_bytes = bad_shard.read_bytes()
            bad_shard.write_bytes(bytes([orig_bytes[0] ^ 0xFF]) + orig_bytes[1:])
            try:
                ShardedTextDataset(manifest_path, block_size=16, batch_size=4, device="cpu", verify_hashes=True)
                raise AssertionError("Expected hash mismatch ValueError")
            except ValueError:
                pass
            bad_shard.write_bytes(orig_bytes)

            val_by_src = ds.get_val_batches_by_source(eval_batches=3, eval_seed=456)
            assert set(val_by_src.keys()) == set(sources)

            small_cfg = Config(
                version="v2.2_test",
                batch_size=4,
                grad_accum=1,
                block_size=16,
                n_embd=32,
                n_head=4,
                n_layer=2,
                dropout=0.0,
                train_steps=4,
                seed=99,
                eval_seed=456,
                device="cpu",
            )

            # Reference run: 4 uninterrupted steps.
            torch.manual_seed(99)
            random.seed(99)
            np.random.seed(99)
            m_ref = build_model(ds.vocab_size, small_cfg)
            o_ref = build_optimizer(m_ref, lr=1e-3, weight_decay=0.1, betas=(0.9, 0.95))
            s_ref = build_lr_scheduler(o_ref, total_steps=4, schedule="wsd")
            for _ in range(4):
                xb, yb = ds.get_batch("train")
                o_ref.zero_grad(set_to_none=True)
                loss = F.cross_entropy(m_ref(xb).reshape(-1, ds.vocab_size), yb.reshape(-1))
                loss.backward()
                o_ref.step()
                s_ref.step()

            # Interrupted run: 2 steps -> save -> scramble RNG -> reload -> 2 more steps.
            torch.manual_seed(99)
            random.seed(99)
            np.random.seed(99)
            m_res = build_model(ds.vocab_size, small_cfg)
            o_res = build_optimizer(m_res, lr=1e-3, weight_decay=0.1, betas=(0.9, 0.95))
            s_res = build_lr_scheduler(o_res, total_steps=4, schedule="wsd")
            for _ in range(2):
                xb, yb = ds.get_batch("train")
                o_res.zero_grad(set_to_none=True)
                loss = F.cross_entropy(m_res(xb).reshape(-1, ds.vocab_size), yb.reshape(-1))
                loss.backward()
                o_res.step()
                s_res.step()

            resume_path = Path(tmp) / "resume.pt"
            save_resume_checkpoint(resume_path, m_res, o_res, s_res, step=2, elapsed=1.5, tokens_seen=128)

            # Scramble everything to prove RNG + optimizer + scheduler restore actually work.
            torch.manual_seed(7777)
            random.seed(7777)
            np.random.seed(7777)
            m_res2 = build_model(ds.vocab_size, small_cfg)
            o_res2 = build_optimizer(m_res2, lr=1e-3, weight_decay=0.1, betas=(0.9, 0.95))
            s_res2 = build_lr_scheduler(o_res2, total_steps=4, schedule="wsd")
            step_loaded, elapsed_loaded = load_resume_checkpoint(resume_path, m_res2, o_res2, s_res2, "cpu")
            assert step_loaded == 2 and elapsed_loaded == 1.5
            for _ in range(2):
                xb, yb = ds.get_batch("train")
                o_res2.zero_grad(set_to_none=True)
                loss = F.cross_entropy(m_res2(xb).reshape(-1, ds.vocab_size), yb.reshape(-1))
                loss.backward()
                o_res2.step()
                s_res2.step()

            for (k, v_ref), (_, v_res) in zip(m_ref.state_dict().items(), m_res2.state_dict().items()):
                torch.testing.assert_close(v_ref, v_res, atol=1e-6, rtol=1e-6)

            # Per-source validation & manifest evaluation.
            rep = validation_loss_by_source(
                m_res2, val_by_src, ds.vocab_size, source_weights=dict(zip(ds.source_names, ds.weights))
            )
            assert set(rep["per_source"].keys()) == set(sources)
            assert math.isfinite(rep["overall"]["val_loss"]) and rep["overall"]["ppl"] > 1.0

            ckpt_path = Path(tmp) / "nousgpt_v2.2_test.pt"
            save_checkpoint(
                ckpt_path, m_res2, ds, small_cfg, steps=4, val_loss=rep["overall"]["val_loss"], scheduler=s_res2
            )
            m_eval = evaluate_checkpoint_on_manifest(
                ckpt_path, manifest_path, eval_batches=2, batch_size=4, eval_seed=456, device="cpu"
            )
            assert m_eval["same_tokenizer_as_manifest"] is True
            assert set(m_eval["per_source"].keys()) == set(sources)
            assert m_eval["overall"]["bits_per_byte"] > 0


if __name__ == "__main__":
    unittest.main()
