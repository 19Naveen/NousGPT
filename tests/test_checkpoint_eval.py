"""Checkpoint provenance roundtrip and the fixed evaluation suite."""

import json
import math
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import torch

from configs.default import Config
from src.modeling import build_model
from src.preprocessing import CharDataset
from src.training import (
    DEFAULT_SUITE_PATH,
    build_optimizer,
    evaluate_checkpoint,
    load_checkpoint,
    load_eval_suite,
    save_checkpoint,
    score_token_sequence,
)


class TestCheckpointAndEval(unittest.TestCase):
    def test_provenance_roundtrip_and_fixed_suite(self) -> None:
        # 1. Config matches v2.3 runtime recipe.
        cfg = Config()
        assert cfg.version == "v2.3"
        assert cfg.n_layer == 15
        assert cfg.train_steps == 76_800
        assert cfg.weight_decay == 0.1
        assert cfg.learning_rate == 6e-4
        assert cfg.betas == (0.9, 0.95)
        assert cfg.lr_schedule == "wsd"
        assert cfg.data_source == "fineweb_edu+wikipedia+cosmopedia+python_code+finemath"
        assert cfg.data_weights == (0.50, 0.20, 0.15, 0.10, 0.05)

        # 2. Dataset provenance + checkpoint metadata + scheduler state roundtrip.
        text_a = "hello world! " * 40
        text_b = "neural networks learn patterns. " * 40
        source_meta = [
            {"name": "src_a", "source_type": "inline", "identifier": "test/a", "subset": None, "split": "train", "rows": 1},
            {"name": "src_b", "source_type": "inline", "identifier": "test/b", "subset": "sub", "split": "train", "rows": 2},
        ]
        ds = CharDataset(
            [("src_a", text_a), ("src_b", text_b)],
            block_size=16,
            batch_size=4,
            device="cpu",
            weights=[3.0, 1.0],
            source_meta=source_meta,
        )
        assert [round(w, 4) for w in ds.weights] == [0.75, 0.25]
        assert len(ds.source_provenance) == 2
        assert len(ds.source_provenance[0]["sha256"]) == 64
        assert len(ds.tokenizer_hash) == 64

        small_cfg = Config(
            version="test_v3",
            batch_size=4,
            grad_accum=2,
            block_size=16,
            n_embd=32,
            n_head=4,
            n_layer=2,
            dropout=0.0,
            train_steps=5,
            seed=123,
            eval_seed=456,
            device="cpu",
        )
        torch.manual_seed(small_cfg.seed)
        model = build_model(ds.vocab_size, small_cfg)
        opt = build_optimizer(model, lr=small_cfg.learning_rate, weight_decay=small_cfg.weight_decay, betas=small_cfg.betas)
        sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: 0.5 ** s)
        opt.step()
        sched.step()

        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            ckpt_path = tmp_dir / "nousgpt_test_v3.pt"
            cfg_json_path = tmp_dir / "nousgpt_test_v3_config.json"
            save_checkpoint(
                ckpt_path,
                model,
                ds,
                small_cfg,
                steps=5,
                val_loss=2.5,
                scheduler=sched,
                tokens_seen=640,
                seed=123,
                eval_seed=456,
                save_config_path=cfg_json_path,
            )
            loaded_model, saved = load_checkpoint(ckpt_path, "cpu")
            assert loaded_model is not None
            assert saved["sources"] == ["src_a", "src_b"]
            assert saved["mix_weights"] == {"src_a": 0.75, "src_b": 0.25}
            assert saved["seeds"] == {"train_seed": 123, "eval_seed": 456}
            assert saved["tokens_seen"] == 640
            assert saved["scheduler_state"] == sched.state_dict()
            assert saved["training_recipe"]["weight_decay"] == 0.1
            assert saved["training_recipe"]["betas"] == [0.9, 0.95]
            assert saved["provenance"]["tokenizer_hash"] == ds.tokenizer_hash
            assert len(saved["provenance"]["datasets"]) == 2
            assert cfg_json_path.exists()
            sidecar = json.loads(cfg_json_path.read_text(encoding="utf-8"))
            assert sidecar["provenance"]["tokens_seen"] == 640
            assert sidecar["scheduler_state"] == sched.state_dict()

            # 3. Fixed eval suite sliding window scores each token exactly once.
            long_ids = list(range(ds.vocab_size)) * 2
            _, toks = score_token_sequence(loaded_model, long_ids, block_size=16, device="cpu")
            assert toks == len(long_ids) - 1

            # 4. Fixed eval suite runs cleanly and separates lm vs assistant_only tracks.
            items, sha = load_eval_suite(DEFAULT_SUITE_PATH)
            assert len(items) > 0 and len(sha) == 64
            rep = evaluate_checkpoint(ckpt_path, DEFAULT_SUITE_PATH, device="cpu")
            assert set(rep["tracks"].keys()) == {"lm", "assistant_only"}
            for track_data in rep["tracks"].values():
                ov = track_data["overall"]
                assert ov["tokens_scored"] > 0
                expected_bpb = ov["total_nll_nats"] / (math.log(2.0) * ov["bytes_scored"])
                assert abs(ov["bits_per_byte"] - expected_bpb) < 1e-4


if __name__ == "__main__":
    unittest.main()
