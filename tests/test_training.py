"""Integration checks with real iSTS files, the official scorers and an optional tiny CPU model."""

import importlib.util
import json
import os
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from typing import cast
from unittest.mock import Mock, patch

from evaluate_ists import CHUNK_MODES, DOMAINS, load_pairs, normalize_sentence_pair
from training.prepare_data import Example, Split, instructions_for, prepare
from training.validation import score_replies


class DataTests(unittest.TestCase):
    train: list[Example]
    validation: list[Example]
    split: Split

    @classmethod
    def setUpClass(cls) -> None:
        """Build the full split once for the offline tests."""
        cls.train, cls.validation, cls.split = prepare("system")

    def test_grouped_split(self) -> None:
        """Keep normalized, reversed and repeated pairs on only one side of a split."""
        train = {normalize_sentence_pair(*e.pair.raw) for e in self.train}
        val = {normalize_sentence_pair(*e.pair.raw) for e in self.validation}
        test = {normalize_sentence_pair(*p.raw) for d in DOMAINS for p in load_pairs(d, "system", None)}
        self.assertTrue(train.isdisjoint(val))
        self.assertTrue((train | val).isdisjoint(test))
        self.assertEqual((len(self.train), len(self.validation)), (1634, 182))
        self.assertEqual(self.split["excluded"]["headlines/107"], "test overlap")
        self.assertEqual(self.split["excluded"]["images/673"], "REL // 5")
        self.assertEqual(len(self.split["excluded"]), 20)
        self.assertTrue(any("_FACT" in e.target for e in self.train))
        self.assertTrue(any("_POL" in e.target for e in self.train))

    def test_chunk_modes(self) -> None:
        """Use identical IDs and labels in both modes and never assign IDs to brackets."""
        train, validation, split = prepare("golden")
        self.assertEqual(split, {**self.split, "chunks": "golden"})
        for a, b in zip(self.train + self.validation, train + validation):
            self.assertEqual(a.target, b.target)
            for raw, bracketed in zip(a.pair.inputs, b.pair.inputs):
                self.assertEqual(raw.split(), [x for x in bracketed.split() if x not in ("[", "]")])
        for chunks in CHUNK_MODES:
            for domain in DOMAINS:
                for pair in load_pairs(domain, chunks, None):
                    self.assertEqual(pair.indexed(chunks).raw, pair.raw)

    def test_validation_scoring(self) -> None:
        """Exercise both Perl scorers with duplicate local IDs and a malformed completion."""
        rows = [next(e for e in self.train if e.domain == domain and e.pair.id == 1) for domain in DOMAINS]
        replies = {e.key: e.target for e in rows}
        with tempfile.TemporaryDirectory() as tmp:
            directory = Path(tmp)
            self.assertEqual(score_replies(rows, replies, directory)["f1_type_score_no_penalty"], 1.0)
            replies[rows[0].key] = "{"
            metrics = score_replies(rows, replies, directory)
            self.assertEqual((metrics["pairs"], metrics["invalid"]), (3, 1))
            self.assertLess(metrics["f1_type_score_no_penalty"], 1.0)
            self.assertIn(rows[0].key, json.loads((directory / "review.json").read_text()))


@unittest.skipUnless(importlib.util.find_spec("trl"), "install the training group for the CPU integration test")
class TrainingTests(unittest.TestCase):
    @patch.dict(os.environ, WORLD_SIZE="7")
    def test_seven_gpu_full_training(self) -> None:
        """Check distributed trainer settings without initializing a CUDA process group."""
        from training.config import CONFIGS, arguments
        from training.train import training_options

        args, config = arguments([
            "--model", "tiny", "--config", str(CONFIGS / "full.yaml"), "--fsdp",
            "--batch-size", "1", "--effective-batch-size", "28",
        ])
        with patch("training.train.SFTConfig", SimpleNamespace):
            options = training_options(args, config, Path("out"))
            self.assertEqual(options.report_to, "none")
            self.assertEqual(options.gradient_accumulation_steps, 4)
            self.assertTrue(options.fsdp)
            assert isinstance(options.fsdp_config, dict)
            assert isinstance(options.accelerator_config, dict)
            self.assertEqual(options.fsdp_config["version"], 2)
            self.assertEqual(options.fsdp_config["state_dict_type"], "SHARDED_STATE_DICT")
            self.assertTrue(options.accelerator_config["gradient_accumulation_kwargs"]["sync_each_batch"])
            self.assertTrue(options.load_best_model_at_end)
            args.smoke = True
            smoke = training_options(args, config, Path("out"))
            self.assertFalse(smoke.load_best_model_at_end)
            self.assertEqual(smoke.save_strategy, "no")
            with self.assertRaisesRegex(ValueError, "divisible"):
                training_options(args, replace(config, effective_batch_size=32), Path("out"))

    def test_fsdp_partial_validation_batch(self) -> None:
        """All ranks generate in lockstep. Padded prompts never enter the pooled scores."""
        import torch
        from training.train import ISTSTrainer

        trainer = SimpleNamespace(
            args=SimpleNamespace(per_device_eval_batch_size=1),
            validation=[SimpleNamespace(key=str(i)) for i in range(8)],
            eval_dataset=[{"labels": [-100, 2], "input_ids": [1, 2]}] * 8,
            accelerator=Mock(num_processes=7, is_main_process=False),
            processing_class=Mock(pad_token_id=0), model=Mock(),
            is_fsdp_enabled=True, max_new_tokens=2, end_id=2,
        )
        trainer.processing_class.pad.return_value.to.return_value = {"input_ids": torch.tensor([[1]])}
        trainer.processing_class.batch_decode.return_value = ["answer"]
        trainer.accelerator.unwrap_model.return_value = trainer.model
        trainer.model.generate.return_value = torch.tensor([[1, 2]])
        replies = []
        for rank in range(7):
            trainer.accelerator.process_index = rank
            with patch("training.train.gather_object", side_effect=lambda rows: rows):
                replies.extend(ISTSTrainer.generate_replies(cast(ISTSTrainer, trainer)))
            self.assertEqual(trainer.model.generate.call_count, 2)
            self.assertTrue(trainer.model.generate.call_args.kwargs["synced_gpus"])
            trainer.model.generate.reset_mock()
        self.assertCountEqual(replies, map(str, range(8)))

    def test_cpu_training(self) -> None:
        """Run gradient updates, generation, checkpoint selection and export without any downloads."""
        from tokenizers import Tokenizer, models, pre_tokenizers
        from transformers import LlamaConfig, LlamaForCausalLM, PreTrainedTokenizerFast
        from training.config import CONFIGS
        from training.train import encode, main

        vocab = {token: i for i, token in enumerate(("[PAD]", "[UNK]", "[EOS]", "alignments", "Sentence"))}
        backend = Tokenizer(models.WordLevel(vocab, unk_token="[UNK]"))
        backend.pre_tokenizer = pre_tokenizers.Whitespace()
        tokenizer = PreTrainedTokenizerFast(
            tokenizer_object=backend, eos_token="[EOS]", pad_token="[PAD]", unk_token="[UNK]",
            chat_template="{% for m in messages %}{{ m.content + eos_token }}{% endfor %}",
        )
        config = LlamaConfig(vocab_size=len(vocab), hidden_size=16, intermediate_size=32,
                             num_attention_heads=2, num_key_value_heads=2, num_hidden_layers=1)
        examples, _, _ = prepare("system")
        encoded = encode(examples[:1], tokenizer, instructions_for("system"), tokenizer.eos_token_id)[0]
        labels = encoded["labels"]
        self.assertEqual(labels[0], -100)
        self.assertEqual(labels[-1], tokenizer.eos_token_id)
        self.assertEqual(labels[labels.count(-100):], encoded["input_ids"][labels.count(-100):])

        with tempfile.TemporaryDirectory() as tmp:
            model = Path(tmp) / "tiny"
            LlamaForCausalLM(config).save_pretrained(model)
            tokenizer.save_pretrained(model)
            for method, artifact in (("lora", "adapter_model.safetensors"), ("full", "model.safetensors")):
                output = Path(tmp) / method
                args = ["--model", str(model), "--config", str(CONFIGS / f"{method}.yaml"),
                        "--output", str(output), "--smoke", "--cpu", "--max-new-tokens", "2"]
                main(args if method == "lora" else [*args, "--wandb", "offline"])
                if method == "full":
                    record, = output.glob("wandb/offline-run-*/*.wandb")
                    data = record.read_bytes()
                    for metric in (b"train/loss", b"eval/f1_ali", b"eval/f1_type_score_no_penalty",
                                   b"eval/f1_type_score_penalty", b"eval/invalid"):
                        self.assertIn(metric, data)
                else:
                    self.assertFalse((output / "wandb").exists())
                self.assertTrue((output / "best" / artifact).is_file())
                summary = json.loads((output / "summary.json").read_text())
                self.assertTrue(summary["best_checkpoint"].endswith("checkpoint-1"))
                self.assertEqual(summary["f1_type_score_no_penalty"], 0.0)
                self.assertGreater(summary["trainable_parameters"], 0)
                if method == "lora":
                    with self.assertRaisesRegex(ValueError, "Run settings differ"):
                        main([*args, "--seed", "99", "--resume"])
                    main([*args, "--resume", "--wandb", "offline"])
                    self.assertEqual(len(list(output.glob("wandb/offline-run-*/*.wandb"))), 1)
                    resumed = json.loads((output / "summary.json").read_text())
                    self.assertEqual(resumed["best_checkpoint"], summary["best_checkpoint"])

            output = Path(tmp) / "benchmark"
            main(["--model", str(model), "--cpu", "--output", str(output),
                  "--benchmark-steps", "2", "--effective-batch-size", "4"])
            summary = json.loads((output / "summary.json").read_text())
            self.assertGreater(summary["train_samples_per_second"], 0)
            self.assertEqual(summary["validation_pairs"], 0)
            self.assertFalse(any(output.glob("checkpoint-*")))
            self.assertFalse((output / "best").exists())
            self.assertFalse((output / "validation").exists())

    def test_wandb_options(self) -> None:
        """Enable the Trainer integration in both modes without starting a run."""
        from training.config import arguments
        from training.train import training_options

        for mode in ("online", "offline"):
            args, config = arguments(["--model", "tiny", "--cpu", "--wandb", mode])
            options = training_options(args, config, Path("out"))
            self.assertEqual(options.report_to, ["wandb"])

    def test_fused_projections(self) -> None:
        """Discover fused GPT-2 projections and allow a model-specific subset."""
        from peft import get_peft_model
        from transformers import GPT2Config, GPT2LMHeadModel
        from training.config import arguments
        from training.train import adapter_config

        _, method = arguments(["--model", "tiny"])
        config = GPT2Config(vocab_size=16, n_layer=1, n_embd=16, n_head=2, n_positions=32, bos_token_id=1, eos_token_id=2)
        for targets in (None, "c_attn"):
            adapter = adapter_config(method, targets)
            assert adapter is not None
            model = get_peft_model(GPT2LMHeadModel(config), adapter)
            layers = {name.split(".")[-1] for name, layer in model.named_modules() if hasattr(layer, "lora_A")}
            self.assertIn("c_attn", layers)
            self.assertNotIn("lm_head", layers)
            if targets:
                self.assertEqual(layers, {"c_attn"})
            else:
                self.assertIn("c_proj", layers)


@unittest.skipUnless(importlib.util.find_spec("yaml"), "requires training dependencies")
class LauncherTests(unittest.TestCase):
    def test_profiles(self) -> None:
        """Use the same allocation in sbatch and torchrun for every hardware profile."""
        import yaml
        from training.launch import Hardware, command

        for path in Path("training/hardware").glob("*.yaml"):
            hardware = Hardware(**yaml.safe_load(path.read_text()))
            args = ["--model", "local model", "--wandb", "offline"]
            local = command(hardware, args, slurm=False)
            job = command(hardware, args, slurm=True, seeds=5)
            self.assertEqual(job[-len(local):], local)
            self.assertEqual(local[-len(args):], args)
            self.assertIn(f"--gres=gpu:{hardware.gpus}", job)
            self.assertIn("--array=0-4", job)
            self.assertEqual("--fsdp" in local, hardware.strategy == "fsdp")
            if hardware.gpus > 1:
                self.assertIn(f"--nproc-per-node={hardware.gpus}", local)
            else:
                self.assertNotIn("torch.distributed.run", local)

    def test_invalid_profiles(self) -> None:
        """Reject conflicting process and batch sizes before submission."""
        from training.launch import Hardware

        with self.assertRaises(ValueError):
            Hardware(1, "fsdp", 1)
        with self.assertRaises(ValueError):
            Hardware(2, "single", 1)
        with self.assertRaises(ValueError):
            Hardware(3, "ddp", 2, 16)
