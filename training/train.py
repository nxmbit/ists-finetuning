"""Fine-tune a chat model on iSTS. Select the epoch with the best pooled validation F1."""

from __future__ import annotations

import argparse
import json
import os
import shlex
import shutil
from contextlib import nullcontext
from dataclasses import asdict
from pathlib import Path
from typing import Any, cast

import torch
import wandb
from accelerate.utils import broadcast_object_list, gather_object
from datasets import Dataset
from peft import LoraConfig
from tqdm.auto import tqdm
from transformers import (
    AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig, PreTrainedModel, PreTrainedTokenizerBase, set_seed,
)
from transformers.trainer_utils import get_last_checkpoint
from trl import SFTConfig, SFTTrainer
from trl.chat_template_utils import get_chat_template_end_of_turn_token_id

from evaluate_ists import ROOT, digest, write_text
from training.config import METRIC, Method, arguments
from training.prepare_data import Example, instructions_for, prepare
from training.validation import score_replies


def encode(
    examples: list[Example], tokenizer: PreTrainedTokenizerBase, instructions: str, end_id: int,
) -> Dataset:
    """Mask the checkpoint's generation prefix and supervise only the JSON and turn terminator."""
    rows = []
    for example in examples:
        messages = example.conversation(instructions)["prompt"]
        prefix = tokenizer.apply_chat_template(
            messages, tokenize=True, add_generation_prompt=True, return_dict=False,
        )
        answer = tokenizer.encode(example.target, add_special_tokens=False) + [end_id]
        rows.append({"input_ids": prefix + answer, "labels": [-100] * len(prefix) + answer})
    return Dataset.from_list(rows)


def adapter_config(config: Method, modules: str | None = None) -> LoraConfig | None:
    """Let PEFT discover linear layers, including fused projections, or target named layers."""
    if config.method == "full":
        return None
    rank = config.rank
    if rank is None:
        raise ValueError("Adapter training requires a rank")
    targets = [name.strip() for name in modules.split(",")] if modules else "all-linear"
    return LoraConfig(
        task_type="CAUSAL_LM", r=rank, lora_alpha=config.alpha, lora_dropout=config.dropout,
        target_modules=targets,
        bias="none",
    )


def load_model(args: argparse.Namespace, config: Method, device: torch.device) -> PreTrainedModel:
    """Let Accelerate shard CPU weights for FSDP2 or load a local QLoRA replica."""
    options: dict[str, Any] = {"dtype": torch.float32 if args.cpu else torch.bfloat16}
    if config.method == "qlora":
        options["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=torch.bfloat16,
        )
        options["device_map"] = {"": device}
    return AutoModelForCausalLM.from_pretrained(args.model, revision=args.revision, **options)


class ISTSTrainer(SFTTrainer):
    """Compute validation loss and generate independent replies before checkpoint selection."""

    def __init__(
        self, *args: Any, validation: list[Example], max_new_tokens: int, end_id: int, **kwargs: Any,
    ) -> None:
        """Keep validation metadata aligned with the unshuffled evaluation dataset."""
        super().__init__(*args, **kwargs)
        self.validation = validation
        self.max_new_tokens = max_new_tokens
        self.end_id = end_id

    @torch.no_grad()
    def generate_replies(self) -> dict[str, str]:
        """Decode only new tokens from left-padded prompts, sharding examples across replicas."""
        tokenizer = cast(PreTrainedTokenizerBase, self.processing_class)
        dataset = cast(Dataset, self.eval_dataset)
        accelerator = self.accelerator
        model = accelerator.unwrap_model(self.model)
        model.eval()
        rank, world = accelerator.process_index, accelerator.num_processes
        size = self.args.per_device_eval_batch_size
        replies = []
        for start in tqdm(range(0, len(self.validation), size * world), desc="Validation F1",
                          disable=not accelerator.is_main_process):
            batch = range(start + rank, min(start + size * world, len(self.validation)), world)
            # FSDP ranks must call generate equally often, including a partial final batch.
            if not batch and not self.is_fsdp_enabled:
                continue
            prompts = []
            for index in batch or [0]:
                row = dataset[index]
                length = row["labels"].count(-100)
                prompts.append({"input_ids": row["input_ids"][:length]})
            inputs = tokenizer.pad(prompts, padding_side="left", return_tensors="pt").to(accelerator.device)
            generated = model.generate(
                **inputs, do_sample=False, num_beams=1, use_cache=True, max_new_tokens=self.max_new_tokens,
                synced_gpus=self.is_fsdp_enabled,
                eos_token_id=self.end_id, pad_token_id=tokenizer.pad_token_id,
            )
            if not batch:
                continue
            answers = generated[:, inputs["input_ids"].shape[1]:]
            texts = tokenizer.batch_decode(answers, skip_special_tokens=True)
            replies.extend((self.validation[i].key, text) for i, text in zip(batch, texts, strict=True))
        return dict(gather_object(replies))

    def evaluate(self, *args: Any, **kwargs: Any) -> dict[str, float]:
        """Add pooled F1 and rejection counts to the metrics used by the trainer."""
        metrics = super().evaluate(*args, **kwargs)
        replies = self.generate_replies()
        results: list[dict[str, float]] = [{}]
        if self.is_world_process_zero():
            assert self.args.output_dir is not None
            directory = Path(self.args.output_dir) / "validation" / f"step-{self.state.global_step}"
            results[0] = score_replies(self.validation, replies, directory)
        broadcast_object_list(results)
        scores = {f"eval_{key}": value for key, value in results[0].items()}
        self.log(scores)
        return {**metrics, **scores}


def training_options(args: argparse.Namespace, config: Method, output: Path) -> SFTConfig:
    """Keep global batch size fixed across devices by adjusting gradient accumulation."""
    world_size = int(os.environ.get("WORLD_SIZE", 1))
    steps, remainder = divmod(config.effective_batch_size, args.batch_size * world_size)
    if remainder:
        raise ValueError("effective_batch_size must be divisible by --batch-size times WORLD_SIZE")
    optimizer = "adamw_torch_fused" if args.fsdp or config.method == "full" else "adamw_8bit"
    save = not args.benchmark_steps and not (args.smoke and args.fsdp and config.method == "full")
    distributed: dict[str, Any] = {}
    if args.fsdp:
        # Set these before Accelerate initializes the process group and before loading weights.
        state_type = "SHARDED_STATE_DICT" if config.method == "full" else "FULL_STATE_DICT"
        os.environ["ACCELERATE_USE_FSDP"] = "true"
        os.environ["FSDP_STATE_DICT_TYPE"] = state_type
        # Reduce-scatter every microbatch to avoid accumulating full gradients on each rank.
        distributed = {
            "fsdp": True,
            "fsdp_config": {
                "version": 2,
                "auto_wrap_policy": "TRANSFORMER_BASED_WRAP",
                "reshard_after_forward": True,
                "cpu_ram_efficient_loading": True,
                "activation_checkpointing": True,
                "state_dict_type": state_type,
            },
            "accelerator_config": {"gradient_accumulation_kwargs": {"sync_each_batch": True}},
        }
    return SFTConfig(
        output_dir=str(output), seed=args.seed, data_seed=args.seed,
        num_train_epochs=config.epochs, max_steps=1 if args.smoke else args.benchmark_steps or -1,
        per_device_train_batch_size=args.batch_size, per_device_eval_batch_size=args.batch_size,
        gradient_accumulation_steps=1 if args.smoke else steps,
        learning_rate=config.learning_rate, lr_scheduler_type="cosine",
        warmup_steps=0 if args.smoke else config.warmup, weight_decay=config.weight_decay,
        max_grad_norm=1.0, optim="adamw_torch" if args.cpu else optimizer,
        use_cpu=args.cpu, bf16=not args.cpu, activation_checkpointing=not (args.cpu or args.fsdp),
        ddp_find_unused_parameters=config.method == "full",
        max_length=None, dataset_kwargs={"skip_prepare_dataset": True},
        eval_strategy="no" if args.benchmark_steps else "epoch",
        save_strategy="epoch" if save else "no", prediction_loss_only=True,
        load_best_model_at_end=save, metric_for_best_model=METRIC, greater_is_better=True,
        report_to="wandb" if args.wandb else "none", logging_steps=5, logging_first_step=True,
        **distributed,
    )


def run_directory(args: argparse.Namespace, config: Method) -> Path:
    """Name runs so pilot settings, chunk modes and seeds cannot overwrite one another."""
    if args.output:
        return args.output.resolve()
    name = f"{config.method}-lr{config.learning_rate}"
    if config.rank is not None:
        name += f"-r{config.rank}"
    name += f"-seed{args.seed}"
    world = int(os.environ.get("WORLD_SIZE", 1))
    if world > 1:
        name += f"-{'fsdp' if args.fsdp else 'ddp'}{world}-bs{config.effective_batch_size}"
    if args.benchmark_steps:
        name += f"-benchmark{args.benchmark_steps}"
    if args.smoke:
        name += "-smoke"
    root = ROOT / "training_runs"
    return root / Path(args.model).name / args.chunks / name


def main(argv: list[str] | None = None) -> None:
    """Train, save epoch checkpoints and export the best adapter or full checkpoint."""
    args, config = arguments(argv)
    if not shutil.which("perl"):
        raise RuntimeError("Perl is required to select the best checkpoint by F1")
    if not args.cpu and not (torch.cuda.is_available() and torch.cuda.is_bf16_supported()):
        raise RuntimeError("Use a BF16-capable CUDA GPU or --cpu with a tiny model")
    output = run_directory(args, config)
    options = training_options(args, config, output)
    set_seed(args.seed)
    train, validation, split = prepare(args.chunks)
    instructions = instructions_for(args.chunks)
    if args.smoke:
        train = train[:args.batch_size * options.world_size]
        validation = validation[:args.batch_size * options.world_size]

    tokenizer = AutoTokenizer.from_pretrained(args.model, revision=args.revision)
    if tokenizer is None:
        raise ValueError(f"No tokenizer found for {args.model}")
    if args.chat_template:
        tokenizer.chat_template = args.chat_template.read_text(encoding="utf-8")
    if not tokenizer.chat_template:
        raise ValueError("The tokenizer needs a chat template. Supply --chat-template FILE.")
    end_id = get_chat_template_end_of_turn_token_id(tokenizer)
    if end_id is None:
        end_id = tokenizer.eos_token_id
    if end_id is None:
        raise ValueError("Chat tokenizer has no end-of-turn or EOS token")
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token_id = end_id

    manifest = {
        "target_modules": args.target_modules, "end_id": end_id, "benchmark_steps": args.benchmark_steps,
        "chat_template_sha256": digest(tokenizer.get_chat_template().encode()),
        **asdict(config), "model": args.model, "chunks": args.chunks, "seed": args.seed,
        "batch_size": args.batch_size, "world_size": options.world_size, "cpu": args.cpu,
        "fsdp": args.fsdp, "gradient_accumulation_steps": options.gradient_accumulation_steps,
        "max_new_tokens": args.max_new_tokens, "smoke": args.smoke,
        "data_sha256": digest(json.dumps([e.conversation(instructions) for e in train + validation]).encode()),
    }
    if args.revision:
        manifest["revision"] = args.revision
    if "ISTS_KERNEL_BUILDS" in os.environ:
        manifest["kernel_builds"] = json.loads(os.environ["ISTS_KERNEL_BUILDS"])
    checkpoint = None
    if args.resume:
        saved = output / "run.json"
        previous = json.loads(saved.read_text()) if saved.exists() else {}
        previous.setdefault("alpha_multiplier", 2)  # Original runs always used twice the rank.
        if previous != manifest:
            raise ValueError("Run settings differ. Check the original settings in run.json")
        checkpoint = get_last_checkpoint(str(output))
        if not checkpoint:
            print("No checkpoint saved before interruption. Starting from the first epoch.")
    elif options.process_index == 0:
        output.mkdir(parents=True, exist_ok=True)
        if any(output.iterdir()):
            raise ValueError(f"{output} is not empty. Use --resume or choose a new --output")
        write_text(output / "run.json", json.dumps(manifest, indent=2))
        write_text(output / "split.json", json.dumps(split, indent=2))
        write_text(output / "prompt.txt", instructions)

    if options.process_index == 0:
        strategy = "FSDP2" if args.fsdp else "DDP" if options.world_size > 1 else "single"
        print(f"Run directory: {output}", flush=True)
        print(f"{strategy}: {options.world_size} processes, "
              f"global batch {options.world_size * args.batch_size * options.gradient_accumulation_steps}", flush=True)
    trainer = ISTSTrainer(
        model=load_model(args, config, options.device), args=options, processing_class=tokenizer,
        train_dataset=encode(train, tokenizer, instructions, end_id),
        eval_dataset=None if args.benchmark_steps else encode(validation, tokenizer, instructions, end_id),
        validation=validation, max_new_tokens=args.max_new_tokens, end_id=end_id,
        peft_config=adapter_config(config, args.target_modules),
    )
    if args.fsdp and not trainer.accelerator.is_fsdp2:
        raise RuntimeError("The distributed launcher did not initialize FSDP2")
    if torch.cuda.is_available() and not args.cpu:
        torch.cuda.reset_peak_memory_stats()
    tracking = nullcontext()
    if args.wandb and trainer.is_world_process_zero():
        tracking = wandb.init(
            project=os.getenv("WANDB_PROJECT", "ists-finetuning"),
            name=f"{Path(args.model).name}/{args.chunks}/{output.name}",
            mode=args.wandb, dir=str(output), config={"ists": manifest, "checkpoint": checkpoint},
        )
        if args.wandb == "offline":
            directory = Path(tracking.dir).parent
            print(f"Live sync: wandb beta sync --live {shlex.quote(str(directory))}", flush=True)

    with tracking as run:
        train_and_save(trainer, checkpoint, output, len(train), 0 if args.benchmark_steps else len(validation), run)


def train_and_save(
    trainer: ISTSTrainer, checkpoint: str | None, output: Path, train_pairs: int, validation_pairs: int,
    run: wandb.Run | None,
) -> None:
    """Train on all ranks and publish the final metrics once, after saving the selected model."""
    options = trainer.args
    result = trainer.train(resume_from_checkpoint=checkpoint)
    if options.load_best_model_at_end:
        if trainer.is_fsdp_enabled:
            # Keep resumable epoch shards and export the selected model in Hugging Face format.
            plugin = trainer.accelerator.state.fsdp_plugin
            assert plugin is not None
            plugin.set_state_dict_type("FULL_STATE_DICT")
        trainer.save_model(str(output / "best"))
    peaks = [] if options.use_cpu else gather_object([torch.cuda.max_memory_allocated()])
    if trainer.is_world_process_zero():
        assert trainer.model is not None
        summary = {
            "peak_memory_per_gpu_bytes": peaks,
            **result.metrics, "best_checkpoint": trainer.state.best_model_checkpoint,
            METRIC: trainer.state.best_metric, "train_pairs": train_pairs, "validation_pairs": validation_pairs,
            "trainable_parameters": sum(p.numel() for p in trainer.model.parameters() if p.requires_grad),
            "peak_memory_bytes": max(peaks, default=None),
        }
        write_text(output / "summary.json", json.dumps(summary, indent=2))
        if run is not None:
            run.summary.update(summary)
        if options.load_best_model_at_end:
            print(f"Best checkpoint: {output / 'best'} ({METRIC} = {trainer.state.best_metric})")
        else:
            print(f"Test finished without saving model weights. See {output / 'summary.json'}")


if __name__ == "__main__":
    main()
