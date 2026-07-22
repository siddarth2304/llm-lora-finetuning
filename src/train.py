"""
LoRA supervised fine-tuning (SFT) of the base model.

WHAT LoRA DOES (the interview version)
--------------------------------------
A pretrained weight matrix W (say d x d) is frozen. LoRA adds a small trainable
update dW = B @ A, where A is (r x d) and B is (d x r) with rank r << d. Only A
and B are trained; W never changes. The effective weight becomes
    W_eff = W + (alpha / r) * B @ A
So we optimize ~2*r*d parameters per adapted layer instead of d*d — a tiny
fraction. At the start B is zero, so the model begins exactly as the base model
and learns a small correction on top.

WHY FREEZE THE BASE WEIGHTS?
  * Memory: no optimizer state for billions of params -> fits a free GPU.
  * Reusability: the base model stays intact; the adapter is a few MB you can
    swap in/out or share independently.
  * Less catastrophic forgetting: the pretrained knowledge is preserved.

WHICH LAYERS GET ADAPTERS?
See config.LORA.target_modules — the attention projections (q/k/v/o) and the MLP
projections (gate/up/down). We adapt both because extraction benefits from
tuning how the model attends AND how it transforms features.
"""

import sys
from pathlib import Path

import torch
from datasets import load_dataset
from peft import LoraConfig, get_peft_model
from transformers import AutoModelForCausalLM, AutoTokenizer, set_seed
from trl import SFTConfig, SFTTrainer

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import config


def get_tokenizer():
    tok = AutoTokenizer.from_pretrained(config.MODEL_NAME)
    # Causal LMs need a pad token; fall back to EOS if none is defined.
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    return tok


def get_base_model():
    """Load the frozen base model. Uses bf16 if the GPU supports it, else fp16."""
    use_bf16 = torch.cuda.is_available() and torch.cuda.is_bf16_supported()
    dtype = torch.bfloat16 if use_bf16 else torch.float16
    model = AutoModelForCausalLM.from_pretrained(
        config.MODEL_NAME,
        torch_dtype=dtype,
        device_map="auto" if torch.cuda.is_available() else None,
    )
    model.config.use_cache = False  # required when training with grad checkpointing
    return model


def build_lora_config() -> LoraConfig:
    """Translate our config.LORA dataclass into a peft LoraConfig."""
    return LoraConfig(
        r=config.LORA.r,
        lora_alpha=config.LORA.alpha,
        lora_dropout=config.LORA.dropout,
        target_modules=config.LORA.target_modules,
        bias=config.LORA.bias,
        task_type=config.LORA.task_type,
    )


def main() -> None:
    # Deterministic seeds across python/numpy/torch.
    set_seed(config.SEED)

    if not config.TRAIN_FILE.exists():
        raise FileNotFoundError(
            f"{config.TRAIN_FILE} not found. Run `python src/prepare_data.py` first."
        )

    tokenizer = get_tokenizer()
    model = get_base_model()

    # Wrap the frozen base model with LoRA adapters.
    lora_config = build_lora_config()
    model = get_peft_model(model, lora_config)
    # Prints e.g. "trainable params: X || all params: Y || trainable%: Z" —
    # a nice thing to screenshot for the README.
    model.print_trainable_parameters()

    # Load the chat-format JSONL splits.
    dataset = load_dataset(
        "json",
        data_files={
            "train": str(config.TRAIN_FILE),
            "validation": str(config.VAL_FILE),
        },
    )

    use_bf16 = torch.cuda.is_available() and torch.cuda.is_bf16_supported()

    # SFTConfig understands the "messages" field and applies the chat template.
    # `assistant_only_loss=True` masks the prompt so loss is computed only on the
    # assistant (target JSON) tokens.
    sft_config = SFTConfig(
        output_dir=str(config.ADAPTER_DIR / "_checkpoints"),
        num_train_epochs=config.TRAIN.num_train_epochs,
        per_device_train_batch_size=config.TRAIN.per_device_train_batch_size,
        per_device_eval_batch_size=config.TRAIN.per_device_eval_batch_size,
        gradient_accumulation_steps=config.TRAIN.gradient_accumulation_steps,
        learning_rate=config.TRAIN.learning_rate,
        warmup_ratio=config.TRAIN.warmup_ratio,
        weight_decay=config.TRAIN.weight_decay,
        lr_scheduler_type=config.TRAIN.lr_scheduler_type,
        logging_steps=config.TRAIN.logging_steps,
        save_strategy=config.TRAIN.save_strategy,
        eval_strategy=config.TRAIN.eval_strategy,
        max_grad_norm=config.TRAIN.max_grad_norm,
        max_length=config.MAX_SEQ_LEN,
        bf16=use_bf16,
        fp16=not use_bf16 and torch.cuda.is_available(),
        assistant_only_loss=True,
        packing=False,
        seed=config.SEED,
        report_to="none",
    )

    trainer = SFTTrainer(
        model=model,
        args=sft_config,
        train_dataset=dataset["train"],
        eval_dataset=dataset["validation"],
        processing_class=tokenizer,
    )

    trainer.train()

    # Save ONLY the adapter (a few MB), not the full base model.
    config.ADAPTER_DIR.mkdir(parents=True, exist_ok=True)
    trainer.model.save_pretrained(str(config.ADAPTER_DIR))
    tokenizer.save_pretrained(str(config.ADAPTER_DIR))
    print(f"\nSaved LoRA adapter to {config.ADAPTER_DIR}")


if __name__ == "__main__":
    main()
