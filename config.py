"""
Central configuration for the LoRA fine-tuning project.

Everything that a reviewer (or you, in an interview) might want to tweak lives
here: the base model, the LoRA hyper-parameters, training hyper-parameters, and
all filesystem paths. Keeping these in one place means `src/*.py` and the Colab
notebook all read from a single source of truth.
"""

from dataclasses import dataclass, field
from pathlib import Path


# --------------------------------------------------------------------------- #
# Paths
# --------------------------------------------------------------------------- #
ROOT = Path(__file__).resolve().parent

DATA_DIR = ROOT / "data"          # generated JSONL splits live here
ADAPTER_DIR = ROOT / "adapters"   # trained LoRA adapter is saved here
RESULTS_DIR = ROOT / "results"    # eval.json is written here

TRAIN_FILE = DATA_DIR / "train.jsonl"
VAL_FILE = DATA_DIR / "val.jsonl"
TEST_FILE = DATA_DIR / "test.jsonl"


# --------------------------------------------------------------------------- #
# Reproducibility
# --------------------------------------------------------------------------- #
SEED = 42


# --------------------------------------------------------------------------- #
# Model
# --------------------------------------------------------------------------- #
# Swap this for any other instruction-tuned causal LM on the Hub and the rest of
# the pipeline should still work (it uses the tokenizer's chat template).
MODEL_NAME = "Qwen/Qwen2.5-1.5B-Instruct"

# Max sequence length used for tokenization/packing during SFT.
MAX_SEQ_LEN = 1024


# --------------------------------------------------------------------------- #
# LoRA hyper-parameters
# --------------------------------------------------------------------------- #
@dataclass
class LoRAConfig:
    # rank of the low-rank update matrices (A: d x r, B: r x d).
    # Higher rank = more trainable parameters = more capacity, but more memory.
    # r=16 is a common sweet spot for a task this small.
    r: int = 16

    # alpha scales the LoRA update: effective update = (alpha / r) * B @ A.
    # A common convention is alpha = 2 * r, giving a scale of 2.0 here.
    alpha: int = 32

    # dropout applied to the LoRA activations for light regularization.
    dropout: float = 0.05

    # Which linear layers get LoRA adapters. For Qwen2.5 (a LLaMA-style
    # architecture) these are the attention projections and the MLP projections.
    # Adapting both attention and MLP tends to help on generation/extraction.
    target_modules: list = field(
        default_factory=lambda: [
            "q_proj",
            "k_proj",
            "v_proj",
            "o_proj",
            "gate_proj",
            "up_proj",
            "down_proj",
        ]
    )

    bias: str = "none"          # do not train bias terms
    task_type: str = "CAUSAL_LM"


LORA = LoRAConfig()


# --------------------------------------------------------------------------- #
# Training hyper-parameters
# --------------------------------------------------------------------------- #
@dataclass
class TrainConfig:
    learning_rate: float = 2e-4          # typical for LoRA (higher than full FT)
    num_train_epochs: float = 3.0
    per_device_train_batch_size: int = 2
    per_device_eval_batch_size: int = 2
    gradient_accumulation_steps: int = 4  # effective batch size = 2 * 4 = 8
    warmup_ratio: float = 0.03
    weight_decay: float = 0.0
    lr_scheduler_type: str = "cosine"
    logging_steps: int = 10
    save_strategy: str = "epoch"
    eval_strategy: str = "epoch"
    # bf16 on modern GPUs (T4 falls back to fp16 automatically in train.py).
    bf16: bool = True
    fp16: bool = False
    # Keep the run short; this is a portfolio demo, not a leaderboard entry.
    max_grad_norm: float = 1.0


TRAIN = TrainConfig()


# --------------------------------------------------------------------------- #
# Dataset generation
# --------------------------------------------------------------------------- #
@dataclass
class DataConfig:
    n_train: int = 600
    n_val: int = 100
    n_test: int = 150


DATA = DataConfig()


# --------------------------------------------------------------------------- #
# Generation settings used at eval time
# --------------------------------------------------------------------------- #
@dataclass
class GenConfig:
    max_new_tokens: int = 128
    do_sample: bool = False   # greedy decoding for deterministic, comparable eval
    temperature: float = 0.0


GEN = GenConfig()
