"""
Evaluate BASE vs FINE-TUNED model on the held-out test set.

Metrics (both are exact-match style, so there is no label ambiguity):
  * exact_match  : fraction of test notes for which the model's parsed JSON
                   equals the gold JSON on ALL five fields.
  * field_accuracy: fraction of individual fields extracted correctly
                   (more forgiving, shows partial progress).
  * valid_json   : fraction of outputs that were parseable JSON at all.

Results are printed and written to results/eval.json. Nothing here invents
numbers — the JSON is produced only by actually running the models.
"""

import json
import re
import sys
from pathlib import Path

import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer, set_seed

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import config
from src.task import FIELDS, SYSTEM_PROMPT, build_user_prompt


def load_test_records() -> list:
    """Read the test JSONL and recover (prompt-messages, gold-dict) pairs."""
    records = []
    with config.TEST_FILE.open(encoding="utf-8") as f:
        for line in f:
            msgs = json.loads(line)["messages"]
            gold = json.loads(msgs[-1]["content"])  # assistant turn = gold JSON
            prompt_msgs = msgs[:-1]                  # system + user only
            records.append((prompt_msgs, gold))
    return records


def extract_json(text: str) -> dict | None:
    """Pull the first {...} block out of the model output and parse it."""
    match = re.search(r"\{.*\}", text, re.DOTALL)
    if not match:
        return None
    try:
        return json.loads(match.group(0))
    except json.JSONDecodeError:
        return None


def normalize(value) -> str:
    """Compare fields as trimmed lowercase strings (quantity ints included)."""
    return str(value).strip().lower()


@torch.no_grad()
def generate(model, tokenizer, prompt_msgs: list) -> str:
    inputs = tokenizer.apply_chat_template(
        prompt_msgs,
        add_generation_prompt=True,
        return_tensors="pt",
    ).to(model.device)
    out = model.generate(
        inputs,
        max_new_tokens=config.GEN.max_new_tokens,
        do_sample=config.GEN.do_sample,
        pad_token_id=tokenizer.pad_token_id,
    )
    # Decode only the newly generated tokens.
    gen_tokens = out[0][inputs.shape[1]:]
    return tokenizer.decode(gen_tokens, skip_special_tokens=True)


def score(model, tokenizer, records: list) -> dict:
    n = len(records)
    exact_hits = 0
    field_hits = 0
    valid_json = 0
    total_fields = n * len(FIELDS)

    for prompt_msgs, gold in records:
        raw = generate(model, tokenizer, prompt_msgs)
        pred = extract_json(raw)
        if pred is None:
            continue
        valid_json += 1

        per_field_correct = 0
        for key in FIELDS:
            if key in pred and normalize(pred[key]) == normalize(gold[key]):
                per_field_correct += 1
        field_hits += per_field_correct
        if per_field_correct == len(FIELDS):
            exact_hits += 1

    return {
        "n_examples": n,
        "exact_match": round(exact_hits / n, 4),
        "field_accuracy": round(field_hits / total_fields, 4),
        "valid_json_rate": round(valid_json / n, 4),
    }


def load_base(tokenizer):
    use_bf16 = torch.cuda.is_available() and torch.cuda.is_bf16_supported()
    dtype = torch.bfloat16 if use_bf16 else torch.float16
    model = AutoModelForCausalLM.from_pretrained(
        config.MODEL_NAME,
        torch_dtype=dtype,
        device_map="auto" if torch.cuda.is_available() else None,
    )
    model.eval()
    return model


def main() -> None:
    set_seed(config.SEED)

    if not config.TEST_FILE.exists():
        raise FileNotFoundError(
            f"{config.TEST_FILE} not found. Run `python src/prepare_data.py` first."
        )

    tokenizer = AutoTokenizer.from_pretrained(config.MODEL_NAME)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    records = load_test_records()

    print(f"Evaluating BASE model ({config.MODEL_NAME}) on {len(records)} examples...")
    base_model = load_base(tokenizer)
    base_scores = score(base_model, tokenizer, records)
    print("  base:", base_scores)

    # Free base weights before loading the fine-tuned version.
    del base_model
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    if not config.ADAPTER_DIR.exists() or not any(config.ADAPTER_DIR.iterdir()):
        raise FileNotFoundError(
            f"No adapter found in {config.ADAPTER_DIR}. Run `python src/train.py` first."
        )

    print("Evaluating FINE-TUNED model (base + LoRA adapter)...")
    ft_base = load_base(tokenizer)
    ft_model = PeftModel.from_pretrained(ft_base, str(config.ADAPTER_DIR))
    ft_model.eval()
    ft_scores = score(ft_model, tokenizer, records)
    print("  fine-tuned:", ft_scores)

    delta = {
        "exact_match": round(ft_scores["exact_match"] - base_scores["exact_match"], 4),
        "field_accuracy": round(
            ft_scores["field_accuracy"] - base_scores["field_accuracy"], 4
        ),
        "valid_json_rate": round(
            ft_scores["valid_json_rate"] - base_scores["valid_json_rate"], 4
        ),
    }

    results = {
        "model_name": config.MODEL_NAME,
        "seed": config.SEED,
        "base": base_scores,
        "fine_tuned": ft_scores,
        "delta": delta,
    }

    config.RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    out_path = config.RESULTS_DIR / "eval.json"
    with out_path.open("w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)

    print(f"\nWrote results to {out_path}")
    print(json.dumps(results, indent=2))
    print(
        "\nNext: copy exact_match (base vs fine-tuned) into the README results table."
    )


if __name__ == "__main__":
    main()
