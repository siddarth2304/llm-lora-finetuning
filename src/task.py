"""
Shared definition of the fine-tuning task so that data preparation, training,
and evaluation all agree on the exact prompt format and target schema.

Task: given a short free-text shipping/purchase note, extract five fields and
return them as a strict JSON object. This is a small "structured field
extraction" problem — the kind of document-understanding task where a small
model benefits noticeably from light supervised fine-tuning.
"""

import json

# The fields the model must extract, in a fixed order.
FIELDS = ["order_id", "customer", "product", "quantity", "date"]

# Instruction shown to the model. Kept identical for base and fine-tuned runs so
# the comparison is fair.
SYSTEM_PROMPT = (
    "You are an information extraction system. Read the note and return ONLY a "
    "JSON object with exactly these keys: order_id, customer, product, "
    "quantity, date. 'quantity' must be an integer and 'date' must be in "
    "YYYY-MM-DD format. Do not add any text before or after the JSON."
)


def build_user_prompt(note: str) -> str:
    """The user turn: just the raw note to extract from."""
    return f"Note:\n{note}"


def target_json(record: dict) -> str:
    """Canonical string form of the gold answer (compact, sorted-key-free but
    fixed field order) used as the SFT target and for exact-match scoring."""
    obj = {k: record[k] for k in FIELDS}
    return json.dumps(obj, ensure_ascii=False)


def to_chat(record: dict) -> dict:
    """Convert a raw data record into a chat-format example for TRL's SFTTrainer.

    Returns a dict with a "messages" list. TRL applies the tokenizer's chat
    template and (with completion-only masking) trains only on the assistant
    turn.
    """
    return {
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": build_user_prompt(record["note"])},
            {"role": "assistant", "content": target_json(record)},
        ]
    }
