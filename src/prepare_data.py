"""
Build the dataset and write deterministic train/val/test splits as JSONL.

WHY A SYNTHETIC DATASET?
Rather than depend on a large third-party dataset (which can disappear, change,
or be too big to train quickly), this project generates a small, clean,
fully-reproducible structured-extraction dataset. Every note is created from
templates with random-but-seeded field values, and the gold JSON is known by
construction. That gives us:
  * an unambiguous exact-match metric (no label noise),
  * a run that finishes well under 30 minutes on a single free GPU,
  * zero external download/availability risk.

The templates are varied enough that the base model does NOT trivially solve the
task, so the LoRA fine-tune has room to show an improvement.

Each output line is a chat-format example: {"messages": [system, user, assistant]}.
"""

import json
import random
import sys
from pathlib import Path

# Allow running as `python src/prepare_data.py` from the repo root.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import config
from src.task import to_chat


# --------------------------------------------------------------------------- #
# Vocabulary used to synthesize notes
# --------------------------------------------------------------------------- #
CUSTOMERS = [
    "Acme Corp", "Globex", "Initech", "Umbrella Ltd", "Wayne Enterprises",
    "Stark Industries", "Hooli", "Pied Piper", "Wonka Foods", "Cyberdyne",
    "Soylent Co", "Massive Dynamic", "Vandelay Imports", "Gekko & Co",
    "Bluth Company", "Duff Beverages",
]

PRODUCTS = [
    "steel bolts", "copper wire", "ceramic tiles", "office chairs",
    "laptop docks", "solar panels", "glass panels", "rubber gaskets",
    "cardboard boxes", "ink cartridges", "LED bulbs", "wooden pallets",
    "safety helmets", "network switches", "hydraulic pumps",
]

# Different phrasings so the model must actually parse, not pattern-match one form.
TEMPLATES = [
    "Order {oid}: {cust} requested {qty} units of {prod}, needed by {date}.",
    "On {date}, {cust} placed order {oid} for {qty} {prod}.",
    "{cust} (ref {oid}) — please ship {qty} {prod}. Delivery date: {date}.",
    "Ref {oid}. Customer {cust} wants {qty}x {prod}. Due {date}.",
    "PO {oid} from {cust}: {qty} {prod}. Ship on or before {date}.",
    "Please log order {oid} for {cust}: quantity {qty}, item {prod}, date {date}.",
]


def _rand_order_id(rng: random.Random) -> str:
    return f"{rng.choice('ABCDEFGH')}{rng.randint(1000, 9999)}"


def _rand_date(rng: random.Random) -> str:
    y = rng.choice([2023, 2024, 2025])
    m = rng.randint(1, 12)
    d = rng.randint(1, 28)
    return f"{y:04d}-{m:02d}-{d:02d}"


def make_record(rng: random.Random) -> dict:
    """Create one (note, gold-fields) record."""
    oid = _rand_order_id(rng)
    cust = rng.choice(CUSTOMERS)
    prod = rng.choice(PRODUCTS)
    qty = rng.randint(1, 500)
    date = _rand_date(rng)
    template = rng.choice(TEMPLATES)
    note = template.format(oid=oid, cust=cust, prod=prod, qty=qty, date=date)
    return {
        "note": note,
        "order_id": oid,
        "customer": cust,
        "product": prod,
        "quantity": qty,
        "date": date,
    }


def generate(n: int, rng: random.Random) -> list:
    """Generate n unique records (dedup on the note text)."""
    seen, out = set(), []
    while len(out) < n:
        rec = make_record(rng)
        if rec["note"] in seen:
            continue
        seen.add(rec["note"])
        out.append(rec)
    return out


def write_jsonl(path: Path, records: list) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for rec in records:
            f.write(json.dumps(to_chat(rec), ensure_ascii=False) + "\n")


def main() -> None:
    # One RNG, seeded once => fully reproducible splits.
    rng = random.Random(config.SEED)

    total = config.DATA.n_train + config.DATA.n_val + config.DATA.n_test
    all_records = generate(total, rng)

    train = all_records[: config.DATA.n_train]
    val = all_records[config.DATA.n_train : config.DATA.n_train + config.DATA.n_val]
    test = all_records[config.DATA.n_train + config.DATA.n_val :]

    write_jsonl(config.TRAIN_FILE, train)
    write_jsonl(config.VAL_FILE, val)
    write_jsonl(config.TEST_FILE, test)

    print(f"Wrote {len(train)} train  -> {config.TRAIN_FILE}")
    print(f"Wrote {len(val)} val    -> {config.VAL_FILE}")
    print(f"Wrote {len(test)} test   -> {config.TEST_FILE}")


if __name__ == "__main__":
    main()
