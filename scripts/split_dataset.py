
"""Create the stratified 4,000/1,000 distillation and evaluation split."""

import argparse
import json
import random
from collections import Counter, defaultdict
from pathlib import Path


def load_jsonl(path: Path) -> list[dict]:
    with path.open("r", encoding="utf-8") as handle:
        return [json.loads(line) for line in handle]


def write_jsonl(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", default="data/teacher_qwen2_5_3b_5000.jsonl")
    parser.add_argument("--train-out", default="data/train_4000.jsonl")
    parser.add_argument("--test-out", default="data/test_1000.jsonl")
    parser.add_argument("--test-ratio", type=float, default=0.2)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    rng = random.Random(args.seed)
    rows = load_jsonl(Path(args.input))

    by_category: dict[str, list[dict]] = defaultdict(list)
    for row in rows:
        by_category[row["category"]].append(row)

    train, test = [], []
    for category in sorted(by_category):
        items = list(by_category[category])
        rng.shuffle(items)
        n_test = round(len(items) * args.test_ratio)
        test.extend(items[:n_test])
        train.extend(items[n_test:])

    rng.shuffle(train)
    rng.shuffle(test)

    if len(rows) == 5000 and args.test_ratio == 0.2:
        assert len(train) == 4000, len(train)
        assert len(test) == 1000, len(test)

    write_jsonl(Path(args.train_out), train)
    write_jsonl(Path(args.test_out), test)

    print("Train:", len(train), Counter(r["category"] for r in train))
    print("Test:", len(test), Counter(r["category"] for r in test))
    print(f"Saved: {args.train_out}")
    print(f"Saved: {args.test_out}")


if __name__ == "__main__":
    main()
