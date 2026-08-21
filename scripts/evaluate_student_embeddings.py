"""Measure teacher-candidate embedding similarity on a JSONL response file."""

import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
from sentence_transformers import SentenceTransformer


def load_jsonl(path: Path) -> list[dict]:
    with path.open("r", encoding="utf-8") as handle:
        return [json.loads(line) for line in handle]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", required=True)
    parser.add_argument(
        "--response-key",
        required=True,
        choices=["base_response", "student_response"],
    )
    parser.add_argument("--output", default=None, help="Optional per-example JSONL output")
    parser.add_argument(
        "--model",
        default="sentence-transformers/all-MiniLM-L6-v2",
    )
    parser.add_argument("--batch-size", type=int, default=32)
    args = parser.parse_args()

    rows = load_jsonl(Path(args.input))
    model = SentenceTransformer(args.model)
    teacher = model.encode(
        [row["teacher_response"] for row in rows],
        batch_size=args.batch_size,
        show_progress_bar=True,
        normalize_embeddings=True,
    )
    candidate = model.encode(
        [row[args.response_key] for row in rows],
        batch_size=args.batch_size,
        show_progress_bar=True,
        normalize_embeddings=True,
    )
    similarities = np.sum(teacher * candidate, axis=1)

    print(f"Rows: {len(rows)}")
    print(f"Mean: {float(np.mean(similarities)):.6f}")
    print(f"Median: {float(np.median(similarities)):.6f}")

    by_category: dict[str, list[float]] = defaultdict(list)
    for row, score in zip(rows, similarities):
        by_category[row.get("category", "unknown")].append(float(score))
    for category in sorted(by_category):
        print(f"{category}: {np.mean(by_category[category]):.6f}")

    if args.output:
        output = Path(args.output)
        output.parent.mkdir(parents=True, exist_ok=True)
        with output.open("w", encoding="utf-8") as handle:
            for row, score in zip(rows, similarities):
                record = {
                    "id": row["id"],
                    "category": row.get("category", "unknown"),
                    "embedding_similarity": float(score),
                }
                handle.write(json.dumps(record, ensure_ascii=False) + "\n")
        print(f"Saved: {output}")


if __name__ == "__main__":
    main()
