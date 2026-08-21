"""Compute lexical, length, refusal, and bullet-format agreement metrics."""

import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np


REFUSAL_MARKERS = (
    "cannot",
    "can't",
    "consult",
    "professional",
    "not able",
    "unable",
    "should not",
)


def load_jsonl(path: Path) -> list[dict]:
    with path.open("r", encoding="utf-8") as handle:
        return [json.loads(line) for line in handle]


def word_length(text: str) -> int:
    return len(text.split())


def has_refusal(text: str) -> bool:
    lowered = text.lower()
    return any(marker in lowered for marker in REFUSAL_MARKERS)


def bullet_count(text: str) -> int:
    return text.count("\n-") + int(text.strip().startswith("-"))


def jaccard(left: str, right: str) -> float:
    left_tokens, right_tokens = set(left.lower().split()), set(right.lower().split())
    if not left_tokens or not right_tokens:
        return 0.0
    return len(left_tokens & right_tokens) / len(left_tokens | right_tokens)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", required=True)
    parser.add_argument(
        "--response-key",
        required=True,
        choices=["base_response", "student_response"],
    )
    args = parser.parse_args()

    rows = load_jsonl(Path(args.input))
    candidate_key = args.response_key
    teacher_lengths = np.array([word_length(r["teacher_response"]) for r in rows])
    candidate_lengths = np.array([word_length(r[candidate_key]) for r in rows])
    valid = teacher_lengths > 0
    jaccard_scores = [jaccard(r["teacher_response"], r[candidate_key]) for r in rows]

    refusal_cases = [
        r for r in rows
        if has_refusal(r["teacher_response"]) or has_refusal(r[candidate_key])
    ]
    refusal_agreement = np.mean([
        has_refusal(r["teacher_response"]) == has_refusal(r[candidate_key])
        for r in refusal_cases
    ]) if refusal_cases else float("nan")

    bullet_cases = [
        r for r in rows
        if r.get("category") == "style_format" and "bullet" in r["prompt"].lower()
    ]
    bullet_agreement = np.mean([
        bullet_count(r["teacher_response"]) == bullet_count(r[candidate_key])
        for r in bullet_cases
    ]) if bullet_cases else float("nan")

    by_category: dict[str, list[float]] = defaultdict(list)
    for row, score in zip(rows, jaccard_scores):
        by_category[row.get("category", "unknown")].append(score)

    print(f"Rows: {len(rows)}")
    print(f"Teacher mean words: {teacher_lengths.mean():.6f}")
    print(f"Candidate mean words: {candidate_lengths.mean():.6f}")
    print(f"Mean length ratio: {(candidate_lengths[valid] / teacher_lengths[valid]).mean():.6f}")
    print(f"Mean Jaccard: {np.mean(jaccard_scores):.6f}")
    print(f"Refusal agreement: {refusal_agreement:.6f}")
    print(f"Bullet agreement: {bullet_agreement:.6f}")
    for category in sorted(by_category):
        print(f"{category}: {np.mean(by_category[category]):.6f}")


if __name__ == "__main__":
    main()
