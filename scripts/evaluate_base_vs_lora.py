"""Compare base and LoRA candidates against the same teacher responses."""

import argparse
import json
from pathlib import Path

import numpy as np
from sentence_transformers import SentenceTransformer


def load_by_id(path: Path) -> dict[str, dict]:
    with path.open("r", encoding="utf-8") as handle:
        return {row["id"]: row for row in map(json.loads, handle)}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-file", required=True)
    parser.add_argument("--lora-file", required=True)
    parser.add_argument(
        "--model",
        default="sentence-transformers/all-MiniLM-L6-v2",
    )
    args = parser.parse_args()

    base = load_by_id(Path(args.base_file))
    lora = load_by_id(Path(args.lora_file))
    ids = sorted(base.keys() & lora.keys())
    if not ids:
        raise ValueError("The base and LoRA files do not share prompt IDs")

    model = SentenceTransformer(args.model)
    teacher_emb = model.encode(
        [base[item]["teacher_response"] for item in ids], normalize_embeddings=True
    )
    base_emb = model.encode(
        [base[item]["base_response"] for item in ids], normalize_embeddings=True
    )
    lora_emb = model.encode(
        [lora[item]["student_response"] for item in ids], normalize_embeddings=True
    )

    base_similarity = np.sum(teacher_emb * base_emb, axis=1)
    lora_similarity = np.sum(teacher_emb * lora_emb, axis=1)
    print(f"Prompts: {len(ids)}")
    print(f"Teacher vs base: {base_similarity.mean():.6f}")
    print(f"Teacher vs LoRA: {lora_similarity.mean():.6f}")
    print(f"Delta: {(lora_similarity - base_similarity).mean():.6f}")


if __name__ == "__main__":
    main()
