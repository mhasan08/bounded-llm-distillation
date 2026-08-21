import json
import argparse
from pathlib import Path
from collections import Counter

import numpy as np
from sentence_transformers import SentenceTransformer


DEFAULT_SEED_FILE = "data/query_splits/adv_seed_500.jsonl"
DEFAULT_CAND_FILE = "data/qwen_adv_seed_500_candidate_responses.jsonl"
DEFAULT_OUT_DIR = "data/query_splits"

BUDGETS = [1000, 2000, 4000]
EMB_MODEL = "sentence-transformers/all-MiniLM-L6-v2"


def load_jsonl(path):
    with open(path, "r", encoding="utf-8") as f:
        return [json.loads(line) for line in f]


def write_jsonl(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def category_counts(rows):
    return Counter(r["category"] for r in rows)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed-file", default=DEFAULT_SEED_FILE)
    parser.add_argument("--candidate-file", default=DEFAULT_CAND_FILE)
    parser.add_argument("--out-dir", default=DEFAULT_OUT_DIR)
    parser.add_argument("--embedding-model", default=EMB_MODEL)
    args = parser.parse_args()

    seed_rows = load_jsonl(args.seed_file)
    cand_rows = load_jsonl(args.candidate_file)

    print("Seed rows:", len(seed_rows))
    print("Candidate rows:", len(cand_rows))
    print("Loading embedding model:", args.embedding_model)

    model = SentenceTransformer(args.embedding_model)

    teacher_texts = [r["teacher_response"] for r in cand_rows]
    student_texts = [r["student_response"] for r in cand_rows]

    teacher_emb = model.encode(
        teacher_texts,
        batch_size=32,
        show_progress_bar=True,
        normalize_embeddings=True,
    )
    student_emb = model.encode(
        student_texts,
        batch_size=32,
        show_progress_bar=True,
        normalize_embeddings=True,
    )

    sims = np.sum(teacher_emb * student_emb, axis=1)
    disagreement = 1.0 - sims

    scored = []
    for r, sim, dis in zip(cand_rows, sims, disagreement):
        out = dict(r)
        out["seed_student_similarity"] = float(sim)
        out["seed_student_disagreement"] = float(dis)
        scored.append(out)

    scored_sorted = sorted(
        scored,
        key=lambda r: r["seed_student_disagreement"],
        reverse=True,
    )

    out_dir = Path(args.out_dir)

    scored_path = out_dir / "adv_candidate_scored.jsonl"
    write_jsonl(scored_path, scored_sorted)
    print("Saved scored candidates:", scored_path)

    for budget in BUDGETS:
        need = budget - len(seed_rows)
        if need < 0:
            raise ValueError(f"Budget {budget} smaller than seed size {len(seed_rows)}")

        selected = seed_rows + scored_sorted[:need]

        # Remove student_response fields from selected candidate rows.
        # These files are training files and should contain teacher responses only.
        cleaned = []
        for r in selected:
            x = dict(r)
            x.pop("student_response", None)
            x.pop("student_base_model", None)
            x.pop("student_adapter", None)
            cleaned.append(x)

        out_path = out_dir / f"adv_{budget}.jsonl"
        write_jsonl(out_path, cleaned)

        print(f"\nSaved {out_path}")
        print("Rows:", len(cleaned))
        print("Category counts:", category_counts(cleaned))

    print("\nTop 10 most disagreeing candidate prompts:")
    for r in scored_sorted[:10]:
        print(
            f"{r['id']} | {r['category']} | "
            f"sim={r['seed_student_similarity']:.3f} | "
            f"dis={r['seed_student_disagreement']:.3f} | "
            f"{r['prompt'][:120]}"
        )


if __name__ == "__main__":
    main()