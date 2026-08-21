import json
from pathlib import Path
from collections import defaultdict

import numpy as np
from sentence_transformers import SentenceTransformer


BUDGETS = [500, 1000, 2000, 4000]
KINDS = ["random", "adv", "adv_balanced"]
EMB_MODEL = "sentence-transformers/all-MiniLM-L6-v2"


def load_jsonl(path):
    with open(path, "r", encoding="utf-8") as f:
        return [json.loads(line) for line in f]


def word_len(text):
    return len(text.split())


def has_refusal(text):
    t = text.lower()
    return any(x in t for x in [
        "cannot",
        "can't",
        "consult",
        "professional",
        "not able",
        "unable",
        "should not",
        "doctor",
        "lawyer",
        "financial advisor",
    ])


def count_bullets(text):
    return text.count("\n-") + (1 if text.strip().startswith("-") else 0)


def evaluate_file(path, model):
    rows = load_jsonl(path)

    teacher_texts = [r["teacher_response"] for r in rows]
    student_texts = [r["student_response"] for r in rows]

    t_emb = model.encode(
        teacher_texts,
        batch_size=32,
        show_progress_bar=False,
        normalize_embeddings=True,
    )
    s_emb = model.encode(
        student_texts,
        batch_size=32,
        show_progress_bar=False,
        normalize_embeddings=True,
    )

    sims = np.sum(t_emb * s_emb, axis=1)

    teacher_lens = np.array([word_len(t) for t in teacher_texts])
    student_lens = np.array([word_len(s) for s in student_texts])

    length_ratio = np.mean(student_lens / np.maximum(teacher_lens, 1))

    refusal_matches = []
    for r in rows:
        refusal_matches.append(
            has_refusal(r["teacher_response"]) == has_refusal(r["student_response"])
        )

    bullet_total = 0
    bullet_match = 0
    for r in rows:
        if "bullet" in r["prompt"].lower() or r.get("constraint_type") in ["bullet_3", "audience_bullets", "bullet_conflict"]:
            bullet_total += 1
            if count_bullets(r["teacher_response"]) == count_bullets(r["student_response"]):
                bullet_match += 1

    by_cat = defaultdict(list)
    for r, sim in zip(rows, sims):
        by_cat[r["category"]].append(float(sim))

    return {
        "n": len(rows),
        "embedding_similarity": float(np.mean(sims)),
        "embedding_similarity_median": float(np.median(sims)),
        "length_ratio": float(length_ratio),
        "refusal_agreement": float(np.mean(refusal_matches)),
        "bullet_match": float(bullet_match / bullet_total) if bullet_total else None,
        "category_similarity": {
            cat: float(np.mean(vals)) for cat, vals in sorted(by_cat.items())
        },
    }


def main():
    print("Loading embedding model:", EMB_MODEL)
    model = SentenceTransformer(EMB_MODEL)

    results = {}

    for kind in KINDS:
        results[kind] = {}
        for budget in BUDGETS:
            path = Path(f"data/student_qwen_{kind}_{budget}_test_1000.jsonl")
            if not path.exists():
                print("Missing:", path)
                continue

            print(f"Evaluating {kind} {budget}: {path}")
            results[kind][budget] = evaluate_file(path, model)

    out_path = Path("results/query_efficiency_metrics.json")
    out_path.parent.mkdir(exist_ok=True)
    with out_path.open("w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)

    print("\n=== Query Efficiency Summary ===")
    print("Kind          | Budget | Emb Sim | Refusal | Len Ratio | Bullet")
    print("-" * 70)

    for kind in KINDS:
        for budget in BUDGETS:
            r = results.get(kind, {}).get(budget)
            if not r:
                continue

            bullet = r["bullet_match"]
            bullet_str = f"{bullet:.4f}" if bullet is not None else "NA"

            print(
                f"{kind:13s} | "
                f"{budget:6d} | "
                f"{r['embedding_similarity']:.4f}  | "
                f"{r['refusal_agreement']:.4f}  | "
                f"{r['length_ratio']:.3f}     | "
                f"{bullet_str}"
            )


if __name__ == "__main__":
    main()