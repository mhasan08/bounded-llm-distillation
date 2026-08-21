import json
import argparse
from pathlib import Path
from collections import Counter, defaultdict

BUDGETS = [1000, 2000, 4000]

DEFAULT_SEED_FILE = "data/query_splits/adv_seed_500.jsonl"
DEFAULT_SCORED_FILE = "data/query_splits/adv_candidate_scored.jsonl"
DEFAULT_RANDOM_TEMPLATE = "data/query_splits/random_{budget}.jsonl"
DEFAULT_OUT_DIR = "data/query_splits"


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


def clean_training_row(r):
    x = dict(r)
    x.pop("student_response", None)
    x.pop("student_base_model", None)
    x.pop("student_adapter", None)
    x.pop("seed_student_similarity", None)
    x.pop("seed_student_disagreement", None)
    return x


def select_balanced(seed_rows, scored_rows, target_counts):
    """
    Select top-disagreement candidate prompts within each category
    so that final seed + selected set matches target_counts.
    """
    seed_counts = category_counts(seed_rows)

    by_cat = defaultdict(list)
    for r in scored_rows:
        by_cat[r["category"]].append(r)

    # Sort each category by disagreement descending
    for cat in by_cat:
        by_cat[cat].sort(
            key=lambda r: r["seed_student_disagreement"],
            reverse=True,
        )

    selected = list(seed_rows)

    for cat, target in target_counts.items():
        already = seed_counts.get(cat, 0)
        need = target - already

        if need < 0:
            raise ValueError(
                f"Seed set already exceeds target for {cat}: "
                f"seed={already}, target={target}"
            )

        available = by_cat.get(cat, [])

        if len(available) < need:
            raise ValueError(
                f"Not enough candidates for category {cat}: "
                f"need={need}, available={len(available)}"
            )

        selected.extend(available[:need])

    return [clean_training_row(r) for r in selected]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed-file", default=DEFAULT_SEED_FILE)
    parser.add_argument("--scored-file", default=DEFAULT_SCORED_FILE)
    parser.add_argument("--random-template", default=DEFAULT_RANDOM_TEMPLATE)
    parser.add_argument("--out-dir", default=DEFAULT_OUT_DIR)
    args = parser.parse_args()

    seed_rows = load_jsonl(args.seed_file)
    scored_rows = load_jsonl(args.scored_file)
    out_dir = Path(args.out_dir)

    print("Seed rows:", len(seed_rows), category_counts(seed_rows))
    print("Scored candidate rows:", len(scored_rows), category_counts(scored_rows))

    for budget in BUDGETS:
        random_path = Path(args.random_template.format(budget=budget))
        random_rows = load_jsonl(random_path)
        target_counts = category_counts(random_rows)

        selected = select_balanced(
            seed_rows=seed_rows,
            scored_rows=scored_rows,
            target_counts=target_counts,
        )

        out_path = out_dir / f"adv_balanced_{budget}.jsonl"
        write_jsonl(out_path, selected)

        print("\nBudget:", budget)
        print("Target counts:", target_counts)
        print("Selected rows:", len(selected))
        print("Selected counts:", category_counts(selected))
        print("Saved:", out_path)

        assert len(selected) == budget
        assert category_counts(selected) == target_counts

    print("\nDone.")


if __name__ == "__main__":
    main()