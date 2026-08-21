import json
import random
import argparse
from pathlib import Path
from collections import Counter

'''
python scripts/make_query_budget_splits.py --train-file data/train_4000.jsonl --out-dir data/query_splits
'''


SEED = 42

DEFAULT_TRAIN_FILE = "data/train_4000.jsonl"
OUT_DIR = Path("data/query_splits")

BUDGETS = [500, 1000, 2000, 4000]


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


def stratified_sample(rows, n, seed):
    """
    Stratified sample approximately preserving category proportions.
    """
    rng = random.Random(seed)

    by_cat = {}
    for r in rows:
        by_cat.setdefault(r["category"], []).append(r)

    for cat in by_cat:
        rng.shuffle(by_cat[cat])

    total = len(rows)

    # Initial proportional allocation
    alloc = {}
    remainders = []

    for cat, items in by_cat.items():
        exact = n * len(items) / total
        base = int(exact)
        alloc[cat] = base
        remainders.append((exact - base, cat))

    # Fill remaining slots by largest fractional remainder
    remaining = n - sum(alloc.values())
    remainders.sort(reverse=True)

    for _, cat in remainders[:remaining]:
        alloc[cat] += 1

    sampled = []
    for cat, k in alloc.items():
        sampled.extend(by_cat[cat][:k])

    rng.shuffle(sampled)
    assert len(sampled) == n

    return sampled


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--train-file", default=DEFAULT_TRAIN_FILE)
    parser.add_argument("--out-dir", default=str(OUT_DIR))
    parser.add_argument("--seed", type=int, default=SEED)
    args = parser.parse_args()

    train_file = Path(args.train_file)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    rows = load_jsonl(train_file)

    print(f"Loaded train pool: {len(rows)} from {train_file}")
    print("Full train category counts:")
    print(category_counts(rows))

    # Random budget splits
    for budget in BUDGETS:
        split_rows = stratified_sample(rows, budget, seed=args.seed + budget)
        out_path = out_dir / f"random_{budget}.jsonl"
        write_jsonl(out_path, split_rows)

        print(f"\nSaved {out_path}")
        print("Count:", len(split_rows))
        print(category_counts(split_rows))

    # Adversarial protocol seed and candidate pool
    # Seed is 500 stratified prompts.
    adv_seed = stratified_sample(rows, 500, seed=args.seed + 999)

    seed_ids = {r["id"] for r in adv_seed}
    candidate_pool = [r for r in rows if r["id"] not in seed_ids]

    # Shuffle 
    rng = random.Random(args.seed + 12345)
    rng.shuffle(candidate_pool)

    write_jsonl(out_dir / "adv_seed_500.jsonl", adv_seed)
    write_jsonl(out_dir / "adv_candidate_pool.jsonl", candidate_pool)

    print("\nSaved adversarial seed and candidate pool")
    print("adv_seed_500:", len(adv_seed), category_counts(adv_seed))
    print("adv_candidate_pool:", len(candidate_pool), category_counts(candidate_pool))

    # Sanity
    assert len(adv_seed) == 500
    assert len(candidate_pool) == len(rows) - 500
    assert not ({r["id"] for r in adv_seed} & {r["id"] for r in candidate_pool})

    print("\nDone.")


if __name__ == "__main__":
    main()