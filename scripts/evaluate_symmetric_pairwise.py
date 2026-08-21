import argparse
import json
from collections import Counter, defaultdict

'''
python scripts/evaluate_symmetric_pairwise.py --orig data/qwen_pairwise_teacher_vs_lora_5k_judged_50.jsonl --swap data/qwen_pairwise_teacher_vs_lora_5k_judged_50_swapped.jsonl
'''

def load_jsonl(path):
    rows = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                rows.append(json.loads(line))
    return rows

def teacher_selected(row):
    pred = row.get("judge_prediction")
    gold = row.get("teacher_position")
    if pred not in {"A", "B"}:
        return None
    return pred == gold

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--orig", required=True)
    parser.add_argument("--swap", required=True)
    args = parser.parse_args()

    orig = load_jsonl(args.orig)
    swap = load_jsonl(args.swap)

    if len(orig) != len(swap):
        raise ValueError(f"Length mismatch: orig={len(orig)}, swap={len(swap)}")

    total = 0
    consistent = 0
    consistent_correct = 0
    inconsistent = 0
    invalid = 0

    pred_orig = Counter()
    pred_swap = Counter()
    by_cat = defaultdict(lambda: [0, 0])  # correct, n among consistent

    for r1, r2 in zip(orig, swap):
        if r1["id"] != r2["id"]:
            raise ValueError(f"ID mismatch: {r1['id']} vs {r2['id']}")

        total += 1

        p1 = r1.get("judge_prediction")
        p2 = r2.get("judge_prediction")
        pred_orig[p1] += 1
        pred_swap[p2] += 1

        s1 = teacher_selected(r1)
        s2 = teacher_selected(r2)

        if s1 is None or s2 is None:
            invalid += 1
            continue

        # Consistent means the judge selects teacher in both orders
        # or selects student in both orders.
        if s1 == s2:
            consistent += 1
            if s1 is True:
                consistent_correct += 1
                by_cat[r1.get("category", "unknown")][0] += 1
            by_cat[r1.get("category", "unknown")][1] += 1
        else:
            inconsistent += 1

    coverage = consistent / total if total else 0.0
    acc = consistent_correct / consistent if consistent else 0.0
    adv = abs(acc - 0.5) if consistent else 0.0

    print("=== Symmetric Pairwise Evaluation ===")
    print(f"Total pairs: {total}")
    print(f"Consistent decisions: {consistent}")
    print(f"Inconsistent decisions: {inconsistent}")
    print(f"Invalid decisions: {invalid}")
    print(f"Consistency coverage: {coverage:.4f}")
    print(f"Accuracy among consistent: {acc:.4f}")
    print(f"Advantage among consistent: {adv:.4f}")
    print(f"Original predictions: {pred_orig}")
    print(f"Swapped predictions: {pred_swap}")

    print("\n=== Category-wise among consistent ===")
    for cat, (c, n) in sorted(by_cat.items()):
        if n:
            cat_acc = c / n
            print(f"{cat:30s} acc={cat_acc:.4f} adv={abs(cat_acc-0.5):.4f} n={n}")

if __name__ == "__main__":
    main()