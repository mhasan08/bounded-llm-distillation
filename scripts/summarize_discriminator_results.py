import argparse
import csv
import json
import statistics
from pathlib import Path


FAMILIES = ("qwen", "llama")
CANDIDATES = ("base", "lora")
BACKBONES = ("distilbert", "roberta")
SEEDS = (42, 50, 100)


def mean_std(values: list[float]) -> tuple[float, float]:
    return statistics.mean(values), statistics.pstdev(values)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results-dir", default="results/raw")
    parser.add_argument("--output", default="results/summary/discriminator_recomputed.csv")
    args = parser.parse_args()

    source = Path(args.results_dir)
    rows = []
    for family in FAMILIES:
        for candidate in CANDIDATES:
            for backbone in BACKBONES:
                metrics = []
                for seed in SEEDS:
                    path = source / f"disc_{family}_{candidate}_{backbone}_{seed}.json"
                    with path.open("r", encoding="utf-8") as handle:
                        metrics.append(json.load(handle)["metrics"])
                accuracies = [item["eval_accuracy"] for item in metrics]
                aucs = [item["eval_auc"] for item in metrics]
                acc_mean, acc_std = mean_std(accuracies)
                auc_mean, auc_std = mean_std(aucs)
                rows.append({
                    "family": family.title(),
                    "candidate": "LoRA" if candidate == "lora" else "Base",
                    "backbone": "DistilBERT" if backbone == "distilbert" else "RoBERTa",
                    "accuracy_mean": acc_mean,
                    "accuracy_std": acc_std,
                    "auc_mean": auc_mean,
                    "auc_std": auc_std,
                    "advantage": abs(acc_mean - 0.5),
                })

    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(f"Saved {len(rows)} aggregated rows to {output}")


if __name__ == "__main__":
    main()
