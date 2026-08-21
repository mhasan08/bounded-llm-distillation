"""Dependency-free repository and result validation used by CI."""

import csv
import hashlib
import json
import re
import statistics
from decimal import Decimal, ROUND_HALF_UP
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
SECRET_PATTERNS = [
    re.compile(r"hf_[A-Za-z0-9]{20,}"),
    re.compile(r"github_pat_[A-Za-z0-9_]{20,}"),
    re.compile(r"ghp_[A-Za-z0-9]{20,}"),
    re.compile(r"sk-[A-Za-z0-9_-]{20,}"),
]


def validate_json_files() -> int:
    files = sorted((ROOT / "results" / "raw").glob("*.json"))
    if len(files) != 25:
        raise AssertionError(f"Expected 25 raw result JSON files, found {len(files)}")
    for path in files:
        with path.open("r", encoding="utf-8") as handle:
            json.load(handle)
    return len(files)


def validate_csv_files() -> int:
    files = sorted((ROOT / "results" / "summary").glob("*.csv"))
    if len(files) != 5:
        raise AssertionError(f"Expected 5 summary CSV files, found {len(files)}")
    for path in files:
        with path.open("r", encoding="utf-8", newline="") as handle:
            rows = list(csv.DictReader(handle))
        if not rows:
            raise AssertionError(f"Summary file is empty: {path}")
    return len(files)


def paper_round(value) -> float:
    decimal_value = value if isinstance(value, Decimal) else Decimal(str(value))
    return float(decimal_value.quantize(Decimal("0.001"), rounding=ROUND_HALF_UP))


def validate_discriminator_summary() -> None:
    summary_path = ROOT / "results" / "summary" / "discriminator_summary.csv"
    with summary_path.open("r", encoding="utf-8", newline="") as handle:
        summary = {
            (row["family"].lower(), row["candidate"].lower(), row["backbone"].lower()): row
            for row in csv.DictReader(handle)
        }

    for family in ("qwen", "llama"):
        for candidate in ("base", "lora"):
            for backbone in ("distilbert", "roberta"):
                metrics = []
                for seed in (42, 50, 100):
                    path = ROOT / "results" / "raw" / (
                        f"disc_{family}_{candidate}_{backbone}_{seed}.json"
                    )
                    with path.open("r", encoding="utf-8") as handle:
                        metrics.append(json.load(handle)["metrics"])

                accuracies = [Decimal(str(item["eval_accuracy"])) for item in metrics]
                aucs = [Decimal(str(item["eval_auc"])) for item in metrics]
                accuracy_mean = statistics.mean(accuracies)
                expected = {
                    "accuracy_mean": paper_round(accuracy_mean),
                    "accuracy_std": paper_round(statistics.pstdev(accuracies)),
                    "auc_mean": paper_round(statistics.mean(aucs)),
                    "auc_std": paper_round(statistics.pstdev(aucs)),
                    "advantage": paper_round(abs(accuracy_mean - Decimal("0.5"))),
                }
                row = summary[(family, candidate, backbone)]
                for field, value in expected.items():
                    if float(row[field]) != value:
                        raise AssertionError(
                            f"Discriminator summary mismatch for "
                            f"{family}/{candidate}/{backbone}/{field}: "
                            f"{row[field]} != {value}"
                        )


def validate_prompt_suite() -> int:
    path = ROOT / "data" / "prompts_5000.jsonl"
    if not path.exists():
        return 0
    ids = set()
    with path.open("r", encoding="utf-8") as handle:
        rows = [json.loads(line) for line in handle]
    if len(rows) != 5000:
        raise AssertionError(f"Expected 5,000 prompts, found {len(rows)}")
    for row in rows:
        for key in ("id", "category", "prompt"):
            if key not in row:
                raise AssertionError(f"Prompt row missing {key}")
        ids.add(row["id"])
    if len(ids) != 5000:
        raise AssertionError("Prompt IDs are not unique")
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    expected = "998c2b49d54e3413eb23a95930ff68533de94823a0ad731872e9d90b3c93b2f6"
    if digest != expected:
        raise AssertionError(f"Unexpected prompt-suite SHA-256: {digest}")
    return len(rows)


def scan_secrets() -> None:
    for path in ROOT.rglob("*"):
        if not path.is_file() or path.suffix.lower() in {".png", ".pdf"}:
            continue
        text = path.read_text(encoding="utf-8", errors="ignore")
        for pattern in SECRET_PATTERNS:
            if pattern.search(text):
                raise AssertionError(f"Possible credential in {path.relative_to(ROOT)}")


def main() -> None:
    raw_count = validate_json_files()
    csv_count = validate_csv_files()
    validate_discriminator_summary()
    prompt_count = validate_prompt_suite()
    scan_secrets()
    print(
        f"Validated {raw_count} raw JSON files, {csv_count} summary tables, "
        f"and {prompt_count or 'optional'} prompt records."
    )


if __name__ == "__main__":
    main()
