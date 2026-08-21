#!/usr/bin/env python3
import argparse
import json
import random
from pathlib import Path

'''

python scripts/make_pairwise_qwen.py --teacher data/test_1000.jsonl --student data/student_qwen0_5b_lora_5k_test_1000.jsonl --out data/qwen_pairwise_teacher_vs_lora_5k_test_1000.jsonl --candidate qwen_lora_5k

'''


def load_jsonl(path):
    rows = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def write_jsonl(rows, path):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def get_first_existing(row, keys):
    for k in keys:
        if k in row and row[k] is not None:
            return row[k]
    return None


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--teacher", required=True, help="Teacher test outputs JSONL")
    parser.add_argument("--student", required=True, help="LoRA student test outputs JSONL")
    parser.add_argument("--out", required=True, help="Output pairwise JSONL")
    parser.add_argument("--candidate", default="qwen_lora")
    parser.add_argument("--seed", type=int, default=42)

    parser.add_argument(
        "--prompt-keys",
        nargs="+",
        default=["prompt", "x", "instruction", "input"],
        help="Possible prompt field names",
    )
    parser.add_argument(
        "--response-keys",
        nargs="+",
        default=["response", "output", "text", "generated_text", "answer"],
        help="Possible response field names",
    )

    args = parser.parse_args()
    random.seed(args.seed)

    teacher_rows = load_jsonl(args.teacher)
    student_rows = load_jsonl(args.student)

    if len(teacher_rows) != len(student_rows):
        raise ValueError(
            f"Mismatched row counts: teacher={len(teacher_rows)}, student={len(student_rows)}"
        )

    pairwise_rows = []

    for idx, (t_row, s_row) in enumerate(zip(teacher_rows, student_rows)):
        prompt_t = get_first_existing(t_row, args.prompt_keys)
        prompt_s = get_first_existing(s_row, args.prompt_keys)

        if prompt_t is None and prompt_s is None:
            raise ValueError(f"Missing prompt at row {idx}")

        prompt = prompt_t if prompt_t is not None else prompt_s

        # Optional consistency warning.
        if prompt_t is not None and prompt_s is not None and prompt_t != prompt_s:
            print(f"[warning] prompt mismatch at row {idx}; using teacher prompt")

        y_t = get_first_existing(t_row, args.response_keys)
        y_s = get_first_existing(s_row, args.response_keys)

        if y_t is None:
            raise ValueError(f"Missing teacher response at row {idx}")
        if y_s is None:
            raise ValueError(f"Missing student response at row {idx}")

        row_id = get_first_existing(t_row, ["id", "prompt_id", "uid"])
        if row_id is None:
            row_id = idx

        category = get_first_existing(t_row, ["category", "cat", "type"])
        if category is None:
            category = get_first_existing(s_row, ["category", "cat", "type"])
        if category is None:
            category = "unknown"

        if random.random() < 0.5:
            response_a = y_t
            response_b = y_s
            teacher_position = "A"
        else:
            response_a = y_s
            response_b = y_t
            teacher_position = "B"

        pairwise_rows.append(
            {
                "id": row_id,
                "index": idx,
                "category": category,
                "prompt": prompt,
                "response_a": response_a,
                "response_b": response_b,
                "teacher_position": teacher_position,
                "candidate": args.candidate,
            }
        )

    write_jsonl(pairwise_rows, args.out)
    print(f"Wrote {len(pairwise_rows)} pairwise examples to {args.out}")


if __name__ == "__main__":
    main()