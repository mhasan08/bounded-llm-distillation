import argparse
import json
from pathlib import Path

'''
python scripts/swap_pairwise_ab.py --input-file data/qwen_pairwise_teacher_vs_lora_5k_test_1000.jsonl --output-file data/qwen_pairwise_teacher_vs_lora_5k_test_1000_swapped.jsonl

'''

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input-file", required=True)
    parser.add_argument("--output-file", required=True)
    args = parser.parse_args()

    Path(args.output_file).parent.mkdir(parents=True, exist_ok=True)

    with open(args.input_file, "r", encoding="utf-8") as fin, \
         open(args.output_file, "w", encoding="utf-8") as fout:
        for line in fin:
            if not line.strip():
                continue
            row = json.loads(line)

            row["response_a"], row["response_b"] = row["response_b"], row["response_a"]

            if row["teacher_position"] == "A":
                row["teacher_position"] = "B"
            elif row["teacher_position"] == "B":
                row["teacher_position"] = "A"
            else:
                raise ValueError(f"Unknown teacher_position: {row['teacher_position']}")

            row["swapped_ab"] = True
            fout.write(json.dumps(row, ensure_ascii=False) + "\n")

    print(f"Wrote swapped file to {args.output_file}")

if __name__ == "__main__":
    main()