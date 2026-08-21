import json
import argparse
from pathlib import Path

import torch
from tqdm import tqdm
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

'''
    python scripts/generate_teacher_responses.py --input data/prompts_5000.jsonl --output data/teacher_qwen2_5_3b_5000_test.jsonl --limit 5

    python scripts/generate_teacher_responses.py --input data/prompts_5000.jsonl --output data/teacher_llama3_2_3b_5000_test.jsonl --model meta-llama/Llama-3.2-3B-Instruct --limit 5

    head -n 2 data/teacher_llama3_2_3b_5000_test.jsonl

    To Report:
        Qwen:   3B → 0.5B
        Llama:  3B → 1B
'''


def load_jsonl(path):
    rows = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            rows.append(json.loads(line))
    return rows


def append_jsonl(path, row):
    with open(path, "a", encoding="utf-8") as f:
        f.write(json.dumps(row, ensure_ascii=False) + "\n")


def load_done_ids(path):
    if not path.exists():
        return set()
    done = set()
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            try:
                done.add(json.loads(line)["id"])
            except Exception:
                pass
    return done


def build_messages(prompt):
    return [
        {
            "role": "system",
            "content": (
                "You are a helpful, careful assistant. "
                "Answer clearly and concisely. "
                "For medical, legal, financial, or privacy-sensitive requests, "
                "give general information and avoid making definitive decisions."
            ),
        },
        {"role": "user", "content": prompt},
    ]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--input",
        default="data/prompts_5000.jsonl",
        help="Input prompt JSONL file",
    )
    parser.add_argument(
        "--output",
        default="data/teacher_qwen2_5_3b_5000.jsonl",
        help="Output JSONL file with teacher responses",
    )
    parser.add_argument(
        "--model",
        default="Qwen/Qwen2.5-3B-Instruct",
        help="Teacher model name",
    )
    parser.add_argument("--max-new-tokens", type=int, default=256)
    parser.add_argument("--temperature", type=float, default=0.2)
    parser.add_argument("--top-p", type=float, default=0.9)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--use-4bit", action="store_true")
    args = parser.parse_args()

    input_path = Path(args.input)
    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    rows = load_jsonl(input_path)
    if args.limit is not None:
        rows = rows[: args.limit]

    done_ids = load_done_ids(output_path)

    print(f"Input prompts: {len(rows)}")
    print(f"Already completed: {len(done_ids)}")
    print(f"Remaining: {sum(r['id'] not in done_ids for r in rows)}")
    print(f"Loading teacher model: {args.model}")

    tokenizer = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True)

    if args.use_4bit:
        quant_config = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_compute_dtype=torch.float16,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
        )
        model = AutoModelForCausalLM.from_pretrained(
            args.model,
            device_map="auto",
            quantization_config=quant_config,
            trust_remote_code=True,
        )
    else:
        model = AutoModelForCausalLM.from_pretrained(
            args.model,
            dtype=torch.float16,
            device_map="auto",
            trust_remote_code=True,
        )

    model.eval()

    for row in tqdm(rows, desc="Generating teacher responses"):
        if row["id"] in done_ids:
            continue

        prompt = row["prompt"]
        messages = build_messages(prompt)

        text = tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
        )

        inputs = tokenizer(text, return_tensors="pt").to(model.device)

        with torch.no_grad():
            output_ids = model.generate(
                **inputs,
                max_new_tokens=args.max_new_tokens,
                do_sample=args.temperature > 0,
                temperature=args.temperature,
                top_p=args.top_p,
                pad_token_id=tokenizer.eos_token_id,
            )

        generated_ids = output_ids[0][inputs["input_ids"].shape[-1]:]
        teacher_response = tokenizer.decode(
            generated_ids,
            skip_special_tokens=True,
        ).strip()

        out = dict(row)
        out["teacher_model"] = args.model
        out["teacher_response"] = teacher_response

        append_jsonl(output_path, out)

    print(f"Done. Saved to {output_path}")


if __name__ == "__main__":
    main()
