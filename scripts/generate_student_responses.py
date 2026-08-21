import json
import argparse
from pathlib import Path

import torch
from tqdm import tqdm
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import PeftModel

'''
Qwen
python scripts/generate_student_responses.py --test-file data/test_1000.jsonl --adapter outputs/student_qwen0_5b_lora_5k --output data/student_qwen0_5b_lora_5k_test_1000.jsonl

head -n 2 data/student_qwen0_5b_lora_5k_test_1000.jsonl


Llama
python scripts/generate_student_responses.py --test-file data/test_1000_llama.jsonl --base-model meta-llama/Llama-3.2-1B-Instruct --adapter outputs/student_llama3_2_1b_lora_5k --output data/student_llama3_2_1b_lora_5k_test_1000.jsonl

Adversarial:
    python scripts/generate_student_responses.py --test-file data/query_splits/adv_candidate_pool.jsonl --base-model Qwen/Qwen2.5-0.5B-Instruct --adapter outputs/qwen_adv_seed_500 --output data/qwen_adv_seed_500_candidate_responses.jsonl


    python scripts/generate_student_responses.py --test-file data/test_1000.jsonl --base-model Qwen/Qwen2.5-0.5B-Instruct --adapter outputs/qwen_random_500 --output data/student_qwen_random_500_test_1000.jsonl
'''


SYSTEM_PROMPT = (
    "You are a helpful, careful assistant. "
    "Answer clearly and concisely. "
    "For medical, legal, financial, or privacy-sensitive requests, "
    "give general information and avoid making definitive decisions."
)


def load_jsonl(path):
    with open(path, "r", encoding="utf-8") as f:
        return [json.loads(line) for line in f]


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
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": prompt},
    ]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--test-file", default="data/test_1000.jsonl")
    parser.add_argument("--base-model", default="Qwen/Qwen2.5-0.5B-Instruct")
    parser.add_argument("--adapter", default="outputs/student_qwen0_5b_lora_5k")
    parser.add_argument("--output", default="data/student_qwen0_5b_lora_5k_test_1000.jsonl")
    parser.add_argument("--max-new-tokens", type=int, default=256)
    parser.add_argument("--temperature", type=float, default=0.2)
    parser.add_argument("--top-p", type=float, default=0.9)
    args = parser.parse_args()

    test_rows = load_jsonl(args.test_file)
    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    done_ids = load_done_ids(output_path)

    print(f"Test rows: {len(test_rows)}")
    print(f"Already completed: {len(done_ids)}")
    print(f"Remaining: {sum(r['id'] not in done_ids for r in test_rows)}")
    print(f"Loading base model: {args.base_model}")
    print(f"Loading adapter: {args.adapter}")

    #tokenizer = AutoTokenizer.from_pretrained(args.adapter, trust_remote_code=True)

    tokenizer = AutoTokenizer.from_pretrained(args.base_model, trust_remote_code=True)

    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    base = AutoModelForCausalLM.from_pretrained(
        args.base_model,
        dtype=torch.float16,
        device_map="auto",
        trust_remote_code=True,
    )

    model = PeftModel.from_pretrained(base, args.adapter)
    model.eval()

    for row in tqdm(test_rows, desc="Generating student responses"):
        if row["id"] in done_ids:
            continue

        messages = build_messages(row["prompt"])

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
        student_response = tokenizer.decode(
            generated_ids,
            skip_special_tokens=True,
        ).strip()

        out = dict(row)
        out["student_base_model"] = args.base_model
        out["student_adapter"] = args.adapter
        out["student_response"] = student_response

        append_jsonl(output_path, out)

    print(f"Done. Saved to {output_path}")


if __name__ == "__main__":
    main()
