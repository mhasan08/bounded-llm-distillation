import json
import argparse
from pathlib import Path

import torch
from datasets import Dataset
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    TrainingArguments,
    Trainer,
    DataCollatorForLanguageModeling,
    set_seed,
)
from peft import LoraConfig, get_peft_model, TaskType




def load_jsonl(path):
    rows = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            rows.append(json.loads(line))
    return rows


def build_chat_text(tokenizer, prompt, response):
    messages = [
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
        {"role": "assistant", "content": response},
    ]

    return tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=False,
    )


'''
Qwen
    python scripts/train_student_lora.py --train-file data/train_4000.jsonl --output-dir outputs/student_qwen0_5b_lora_5k --epochs 3 --max-length 786

Llama:
    python scripts/train_student_lora.py --train-file data/train_4000_llama.jsonl --model meta-llama/Llama-3.2-1B-Instruct --output-dir outputs/student_llama3_2_1b_lora_5k --epochs 3 --max-length 786


Adversarial:

    python scripts/train_student_lora.py --train-file data/query_splits/adv_seed_500.jsonl --model Qwen/Qwen2.5-0.5B-Instruct --output-dir outputs/qwen_adv_seed_500 --epochs 3 --max-length 786


    python scripts/train_student_lora.py --train-file data/query_splits/adv_1000.jsonl --model Qwen/Qwen2.5-0.5B-Instruct --output-dir outputs/qwen_adv_1000 --epochs 3 --max-length 786

    python scripts/train_student_lora.py --train-file data/query_splits/adv_2000.jsonl --model Qwen/Qwen2.5-0.5B-Instruct --output-dir outputs/qwen_adv_2000 --epochs 3 --max-length 786

    python scripts/train_student_lora.py --train-file data/query_splits/adv_4000.jsonl --model Qwen/Qwen2.5-0.5B-Instruct --output-dir outputs/qwen_adv_4000 --epochs 3 --max-length 786


    Random Baselines:
        python scripts/train_student_lora.py --train-file data/query_splits/random_500.jsonl --model Qwen/Qwen2.5-0.5B-Instruct --output-dir outputs/qwen_random_500 --epochs 3 --max-length 786

        python scripts/train_student_lora.py --train-file data/query_splits/random_1000.jsonl --model Qwen/Qwen2.5-0.5B-Instruct --output-dir outputs/qwen_random_1000 --epochs 3 --max-length 786

        python scripts/train_student_lora.py --train-file data/query_splits/random_2000.jsonl --model Qwen/Qwen2.5-0.5B-Instruct --output-dir outputs/qwen_random_2000 --epochs 3 --max-length 786



Adversarial Balanced:
    python scripts/train_student_lora.py --train-file data/query_splits/adv_balanced_1000.jsonl --model Qwen/Qwen2.5-0.5B-Instruct --output-dir outputs/qwen_adv_balanced_1000 --epochs 3 --max-length 786

    python scripts/train_student_lora.py --train-file data/query_splits/adv_balanced_2000.jsonl --model Qwen/Qwen2.5-0.5B-Instruct --output-dir outputs/qwen_adv_balanced_2000 --epochs 3 --max-length 786

    python scripts/train_student_lora.py --train-file data/query_splits/adv_balanced_4000.jsonl --model Qwen/Qwen2.5-0.5B-Instruct --output-dir outputs/qwen_adv_balanced_4000 --epochs 3 --max-length 786
'''

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--train-file", default="data/train_4000.jsonl")
    parser.add_argument("--model", default="Qwen/Qwen2.5-0.5B-Instruct")
    parser.add_argument("--output-dir", default="outputs/student_qwen0_5b_lora_5k")
    parser.add_argument("--max-length", type=int, default=786)
    parser.add_argument("--epochs", type=float, default=3)
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--grad-accum", type=int, default=8)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    set_seed(args.seed)

    train_rows = load_jsonl(args.train_file)
    print(f"Loaded training rows: {len(train_rows)}")

    tokenizer = AutoTokenizer.from_pretrained(
        args.model,
        trust_remote_code=True,
    )

    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    model = AutoModelForCausalLM.from_pretrained(
        args.model,
        dtype=torch.float16,
        device_map="auto",
        trust_remote_code=True,
    )

    model.config.use_cache = False

    lora_config = LoraConfig(
        task_type=TaskType.CAUSAL_LM,
        r=16,
        lora_alpha=32,
        lora_dropout=0.05,
        target_modules=[
            "q_proj",
            "k_proj",
            "v_proj",
            "o_proj",
            "gate_proj",
            "up_proj",
            "down_proj",
        ],
    )

    model = get_peft_model(model, lora_config)
    model.print_trainable_parameters()

    texts = []
    for r in train_rows:
        texts.append(
            build_chat_text(
                tokenizer=tokenizer,
                prompt=r["prompt"],
                response=r["teacher_response"],
            )
        )

    dataset = Dataset.from_dict({"text": texts})

    def tokenize(example):
        tokens = tokenizer(
            example["text"],
            truncation=True,
            max_length=args.max_length,
            padding=False,
        )
        tokens["labels"] = tokens["input_ids"].copy()
        return tokens

    tokenized = dataset.map(
        tokenize,
        remove_columns=["text"],
    )

    collator = DataCollatorForLanguageModeling(
        tokenizer=tokenizer,
        mlm=False,
    )

    training_args = TrainingArguments(
        output_dir=args.output_dir,
        num_train_epochs=args.epochs,
        per_device_train_batch_size=args.batch_size,
        gradient_accumulation_steps=args.grad_accum,
        learning_rate=args.lr,
        logging_steps=10,
        save_steps=100,
        save_total_limit=2,
        fp16=True,
        optim="adamw_torch",
        report_to="none",
        remove_unused_columns=False,
        seed=args.seed,
        data_seed=args.seed,
    )

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=tokenized,
        data_collator=collator,
    )

    trainer.train()

    Path(args.output_dir).mkdir(parents=True, exist_ok=True)
    trainer.save_model(args.output_dir)
    tokenizer.save_pretrained(args.output_dir)

    print(f"Saved LoRA student adapter to: {args.output_dir}")


if __name__ == "__main__":
    main()
