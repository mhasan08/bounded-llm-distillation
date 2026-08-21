import json
import random
import argparse
from pathlib import Path
from collections import Counter

import numpy as np
from datasets import Dataset
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score
from transformers import (
    AutoTokenizer,
    AutoModelForSequenceClassification,
    TrainingArguments,
    Trainer,
    DataCollatorWithPadding,
    set_seed as hf_set_seed,
)

'''
Qwen LoRA with DistilBERT:
    python scripts/evaluate_discriminator_unified.py --input data/student_qwen0_5b_lora_5k_test_1000.jsonl --response-key student_response --disc-model distilbert-base-uncased --save-json results/disc_qwen_lora_distilbert.json

Qwen Base with DistilBERT:
    python scripts/evaluate_discriminator_unified.py --input data/base_qwen0_5b_test_1000.jsonl --response-key base_response --disc-model distilbert-base-uncased --save-json results/disc_qwen_base_distilbert.json

Llama LoRA:
    python scripts/evaluate_discriminator_unified.py --input data/student_llama3_2_1b_lora_5k_test_1000.jsonl --response-key student_response --disc-model distilbert-base-uncased --save-json results/disc_llama_lora_distilbert.json

Llama Base:
    python scripts/evaluate_discriminator_unified.py --input data/base_llama3_2_1b_test_1000.jsonl --response-key base_response --disc-model distilbert-base-uncased --save-json results/disc_llama_base_distilbert.json


Repeat with stronger discriminators >>>>>>>

RoBERTa:
    python scripts/evaluate_discriminator_unified.py --input data/student_qwen0_5b_lora_5k_test_1000.jsonl --response-key student_response --disc-model roberta-base --save-json results/disc_qwen_lora_roberta.json

    python scripts/evaluate_discriminator_unified.py --input data/base_qwen0_5b_test_1000.jsonl --response-key base_response --disc-model roberta-base --save-json results/disc_qwen_base_roberta.json


    python scripts/evaluate_discriminator_unified.py --input data/student_llama3_2_1b_lora_5k_test_1000.jsonl --response-key student_response --disc-model roberta-base --save-json results/disc_llama_lora_roberta.json

    python scripts/evaluate_discriminator_unified.py --input data/base_llama3_2_1b_test_1000.jsonl --response-key base_response --disc-model roberta-base --save-json results/disc_llama_base_roberta.json

requires tiktoken
DeBERTa:
    python scripts/evaluate_discriminator_unified.py --input data/student_qwen0_5b_lora_5k_test_1000.jsonl --response-key student_response --disc-model microsoft/deberta-v3-base --save-json results/disc_qwen_lora_deberta.json


'''


#SEED = 42

#SEED = 50

SEED = 100


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    hf_set_seed(seed)


def load_jsonl(path):
    with open(path, "r", encoding="utf-8") as f:
        return [json.loads(line) for line in f]


def softmax(x):
    x = x - np.max(x, axis=1, keepdims=True)
    e = np.exp(x)
    return e / e.sum(axis=1, keepdims=True)


def format_text(prompt, response, view):
    if view == "prompt-only":
        return f"Prompt: {prompt}"
    if view == "response-only":
        return f"Response: {response}"
    return f"Prompt: {prompt}\n\nResponse: {response}"


def build_examples(rows, response_key, view):
    grouped = {}

    for r in rows:
        pid = r["id"]

        if response_key not in r:
            raise KeyError(
                f"Missing response key '{response_key}' in row {pid}. "
                f"Available keys: {list(r.keys())}"
            )

        teacher_text = format_text(r["prompt"], r["teacher_response"], view)
        candidate_text = format_text(r["prompt"], r[response_key], view)

        grouped[pid] = [
            {
                "text": teacher_text,
                "label": 1,
                "id": pid,
                "category": r.get("category", "unknown"),
            },
            {
                "text": candidate_text,
                "label": 0,
                "id": pid,
                "category": r.get("category", "unknown"),
            },
        ]

    return grouped


def split_prompt_level(grouped, train_ratio=0.8):
    ids = list(grouped.keys())
    random.shuffle(ids)

    split_idx = int(len(ids) * train_ratio)
    train_ids = set(ids[:split_idx])
    eval_ids = set(ids[split_idx:])

    train_examples = []
    eval_examples = []

    for pid, pair in grouped.items():
        if pid in train_ids:
            train_examples.extend(pair)
        else:
            eval_examples.extend(pair)

    return train_examples, eval_examples


def compute_metrics(eval_pred):
    logits, labels = eval_pred
    probs = softmax(logits)[:, 1]
    preds = np.argmax(logits, axis=-1)

    return {
        "accuracy": accuracy_score(labels, preds),
        "f1": f1_score(labels, preds),
        "auc": roc_auc_score(labels, probs),
    }


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--input",
        required=True,
        help="JSONL file containing prompt, teacher_response, and candidate response.",
    )
    parser.add_argument(
        "--response-key",
        required=True,
        choices=["student_response", "base_response"],
        help="Which response field to compare against teacher_response.",
    )
    parser.add_argument(
        "--disc-model",
        default="distilbert-base-uncased",
        help="Discriminator backbone, e.g. distilbert-base-uncased, roberta-base, microsoft/deberta-v3-base.",
    )
    parser.add_argument(
        "--view",
        choices=["prompt-only", "response-only", "prompt-response"],
        default="prompt-response",
        help="Observable input supplied to the discriminator.",
    )
    parser.add_argument(
        "--output-dir",
        default=None,
        help="Output directory for discriminator checkpoints.",
    )
    parser.add_argument(
        "--max-length",
        type=int,
        default=512,
    )
    parser.add_argument(
        "--epochs",
        type=float,
        default=5,
    )
    parser.add_argument(
        "--train-ratio",
        type=float,
        default=0.8,
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=8,
    )
    parser.add_argument(
        "--eval-batch-size",
        type=int,
        default=16,
    )
    parser.add_argument(
        "--lr",
        type=float,
        default=2e-5,
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=SEED,
    )
    parser.add_argument(
        "--save-json",
        default=None,
        help="Optional JSON file to save metrics.",
    )

    args = parser.parse_args()
    set_seed(args.seed)

    input_path = Path(args.input)
    rows = load_jsonl(input_path)

    grouped = build_examples(rows, args.response_key, args.view)
    train_examples, eval_examples = split_prompt_level(
        grouped,
        train_ratio=args.train_ratio,
    )

    print("Input:", input_path)
    print("Response key:", args.response_key)
    print("View:", args.view)
    print("Discriminator:", args.disc_model)
    print("Prompts:", len(grouped))
    print("Train examples:", len(train_examples))
    print("Eval examples:", len(eval_examples))
    print("Train labels:", Counter(e["label"] for e in train_examples))
    print("Eval labels:", Counter(e["label"] for e in eval_examples))

    output_dir = args.output_dir
    if output_dir is None:
        safe_model = args.disc_model.replace("/", "_")
        safe_input = input_path.stem
        output_dir = f"outputs/disc_{safe_model}_{safe_input}_{args.response_key}"

    tokenizer = AutoTokenizer.from_pretrained(args.disc_model)

    train_ds = Dataset.from_list(train_examples)
    eval_ds = Dataset.from_list(eval_examples)

    def tokenize(batch):
        return tokenizer(
            batch["text"],
            truncation=True,
            max_length=args.max_length,
        )

    train_ds = train_ds.map(tokenize, batched=True)
    eval_ds = eval_ds.map(tokenize, batched=True)

    keep_cols = ["input_ids", "attention_mask", "label"]
    train_ds = train_ds.remove_columns(
        [c for c in train_ds.column_names if c not in keep_cols]
    )
    eval_ds = eval_ds.remove_columns(
        [c for c in eval_ds.column_names if c not in keep_cols]
    )

    model = AutoModelForSequenceClassification.from_pretrained(
        args.disc_model,
        num_labels=2,
    )

    training_args = TrainingArguments(
        output_dir=output_dir,
        eval_strategy="epoch",
        save_strategy="no",
        learning_rate=args.lr,
        per_device_train_batch_size=args.batch_size,
        per_device_eval_batch_size=args.eval_batch_size,
        num_train_epochs=args.epochs,
        weight_decay=0.01,
        logging_steps=10,
        report_to="none",
        seed=args.seed,
        data_seed=args.seed,
    )

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_ds,
        eval_dataset=eval_ds,
        data_collator=DataCollatorWithPadding(tokenizer),
        compute_metrics=compute_metrics,
    )

    trainer.train()
    metrics = trainer.evaluate()

    print("\n=== Unified Discriminator Results ===")
    print("Input:", input_path)
    print("Response key:", args.response_key)
    print("Discriminator:", args.disc_model)

    clean_metrics = {}
    for k, v in metrics.items():
        if isinstance(v, (float, int, np.floating)):
            clean_metrics[k] = float(v)
            print(k, ":", v)

    result = {
        "input": str(input_path),
        "response_key": args.response_key,
        "view": args.view,
        "disc_model": args.disc_model,
        "num_prompts": len(grouped),
        "train_examples": len(train_examples),
        "eval_examples": len(eval_examples),
        "metrics": clean_metrics,
    }

    if args.save_json:
        out = Path(args.save_json)
        out.parent.mkdir(parents=True, exist_ok=True)
        with out.open("w", encoding="utf-8") as f:
            json.dump(result, f, indent=2)
        print(f"\nSaved metrics to {out}")


if __name__ == "__main__":
    main()
