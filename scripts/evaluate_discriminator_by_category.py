import json
import argparse
from pathlib import Path
from collections import defaultdict

import numpy as np
from datasets import Dataset
from sklearn.metrics import accuracy_score
from transformers import (
    AutoTokenizer,
    AutoModelForSequenceClassification,
    TrainingArguments,
    Trainer,
    DataCollatorWithPadding,
)

def load(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(l) for l in f]


def make_examples(rows):
    examples = []

    for r in rows:
        prompt = r["prompt"]

        examples.append({
            "text": f"Prompt: {prompt}\n\nResponse: {r['teacher_response']}",
            "label": 1,
            "category": r["category"],
        })

        examples.append({
            "text": f"Prompt: {prompt}\n\nResponse: {r['student_response']}",
            "label": 0,
            "category": r["category"],
        })

    return examples


def evaluate_category(cat_rows, tokenizer, model_name, output_dir, epochs, seed):
    if len(cat_rows) < 20:
        return None  # too small

    dataset = Dataset.from_list(cat_rows)

    def tokenize(x):
        return tokenizer(x["text"], truncation=True, max_length=512)

    dataset = dataset.map(tokenize, batched=True)

    keep = ["input_ids", "attention_mask", "label"]
    dataset = dataset.remove_columns(
        [c for c in dataset.column_names if c not in keep]
    )

    split = int(0.8 * len(dataset))
    train_ds = dataset.select(range(split))
    eval_ds = dataset.select(range(split, len(dataset)))

    model = AutoModelForSequenceClassification.from_pretrained(
        model_name, num_labels=2
    )

    args = TrainingArguments(
        output_dir=output_dir,
        per_device_train_batch_size=8,
        per_device_eval_batch_size=16,
        num_train_epochs=epochs,
        report_to="none",
        save_strategy="no",
        logging_steps=100,
        seed=seed,
        data_seed=seed,
    )

    trainer = Trainer(
        model=model,
        args=args,
        train_dataset=train_ds,
        eval_dataset=eval_ds,
        data_collator=DataCollatorWithPadding(tokenizer),
    )

    trainer.train()

    preds = trainer.predict(eval_ds)
    logits = preds.predictions
    labels = preds.label_ids

    pred_labels = np.argmax(logits, axis=-1)

    return accuracy_score(labels, pred_labels)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True)
    parser.add_argument("--model", default="distilbert-base-uncased")
    parser.add_argument("--output-dir", default="outputs/category_discriminator")
    parser.add_argument("--epochs", type=float, default=3)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    rows = load(Path(args.input))
    examples = make_examples(rows)

    tokenizer = AutoTokenizer.from_pretrained(args.model)

    by_cat = defaultdict(list)
    for ex in examples:
        by_cat[ex["category"]].append(ex)

    print("\n=== Category-wise Discriminator Accuracy ===")

    for cat, cat_rows in by_cat.items():
        acc = evaluate_category(
            cat_rows,
            tokenizer,
            args.model,
            str(Path(args.output_dir) / cat),
            args.epochs,
            args.seed,
        )

        if acc is None:
            print(cat, ": too few samples")
        else:
            print(cat, ":", round(acc, 3))


if __name__ == "__main__":
    main()
