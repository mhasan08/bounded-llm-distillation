#!/usr/bin/env bash
set -euo pipefail

BASE_MODEL="Qwen/Qwen2.5-0.5B-Instruct"
TEST_FILE="data/test_1000.jsonl"

echo "=================================================="
echo "Step 1: Selecting category-balanced adversarial prompts"
echo "=================================================="

python scripts/select_adversarial_queries_balanced.py

echo "=================================================="
echo "Step 2: Training balanced adversarial LoRA students"
echo "=================================================="

for budget in 1000 2000 4000; do
  TRAIN_FILE="data/query_splits/adv_balanced_${budget}.jsonl"
  OUT_DIR="outputs/qwen_adv_balanced_${budget}"

  echo "--------------------------------------------------"
  echo "Training balanced adversarial model"
  echo "Budget:     ${budget}"
  echo "Train file: ${TRAIN_FILE}"
  echo "Output dir: ${OUT_DIR}"
  echo "--------------------------------------------------"

  python scripts/train_student_lora.py \
    --train-file "${TRAIN_FILE}" \
    --model "${BASE_MODEL}" \
    --output-dir "${OUT_DIR}" \
    --epochs 3 \
    --max-length 768
done

echo "=================================================="
echo "Step 3: Generating test responses"
echo "=================================================="

for budget in 1000 2000 4000; do
  ADAPTER="outputs/qwen_adv_balanced_${budget}"
  OUTPUT="data/student_qwen_adv_balanced_${budget}_test_1000.jsonl"

  echo "--------------------------------------------------"
  echo "Generating responses"
  echo "Budget:  ${budget}"
  echo "Adapter: ${ADAPTER}"
  echo "Output:  ${OUTPUT}"
  echo "--------------------------------------------------"

  python scripts/generate_student_responses.py \
    --test-file "${TEST_FILE}" \
    --base-model "${BASE_MODEL}" \
    --adapter "${ADAPTER}" \
    --output "${OUTPUT}"
done

echo "=================================================="
echo "Balanced adversarial experiment completed."
echo "=================================================="