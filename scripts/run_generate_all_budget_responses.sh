#!/usr/bin/env bash
set -euo pipefail

BASE_MODEL="Qwen/Qwen2.5-0.5B-Instruct"
TEST_FILE="data/test_1000.jsonl"

for kind in random adv; do
  for budget in 500 1000 2000 4000; do
    ADAPTER="outputs/qwen_${kind}_${budget}"
    OUTPUT="data/student_qwen_${kind}_${budget}_test_1000.jsonl"

    echo "=================================================="
    echo "Generating responses"
    echo "Kind:    ${kind}"
    echo "Budget:  ${budget}"
    echo "Adapter: ${ADAPTER}"
    echo "Output:  ${OUTPUT}"
    echo "=================================================="

    python scripts/generate_student_responses.py \
      --test-file "${TEST_FILE}" \
      --base-model "${BASE_MODEL}" \
      --adapter "${ADAPTER}" \
      --output "${OUTPUT}"
  done
done

echo "All budget response generations completed."