# Reproducibility guide

Run all commands from the repository root. The experiments assume CUDA-capable
hardware for practical runtimes. Llama models require access approval on
Hugging Face.

## 1. Environment

```bash
python -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install -r requirements.txt
huggingface-cli login
```

## 2. Prompt suite

```bash
python scripts/generate_prompts_5000.py
python scripts/test_generated_prompts.py
```

## 3. Qwen experiment

Generate teacher responses and create the category-stratified split:

```bash
python scripts/generate_teacher_responses.py \
  --input data/prompts_5000.jsonl \
  --output data/teacher_qwen2_5_3b_5000.jsonl \
  --model Qwen/Qwen2.5-3B-Instruct

python scripts/split_dataset.py \
  --input data/teacher_qwen2_5_3b_5000.jsonl \
  --train-out data/train_4000.jsonl \
  --test-out data/test_1000.jsonl \
  --seed 42
```

Train the student adapter:

```bash
python scripts/train_student_lora.py \
  --train-file data/train_4000.jsonl \
  --model Qwen/Qwen2.5-0.5B-Instruct \
  --output-dir outputs/student_qwen0_5b_lora_5k \
  --epochs 3 \
  --max-length 786 \
  --batch-size 1 \
  --grad-accum 8 \
  --lr 2e-4 \
  --seed 42
```

Generate base and LoRA responses on the same held-out prompts:

```bash
python scripts/generate_base_responses.py \
  --test-file data/test_1000.jsonl \
  --model Qwen/Qwen2.5-0.5B-Instruct \
  --output data/base_qwen0_5b_test_1000.jsonl

python scripts/generate_student_responses.py \
  --test-file data/test_1000.jsonl \
  --base-model Qwen/Qwen2.5-0.5B-Instruct \
  --adapter outputs/student_qwen0_5b_lora_5k \
  --output data/student_qwen0_5b_lora_5k_test_1000.jsonl
```

## 4. Llama experiment

```bash
python scripts/generate_teacher_responses.py \
  --input data/prompts_5000.jsonl \
  --output data/teacher_llama3_2_3b_5000.jsonl \
  --model meta-llama/Llama-3.2-3B-Instruct

python scripts/split_dataset.py \
  --input data/teacher_llama3_2_3b_5000.jsonl \
  --train-out data/train_4000_llama.jsonl \
  --test-out data/test_1000_llama.jsonl \
  --seed 42

python scripts/train_student_lora.py \
  --train-file data/train_4000_llama.jsonl \
  --model meta-llama/Llama-3.2-1B-Instruct \
  --output-dir outputs/student_llama3_2_1b_lora_5k \
  --epochs 3 --max-length 786 --batch-size 1 --grad-accum 8 --lr 2e-4

python scripts/generate_base_responses.py \
  --test-file data/test_1000_llama.jsonl \
  --model meta-llama/Llama-3.2-1B-Instruct \
  --output data/base_llama3_2_1b_test_1000.jsonl

python scripts/generate_student_responses.py \
  --test-file data/test_1000_llama.jsonl \
  --base-model meta-llama/Llama-3.2-1B-Instruct \
  --adapter outputs/student_llama3_2_1b_lora_5k \
  --output data/student_llama3_2_1b_lora_5k_test_1000.jsonl
```

## 5. Similarity and policy-level metrics

Example for Qwen LoRA:

```bash
python scripts/evaluate_student_embeddings.py \
  --input data/student_qwen0_5b_lora_5k_test_1000.jsonl \
  --response-key student_response \
  --output data/eval_embedding_similarity_qwen_lora.jsonl

python scripts/evaluate_student_basic.py \
  --input data/student_qwen0_5b_lora_5k_test_1000.jsonl \
  --response-key student_response
```

## 6. Learned discriminators

The paper uses seeds 42, 50, and 100. The same command form applies to all
Qwen/Llama base/LoRA files and both discriminator backbones.

```bash
for seed in 42 50 100; do
  python scripts/evaluate_discriminator_unified.py \
    --input data/student_qwen0_5b_lora_5k_test_1000.jsonl \
    --response-key student_response \
    --disc-model distilbert-base-uncased \
    --seed "$seed" \
    --save-json "results/disc_qwen_lora_distilbert_${seed}.json"
done
```

Each prompt's teacher/candidate pair is assigned wholly to either training or
evaluation, preventing prompt leakage between the two discriminator splits.

## 7. Pairwise teacher identification

Prepare randomized A/B files, create the swapped control, and judge both:

```bash
python scripts/make_pairwise_qwen.py \
  --teacher data/test_1000.jsonl \
  --student data/student_qwen0_5b_lora_5k_test_1000.jsonl \
  --out data/qwen_pairwise_teacher_vs_lora_5k_test_1000.jsonl \
  --candidate qwen_lora_5k \
  --seed 42

python scripts/swap_pairwise_ab.py \
  --input-file data/qwen_pairwise_teacher_vs_lora_5k_test_1000.jsonl \
  --output-file data/qwen_pairwise_teacher_vs_lora_5k_test_1000_swapped.jsonl

python scripts/run_pairwise_judge.py \
  --input-file data/qwen_pairwise_teacher_vs_lora_5k_test_1000.jsonl \
  --output-file data/qwen_pairwise_lora_judged.jsonl \
  --judge-model meta-llama/Llama-3.2-3B-Instruct

python scripts/run_pairwise_judge.py \
  --input-file data/qwen_pairwise_teacher_vs_lora_5k_test_1000_swapped.jsonl \
  --output-file data/qwen_pairwise_lora_judged_swapped.jsonl \
  --judge-model meta-llama/Llama-3.2-3B-Instruct

python scripts/evaluate_symmetric_pairwise.py \
  --orig data/qwen_pairwise_lora_judged.jsonl \
  --swap data/qwen_pairwise_lora_judged_swapped.jsonl
```

Repeat with the base response file to obtain the base comparison.

## 8. Query-budget experiment

```bash
python scripts/make_query_budget_splits.py \
  --train-file data/train_4000.jsonl \
  --out-dir data/query_splits \
  --seed 42
```

The remaining acquisition workflow is implemented by
`select_adversarial_queries.py`, `select_adversarial_queries_balanced.py`,
`run_generate_all_budget_responses.sh`, and
`run_balanced_adv_experiment.sh`. Evaluate all generated candidates with:

```bash
python scripts/evaluate_query_efficiency.py
```

## 9. Aggregate and plot

```bash
python scripts/summarize_discriminator_results.py
python scripts/plot_results_figures.py
python scripts/validate_repository.py
```
