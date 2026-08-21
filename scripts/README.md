# Script map

## Core pipeline

1. `generate_prompts_5000.py`
2. `generate_teacher_responses.py`
3. `split_dataset.py`
4. `train_student_lora.py`
5. `generate_base_responses.py`
6. `generate_student_responses.py`

## Evaluation

- `evaluate_base_vs_lora.py`: base-versus-LoRA embedding comparison.
- `evaluate_student_embeddings.py`: per-candidate embedding similarity.
- `evaluate_student_basic.py`: lexical, length, refusal, and formatting metrics.
- `evaluate_discriminator_unified.py`: prompt-response adversary with
  prompt-level train/evaluation splitting.
- `evaluate_discriminator_by_category.py`: within-category discriminator.
- `make_pairwise_qwen.py`, `swap_pairwise_ab.py`, `run_pairwise_judge.py`, and
  `evaluate_symmetric_pairwise.py`: consistency-filtered pairwise adversary.

## Query-budget acquisition

- `make_query_budget_splits.py`
- `select_adversarial_queries.py`
- `select_adversarial_queries_balanced.py`
- `run_generate_all_budget_responses.sh`
- `run_balanced_adv_experiment.sh`
- `evaluate_query_efficiency.py`

## Reporting and validation

- `plot_results_figures.py`
- `summarize_discriminator_results.py`
- `validate_repository.py`

Some small diagnostic scripts are retained because they were used to check
intermediate artifacts. The commands documented in `docs/REPRODUCIBILITY.md`
are the canonical public workflow.
