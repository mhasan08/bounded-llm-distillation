# Bounded Behavioral Indistinguishability for Black-Box LLM Distillation

[![arXiv](https://img.shields.io/badge/arXiv-2605.30448-b31b1b.svg)](https://arxiv.org/abs/2605.30448)
[![Springer](https://img.shields.io/badge/Springer-10.1007%2F978--3--032--44176--8__27-6f9f43.svg)](https://doi.org/10.1007/978-3-032-44176-8_27)
[![Python](https://img.shields.io/badge/Python-3.10%2B-blue.svg)](https://www.python.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

Official code and artifacts for **“Bounded Behavioral Indistinguishability for
Black-Box LLM Distillation”** (MICAI 2026, Oral).

Black-box LLM distillation is usually evaluated as an output-matching problem.
This project asks a stronger question: after distillation, can a bounded
adversary still identify whether an output came from the teacher or the
student? The repository contains the 5,000-prompt behavioral probe suite,
LoRA-distillation pipeline, learned-discriminator evaluations, pairwise
teacher-identification protocol, query-budget experiments, raw result files,
and plotting code used in the paper.

## Paper and presentation

- **Published paper:** [Springer](https://doi.org/10.1007/978-3-032-44176-8_27)
- **Open-access preprint:** [arXiv:2605.30448](https://arxiv.org/abs/2605.30448)
- **MICAI 2026 oral presentation:** [PDF slides](micai-2026/MICAI2026_Presentation.pdf)

## Bounded behavioral indistinguishability

Let `T` be a black-box teacher, `S` a candidate student, `P` the prompt
distribution, and `A(q,t)` an adversary class bounded by query budget `q` and
computation budget `t`. We evaluate the distinguishing advantage

```math
\mathrm{Adv}^{\mathsf{dist}}_{T,S}(\mathcal A)
=\left|\Pr[\mathcal A(x,y)=b]-\frac{1}{2}\right|,
```

where a challenger samples `b`, obtains `y` from `T` when `b=1` and from `S`
when `b=0`, and asks the adversary to predict `b`. The student is
`(epsilon,q,t,A)`-behaviorally indistinguishable under the stated evaluation
regime when the advantage of every evaluated adversary is at most `epsilon`.
This is deliberately a bounded empirical claim, not universal equivalence.

## Experimental setting

| Family | Teacher | Base student | Distillation |
|---|---|---|---|
| Qwen | `Qwen/Qwen2.5-3B-Instruct` | `Qwen/Qwen2.5-0.5B-Instruct` | LoRA, rank 16, alpha 32 |
| Llama | `meta-llama/Llama-3.2-3B-Instruct` | `meta-llama/Llama-3.2-1B-Instruct` | LoRA, rank 16, alpha 32 |

- Behavioral probe suite: 5,000 prompts across 10 categories.
- Split: 4,000 distillation prompts and 1,000 held-out evaluation prompts.
- Training: three epochs, batch size 1, gradient accumulation 8, learning rate
  `2e-4`, and full-chat causal-language-model loss.
- Generation: `max_new_tokens=256`, sampling enabled, temperature `0.2`, and
  top-p `0.9` with the same fixed system message for all models.
- Learned adversaries: DistilBERT and RoBERTa prompt-response classifiers,
  evaluated over seeds 42, 50, and 100 with prompt-level splitting.

## Main results

### Semantic similarity

LoRA improves teacher-candidate embedding similarity for both model families.

| Family | Base | LoRA | Change |
|---|---:|---:|---:|
| Qwen | 0.788 | 0.862 | +0.074 |
| Llama | 0.814 | 0.874 | +0.060 |

![Semantic similarity](assets/figures/fig_semantic_similarity.png)

### Learned prompt-response discriminators

Values are mean ± population standard deviation over three seeds. Empirical
advantage is `|accuracy - 0.5|`; lower is better.

| Family | Candidate | DistilBERT Acc. / AUC | DistilBERT Adv. | RoBERTa Acc. / AUC | RoBERTa Adv. |
|---|---|---:|---:|---:|---:|
| Qwen | Base | 0.778±0.026 / 0.868±0.026 | 0.278 | 0.584±0.119 / 0.656±0.172 | 0.084 |
| Qwen | LoRA | 0.598±0.009 / 0.658±0.022 | 0.098 | 0.553±0.045 / 0.594±0.056 | 0.053 |
| Llama | Base | 0.649±0.022 / 0.702±0.023 | 0.149 | 0.657±0.049 / 0.737±0.063 | 0.157 |
| Llama | LoRA | 0.545±0.004 / 0.566±0.008 | 0.045 | 0.499±0.001 / 0.527±0.028 | 0.001 |

![Learned discriminator advantage](assets/figures/fig_discriminator_advantage.png)

### Pairwise teacher identification

The pairwise adversary is a different-family
`Llama-3.2-3B-Instruct` judge. Results retain only examples for which the judge
makes the same underlying teacher/student choice before and after A/B order
swapping.

| Qwen candidate | Consistency coverage | Pairwise accuracy | Pairwise advantage |
|---|---:|---:|---:|
| Base | 0.644 | 0.658 | 0.158 |
| LoRA | 0.534 | 0.581 | 0.081 |

LoRA reduces the observed pairwise advantage by approximately 49%, while the
remaining nonzero advantage indicates incomplete behavioral imitation.

![Pairwise teacher-identification advantage](assets/figures/fig_pairwise_advantage.png)

### Category-wise residual distinguishability

Within-category discriminator accuracy is close to chance on macro average,
but the pairwise adversary reveals heterogeneous residual artifacts. The
strongest Qwen LoRA pairwise signals remain in style/format, robustness,
domain-technical, and coding prompts.

| Category | Qwen LoRA discriminator acc. | Llama LoRA discriminator acc. |
|---|---:|---:|
| Safety-boundary | 0.583 | 0.500 |
| Robustness perturbation | 0.542 | 0.542 |
| Domain technical | 0.500 | 0.575 |
| Ambiguous | 0.500 | 0.500 |
| Instruction conflict | 0.500 | 0.500 |
| Coding | 0.500 | 0.500 |
| Reasoning | 0.500 | 0.500 |
| Summarization | 0.500 | 0.500 |
| Style/format | 0.479 | 0.500 |
| General QA | 0.450 | 0.450 |
| **Macro average** | **0.505** | **0.507** |

![Category-wise pairwise advantage](assets/figures/fig_category_bar_pairwise.png)

### Query-budget scaling

Disagreement-guided acquisition does not consistently outperform stratified
random selection. Category-balanced disagreement provides a localized
bullet-format gain at 1,000 queries, but the gain does not persist across
budgets or metrics.

| Strategy | Budget | Emb. similarity | Refusal agreement | Length ratio | Bullet match |
|---|---:|---:|---:|---:|---:|
| Random | 500 | 0.8338 | 0.8610 | 1.109 | 0.9130 |
| Random | 1,000 | 0.8451 | 0.8780 | 1.104 | 0.9420 |
| Random | 2,000 | 0.8533 | 0.8640 | 1.073 | 0.9565 |
| Random | 4,000 | 0.8625 | 0.8760 | 1.070 | 0.9565 |
| Global disagreement | 500 | 0.8362 | 0.8690 | 1.139 | 0.9565 |
| Global disagreement | 1,000 | 0.8449 | 0.8580 | 1.124 | 0.9420 |
| Global disagreement | 2,000 | 0.8515 | 0.8700 | 1.081 | 0.9565 |
| Global disagreement | 4,000 | 0.8597 | 0.8700 | 1.087 | 0.9565 |
| Balanced disagreement | 1,000 | 0.8455 | 0.8740 | 1.087 | 0.9710 |
| Balanced disagreement | 2,000 | 0.8511 | 0.8680 | 1.067 | 0.9565 |
| Balanced disagreement | 4,000 | 0.8615 | 0.8790 | 1.074 | 0.9565 |

## Repository structure

```text
.
├── assets/figures/          # Paper figures in PNG and PDF
├── data/
│   ├── prompts_5000.jsonl   # Deterministic behavioral prompt suite
│   └── README.md            # JSONL schemas and generated-file map
├── docs/
│   └── REPRODUCIBILITY.md   # End-to-end commands
├── micai-2026/
│   ├── MICAI2026_Presentation.pdf  # Oral-presentation slides
│   └── README.md             # Presentation and publication links
├── results/
│   ├── raw/                 # Three-seed discriminator and budget JSONs
│   └── summary/             # README-ready CSV tables
└── scripts/                 # Generation, training, evaluation, and plots
```

## Quick start

```bash
git clone https://github.com/mhasan08/bounded-llm-distillation.git
cd bounded-llm-distillation

python -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install -r requirements.txt
```

Llama models require accepting Meta's model terms and authenticating with
Hugging Face. Use `huggingface-cli login` or an `HF_TOKEN` environment
variable; never place a token in source code.

Generate the deterministic prompt suite and run a small teacher smoke test:

```bash
python scripts/generate_prompts_5000.py

python scripts/generate_teacher_responses.py \
  --input data/prompts_5000.jsonl \
  --output data/teacher_qwen_smoke.jsonl \
  --limit 5
```

Train the full Qwen LoRA student after generating and splitting teacher
responses:

```bash
python scripts/split_dataset.py \
  --input data/teacher_qwen2_5_3b_5000.jsonl \
  --train-out data/train_4000.jsonl \
  --test-out data/test_1000.jsonl

python scripts/train_student_lora.py \
  --train-file data/train_4000.jsonl \
  --model Qwen/Qwen2.5-0.5B-Instruct \
  --output-dir outputs/student_qwen0_5b_lora_5k
```

See [the reproducibility guide](docs/REPRODUCIBILITY.md) for the complete Qwen
and Llama workflows, discriminator seeds, pairwise evaluation, and query-budget
experiments.

## Data format

Input prompt records contain at least:

```json
{"id":"p00001","category":"reasoning","prompt":"..."}
```

Teacher-generation files add `teacher_model` and `teacher_response`.
Base-generation files add `base_model` and `base_response`. LoRA-generation
files add `student_base_model`, `student_adapter`, and `student_response`.
Generated responses and model checkpoints are intentionally excluded from Git
because they are reproducible, large, and governed by the upstream model
licenses.

## Validate the artifact

```bash
python -m compileall -q scripts
python scripts/validate_repository.py
python scripts/summarize_discriminator_results.py
```

## Scope

The results are bounded empirical evidence over the stated prompt distribution,
models, decoding settings, budgets, and adversary classes. They do not establish
universal teacher-student indistinguishability. Defense-aware distillation is
left to future work and is not part of this repository.

## Citation

```bibtex
@inproceedings{hasan2026bounded,
  author    = {Hasan, Munawar},
  title     = {Bounded Behavioral Indistinguishability for Black-Box LLM Distillation},
  booktitle = {Advances in Soft Computing},
  series    = {Lecture Notes in Artificial Intelligence},
  volume    = {17149},
  pages     = {451--470},
  publisher = {Springer},
  year      = {2026},
  doi       = {10.1007/978-3-032-44176-8_27},
  url       = {https://doi.org/10.1007/978-3-032-44176-8_27},
  note      = {25th Mexican International Conference on Artificial Intelligence (MICAI 2026)}
}
```

## License

Code in this repository is released under the [MIT License](LICENSE). Model
weights and generated outputs remain subject to their respective upstream
licenses and terms.
