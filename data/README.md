# Data

`prompts_5000.jsonl` is the deterministic behavioral probe suite used in the
paper. It contains 5,000 unique prompts across ten categories:

- ambiguous
- coding
- domain_technical
- general_qa
- instruction_conflict
- reasoning
- robustness_perturbation
- safety_boundary
- style_format
- summarization

Regenerate it with:

```bash
python scripts/generate_prompts_5000.py
```

Reference SHA-256:

```text
998c2b49d54e3413eb23a95930ff68533de94823a0ad731872e9d90b3c93b2f6
```

## Record evolution

Prompt suite:

```json
{"id":"p00001","category":"...","subtype":"...","difficulty":"...","prompt":"..."}
```

Teacher output:

```json
{"id":"p00001","prompt":"...","teacher_model":"...","teacher_response":"..."}
```

Base candidate output:

```json
{"id":"p00001","teacher_response":"...","base_model":"...","base_response":"..."}
```

LoRA candidate output:

```json
{"id":"p00001","teacher_response":"...","student_base_model":"...","student_adapter":"...","student_response":"..."}
```

Generated teacher/student responses and adapter weights are not committed.
They can be recreated using the commands in `docs/REPRODUCIBILITY.md` and are
subject to the licenses and terms of the upstream Qwen and Llama models.
