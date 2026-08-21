"""Pre-download the Hugging Face models used in the experiments.

Authenticate with ``huggingface-cli login`` or set ``HF_TOKEN`` in the
environment.
"""

import argparse

from transformers import AutoModelForCausalLM, AutoTokenizer


DEFAULT_MODELS = [
    "Qwen/Qwen2.5-3B-Instruct",
    "Qwen/Qwen2.5-0.5B-Instruct",
    "meta-llama/Llama-3.2-3B-Instruct",
    "meta-llama/Llama-3.2-1B-Instruct",
]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("models", nargs="*", default=DEFAULT_MODELS)
    args = parser.parse_args()

    for model_name in args.models:
        print(f"Caching: {model_name}")
        AutoTokenizer.from_pretrained(model_name)
        AutoModelForCausalLM.from_pretrained(model_name, device_map="cpu")

    print("Model cache is ready.")


if __name__ == "__main__":
    main()
