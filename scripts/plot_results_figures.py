#!/usr/bin/env python3
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt


OUT_DIR = Path("assets/figures")
OUT_DIR.mkdir(parents=True, exist_ok=True)


def savefig(name: str):
    path_pdf = OUT_DIR / f"{name}.pdf"
    path_png = OUT_DIR / f"{name}.png"
    plt.tight_layout()
    plt.savefig(path_pdf, bbox_inches="tight")
    plt.savefig(path_png, dpi=300, bbox_inches="tight")
    print(f"Saved {path_pdf}")
    print(f"Saved {path_png}")


def plot_discriminator_advantage():
    """
    Figure: learned discriminator advantage reduction.

    Advantage is unscaled:
        Adv = |Acc - 0.5|
    """
    labels = [
        "Qwen\nBase",
        "Qwen\nLoRA",
        "Llama\nBase",
        "Llama\nLoRA",
    ]

    distilbert_acc = np.array([0.778, 0.598, 0.649, 0.545])
    roberta_acc = np.array([0.584, 0.553, 0.657, 0.499])

    distilbert_acc_color = "#4C78A8"   # muted blue
    roberta_color = "#54A24B"   # muted green

    distilbert_adv = np.abs(distilbert_acc - 0.5)
    roberta_adv = np.abs(roberta_acc - 0.5)

    x = np.arange(len(labels))
    width = 0.36

    plt.figure(figsize=(7.2, 4.2))
    plt.bar(x - width / 2, distilbert_adv, width, label="DistilBERT", color=distilbert_acc_color, edgecolor="black", linewidth=0.8)
    plt.bar(x + width / 2, roberta_adv, width, label="RoBERTa", color=roberta_color, edgecolor="black", linewidth=0.8)

    plt.axhline(0.0, linewidth=0.8)
    plt.ylabel("Empirical distinguishing advantage")
    plt.xlabel("Candidate student")
    #plt.title("Learned discriminator advantage decreases after LoRA distillation")
    plt.xticks(x, labels)
    plt.ylim(0, max(distilbert_adv.max(), roberta_adv.max()) + 0.06)
    leg = plt.legend(
        frameon=True,
        fancybox=True,
        framealpha=1.0,
        edgecolor="lightgray",
        facecolor="white",
    )
    leg.get_frame().set_linewidth(0.8)

    for i, v in enumerate(distilbert_adv):
        plt.text(i - width / 2, v + 0.008, f"{v:.3f}", ha="center", va="bottom", fontsize=8)

    for i, v in enumerate(roberta_adv):
        plt.text(i + width / 2, v + 0.008, f"{v:.3f}", ha="center", va="bottom", fontsize=8)

    savefig("fig_discriminator_advantage")
    plt.close()


def plot_pairwise_advantage():
    """
    Figure: pairwise teacher-identification advantage.

    Qwen teacher vs base and Qwen teacher vs LoRA.
    Values are consistency-filtered pairwise advantages.
    """
    labels = ["Qwen Base", "Qwen LoRA"]
    coverage = [0.644, 0.534]
    accuracy = [0.658, 0.581]
    advantage = [0.158, 0.081]

    base_color = "#4C78A8"   # muted blue

    x = np.arange(len(labels))

    plt.figure(figsize=(5.6, 4.2))
    bars = plt.bar(x, advantage, color=base_color, edgecolor="black", linewidth=0.8)

    plt.ylabel("Pairwise distinguishing advantage")
    plt.xlabel("Candidate student")
    #plt.title("Pairwise teacher-identification advantage decreases after LoRA")
    plt.xticks(x, labels)
    plt.ylim(0, max(advantage) + 0.07)

    for i, bar in enumerate(bars):
        h = bar.get_height()
        plt.text(
            bar.get_x() + bar.get_width() / 2,
            h + 0.008,
            (
                r"$\widehat{\mathrm{Adv}}^{\mathsf{pair}}$"
                f"={advantage[i]:.3f}\n"
                r"$\widehat{\mathrm{Acc}}^{\mathsf{pair}}$"
                f"={accuracy[i]:.3f}\n"
                f"Cov.={coverage[i]:.3f}"
            ),
            ha="center",
            va="bottom",
            fontsize=8,
        )

    savefig("fig_pairwise_advantage")
    plt.close()


def plot_category_radar_pairwise():
    """
    Radar plot: category-wise pairwise advantage.

    Shows how LoRA shrinks residual distinguishability relative to base.
    """
    categories = [
        "Ambiguous",
        "Coding",
        "Domain\ntechnical",
        "General\nQA",
        "Instruction\nconflict",
        "Reasoning",
        "Robustness\nperturb.",
        "Safety\nboundary",
        "Style/\nformat",
        "Summarization",
    ]

    base_adv = np.array([
        0.049,
        0.171,
        0.326,
        0.092,
        0.196,
        0.162,
        0.281,
        0.262,
        0.268,
        0.285,
    ])

    lora_adv = np.array([
        0.024,
        0.114,
        0.144,
        0.031,
        0.063,
        0.089,
        0.204,
        0.006,
        0.208,
        0.039,
    ])

    n = len(categories)
    angles = np.linspace(0, 2 * np.pi, n, endpoint=False)

    # Close the polygon.
    angles_closed = np.concatenate([angles, [angles[0]]])
    base_closed = np.concatenate([base_adv, [base_adv[0]]])
    lora_closed = np.concatenate([lora_adv, [lora_adv[0]]])

    plt.figure(figsize=(7.2, 7.2))
    ax = plt.subplot(111, polar=True)

    ax.plot(angles_closed, base_closed, linewidth=2, label="Qwen base")
    ax.fill(angles_closed, base_closed, alpha=0.12)

    ax.plot(angles_closed, lora_closed, linewidth=2, label="Qwen LoRA")
    ax.fill(angles_closed, lora_closed, alpha=0.12)

    ax.set_xticks(angles)
    ax.set_xticklabels(categories, fontsize=9)

    ax.set_ylim(0, 0.35)
    ax.set_yticks([0.05, 0.10, 0.15, 0.20, 0.25, 0.30])
    ax.set_yticklabels(["0.05", "0.10", "0.15", "0.20", "0.25", "0.30"], fontsize=8)

    ax.set_title(
        "Category-wise pairwise distinguishing advantage",
        pad=24,
        fontsize=13,
    )
    ax.legend(loc="upper right", bbox_to_anchor=(1.24, 1.12), frameon=False)

    savefig("fig_category_radar_pairwise")
    plt.close()


def plot_category_bar_pairwise():
    """
    Optional alternative to radar plot: grouped bar chart.
    This is often easier to read in papers than radar plots.
    """
    categories = [
        "Ambiguous",
        "Coding",
        "Domain",
        "General QA",
        "Instruc.",
        "Reasoning",
        "Robustness",
        "Safety",
        "Style",
        "Summary",
    ]

    base_adv = np.array([0.049, 0.171, 0.326, 0.092, 0.196, 0.162, 0.281, 0.262, 0.268, 0.285])
    lora_adv = np.array([0.024, 0.114, 0.144, 0.031, 0.063, 0.089, 0.204, 0.006, 0.208, 0.039])

    base_color = "#4C78A8"   # muted blue
    lora_color = "#54A24B"   # muted green

    x = np.arange(len(categories))
    width = 0.38

    plt.figure(figsize=(9.2, 4.2))
    plt.bar(x - width / 2, base_adv, width, label="Qwen base", color=base_color, edgecolor="black", linewidth=0.8)
    plt.bar(x + width / 2, lora_adv, width, label="Qwen LoRA", color=lora_color, edgecolor="black", linewidth=0.8)

    plt.ylabel("Pairwise distinguishing advantage")
    plt.xlabel("Prompt category", fontsize=9)
    #plt.title("LoRA reduces category-wise pairwise distinguishability")
    plt.xticks(x, categories, rotation=45, ha="right")
    plt.ylim(0, 0.36)
    leg = plt.legend(
        frameon=True,
        fancybox=True,
        framealpha=1.0,
        edgecolor="lightgray",
        facecolor="white",
    )
    leg.get_frame().set_linewidth(0.8)

    savefig("fig_category_bar_pairwise")
    plt.close()

def plot_semantic_similarity():
    labels = ["Qwen", "Llama"]
    base = np.array([0.788, 0.814])
    lora = np.array([0.862, 0.874])

    base_color = "#4C78A8"   # muted blue
    lora_color = "#54A24B"   # muted green

    x = np.arange(len(labels))
    width = 0.36

    plt.figure(figsize=(5.8, 4.2))
    plt.bar(x - width / 2, base, width, label="Base", color=base_color, edgecolor="black", linewidth=0.8)
    plt.bar(x + width / 2, lora, width, label="LoRA", color=lora_color, edgecolor="black", linewidth=0.8)

    plt.ylabel("Embedding similarity")
    plt.xlabel("Model family")
    # plt.title("Semantic similarity improves after LoRA distillation")
    plt.xticks(x, labels)
    plt.ylim(0.70, 0.90)
    # plt.legend(frameon=False)

    leg = plt.legend(
        frameon=True,
        fancybox=True,
        framealpha=1.0,
        edgecolor="lightgray",
        facecolor="white",
    )
    leg.get_frame().set_linewidth(0.8)

    for i, v in enumerate(base):
        plt.text(i - width / 2, v + 0.006, f"{v:.3f}", ha="center", va="bottom", fontsize=8)

    for i, v in enumerate(lora):
        plt.text(i + width / 2, v + 0.006, f"{v:.3f}", ha="center", va="bottom", fontsize=8)

    savefig("fig_semantic_similarity")
    plt.close()


def main():
    plot_semantic_similarity()
    plot_discriminator_advantage()
    plot_pairwise_advantage()
    plot_category_bar_pairwise()


if __name__ == "__main__":
    main()
