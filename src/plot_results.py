"""Make the figures used in the README and slides.

  results/figures/dev_curves.png    dev WER/CER per evaluation, run 1 vs run 2
  results/figures/test_results.png  test WER/CER, baseline vs fine-tuned (greedy, beam 4)
  results/figures/error_types.png   substitutions / deletions / insertions, baseline vs fine-tuned

Example
  python src/plot_results.py
"""
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

R = "results"
OUT = f"{R}/figures"


def evals(path):
    hist = [x for x in json.load(open(path)) if "eval_wer" in x]
    return [x["epoch"] for x in hist], [x["eval_wer"] for x in hist], [x["eval_cer"] for x in hist]


def label_bars(ax, bars):
    for b in bars:
        ax.annotate(f"{b.get_height():g}", (b.get_x() + b.get_width() / 2, b.get_height()),
                    ha="center", va="bottom", fontsize=9)


def main():
    os.makedirs(OUT, exist_ok=True)

    # 1) Dev curves
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    for name, path, style in [("Run 1 (peak LR 6e-5)", f"{R}/log_history_run1.json", "o--"),
                              ("Run 2 (peak LR 3e-5, final)", f"{R}/log_history_run2.json", "o-")]:
        ep, wer, cer = evals(path)
        axes[0].plot(ep, wer, style, label=name)
        axes[1].plot(ep, cer, style, label=name)
    for ax, metric in zip(axes, ["WER (%)", "CER (%)"]):
        ax.set_xlabel("Epoch")
        ax.set_ylabel(f"Dev {metric}")
        ax.grid(alpha=0.3)
        ax.legend()
    axes[0].set_title("Dev WER during fine-tuning")
    axes[1].set_title("Dev CER during fine-tuning")
    fig.tight_layout()
    fig.savefig(f"{OUT}/dev_curves.png", dpi=200)

    # 2) Test results
    r = json.load(open(f"{R}/results_run2.json"))
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    x = [0, 1]
    for ax, m in zip(axes, ["wer", "cer"]):
        base = [r["E0_zero_shot_greedy"][m], r["E0_zero_shot_beam4"][m]]
        ft = [r["E2_finetuned_greedy"][m], r["E2_finetuned_beam4"][m]]
        label_bars(ax, ax.bar([i - 0.2 for i in x], base, 0.4, label="ArTST v2 baseline"))
        label_bars(ax, ax.bar([i + 0.2 for i in x], ft, 0.4, label="Fine-tuned (ours)"))
        ax.set_xticks(x, ["Greedy", "Beam 4"])
        ax.set_ylabel(f"Test {m.upper()} (%)")
        ax.set_title(f"Test {m.upper()} (lower is better)")
        ax.grid(axis="y", alpha=0.3)
        ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.12), ncol=2)
    fig.tight_layout()
    fig.savefig(f"{OUT}/test_results.png", dpi=200)

    # 3) Error types
    b = json.load(open(f"{R}/analysis_baseline/metrics.json"))["error_counts"]
    f = json.load(open(f"{R}/analysis_finetuned/metrics.json"))["error_counts"]
    kinds = ["substitutions", "deletions", "insertions"]
    fig, ax = plt.subplots(figsize=(7, 4))
    label_bars(ax, ax.bar([i - 0.2 for i in range(3)], [b[k] for k in kinds], 0.4, label="Baseline"))
    label_bars(ax, ax.bar([i + 0.2 for i in range(3)], [f[k] for k in kinds], 0.4, label="Fine-tuned"))
    ax.set_xticks(range(3), ["Substitutions", "Deletions", "Insertions"])
    ax.set_ylabel("Word errors (test, beam 4)")
    ax.set_title("Error types on 7,022 reference words")
    ax.grid(axis="y", alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(f"{OUT}/error_types.png", dpi=200)
    print(f"Saved figures to {OUT}/")


if __name__ == "__main__":
    main()

