"""Regenerate report figures from the archived aggregate results.

These plots reproduce the recorded values, not the original PNG bytes.
No model inference, retraining or private data is needed.
Run from the repository root: python report/make_figures.py
"""
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

root = Path(__file__).resolve().parents[1]
out = root / "report" / "figures"
out.mkdir(parents=True, exist_ok=True)
results = root / "results"

def save(fig, filename):
    fig.tight_layout()
    fig.savefig(out / filename, dpi=300, bbox_inches="tight")
    plt.close(fig)

def comparison(source, filename, title):
    df = pd.read_csv(results / source).set_index("Model")
    columns = ["Macro-F1", "Implicit Bias F1", "Span-F1"]
    ax = df[columns].plot.barh(figsize=(12, 8))
    ax.invert_yaxis()
    ax.set_xlim(0, 1.13)
    ax.set_xlabel("F1 score")
    ax.set_ylabel("")
    ax.set_title(title)
    for bars in ax.containers:
        ax.bar_label(bars, fmt="%.3f", fontsize=8)
    ax.legend(loc="lower right")
    save(ax.figure, filename)

def heatmap(source, filename, title):
    data = pd.read_csv(results / source, index_col=0)
    fig, ax = plt.subplots(figsize=(13, 5))
    image = ax.imshow(data.to_numpy(), cmap="Purples", vmin=0, vmax=1, aspect="auto")
    ax.set_xticks(range(len(data.columns)), data.columns, rotation=25, ha="right")
    ax.set_yticks(range(len(data.index)), data.index)
    ax.set_title(title)
    for i in range(len(data.index)):
        for j in range(len(data.columns)):
            value = data.iloc[i, j]
            ax.text(j, i, f"{value:.3f}", ha="center", va="center",
                    color="white" if value > .65 else "black")
    fig.colorbar(image, ax=ax, label="F1 score")
    save(fig, filename)

counts = pd.Series(
    [10768, 8193, 957, 795, 641],
    index=["Masculine Coded", "Feminine Coded", "Explicit Marking of Sex", "Generic He", "Generic She"]
)
# Recorded counts transcribed from the original full-corpus EDA figure.
ax = counts.plot.barh(figsize=(11, 5))
ax.invert_yaxis()
ax.set_xlim(0, counts.max() * 1.15)
ax.bar_label(ax.containers[0], padding=4)
ax.set_xlabel("Number of annotated spans")
ax.set_title("Distribution of Gender Bias in Job Advertisements")
save(ax.figure, "gender_bias_distribution.png")

comparison("baseline_comparison.csv", "baseline_comparison.png", "Baseline validation performance")
comparison("full_validation_comparison.csv", "final_validation_comparison.png", "FairHire AI: Validation performance")
comparison("full_test_comparison.csv", "final_test_comparison.png", "FairHire AI: Final test performance")
heatmap("per_class_f1.csv", "per_class_heatmap.png", "Baseline validation F1 by category")
heatmap("test_per_class_f1.csv", "test_per_class_heatmap.png", "Test F1 by category")
print(f"Figures regenerated in {out}")
