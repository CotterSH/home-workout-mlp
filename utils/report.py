"""Save video-level results and the separate window-level learning curves."""
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator, PercentFormatter
import numpy as np

from utils.clips import CLASSES

NAMES = ("Squat", "Push-up", "Jumping jack")


def plot_results(folder: Path, matrix):
    values = np.genfromtxt(folder / "learning_curve.csv", delimiter=",", names=True)
    best = int(np.argmax(values["val_accuracy"]))
    hits = int(np.trace(matrix))
    total = int(matrix.sum())
    fig, ax = plt.subplots(figsize=(8.8, 5.2))
    fig.subplots_adjust(top=.74, bottom=.15, left=.115, right=.94)
    fig.text(.04, .91, "Home workout recognition", fontsize=19, weight="bold", color="#123450")
    fig.text(.04, .817, f"Held-out videos: {hits} / {total} correct ({hits/total:.1%})",
             fontsize=15, color="#00685e", weight="bold")
    ax.plot(values["epoch"], values["train_accuracy"], label="Training", color="#235482", lw=2.4)
    ax.plot(values["epoch"], values["val_accuracy"], label="Validation", color="#d75b2d", lw=2.4)
    ax.axvline(values["epoch"][best], ls="--", color="#687888", lw=1.3,
               label=f"Selected epoch {int(values['epoch'][best])}")
    ax.set(xlabel="Epoch", ylabel="Window accuracy", ylim=(0, 1.05), xlim=(1, len(values)))
    ax.yaxis.set_major_formatter(PercentFormatter(1))
    ax.xaxis.set_major_locator(MaxNLocator(integer=True))
    ax.grid(axis="y", alpha=.19)
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(ncol=3, frameon=False, loc="lower right")
    fig.savefig(folder / "accuracy.png", dpi=175)
    plt.close(fig)

    columns = list(NAMES)
    if matrix.shape[1] > len(CLASSES):
        columns.append("Unclassified")
    fig, ax = plt.subplots(figsize=(7.1, 5.1), layout="constrained")
    ax.imshow(matrix, cmap="Blues", vmin=0, vmax=max(1, matrix.max()), aspect="auto")
    ax.set_xticks(range(len(columns)), columns)
    ax.set_yticks(range(len(NAMES)), NAMES)
    ax.set_xlabel("Predicted exercise", labelpad=10)
    ax.set_ylabel("Actual exercise", labelpad=10)
    ax.set_title(f"Confusion matrix   ·   {total} held-out videos", fontsize=15,
                 weight="bold", color="#123450", pad=18)
    for (i, j), value in np.ndenumerate(matrix):
        ax.text(j, i, str(value), ha="center", va="center", fontsize=23,
                color="white" if value > 0.55 * matrix.max() else "#123450", weight="bold")
    ax.spines[:].set_visible(False)
    ax.tick_params(length=0, pad=9)
    fig.savefig(folder / "confusion_matrix.png", dpi=175)
    plt.close(fig)


def save_results(folder, predictions):
    matrix = np.zeros((len(CLASSES), len(CLASSES) + 1), dtype=int)
    with (folder / "test_predictions.csv").open("w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(["video", "actual", "predicted", "windows", *CLASSES])
        for name, actual, count, probabilities in predictions:
            index = len(CLASSES) if probabilities is None else int(probabilities.argmax())
            matrix[CLASSES.index(actual), index] += 1
            label = "Unclassified" if probabilities is None else CLASSES[index]
            scores = [""] * len(CLASSES) if probabilities is None else probabilities.tolist()
            writer.writerow([name, actual, label, count, *scores])
            print(name, label)
    if matrix[:, -1].sum() == 0:
        matrix = matrix[:, :-1]
    plot_results(folder, matrix)
    print(matrix)
    print(f"Video accuracy: {np.trace(matrix)} / {matrix.sum()} = {np.trace(matrix)/matrix.sum():.1%}")
