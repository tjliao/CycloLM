"""
plot_training_curve.py
─────────────────────────────────────────────────────────────────────────────
Plot Fig. S1: train/val loss curve for the final CycloLM model
(150 epochs, WSD schedule).

Data source: history.jsonl (one training record per epoch, containing
             train_loss/val_loss/val_ppl/val_acc/lr/elapsed_s)

Output: a single panel with train_loss + val_loss as two lines, with
        vertical dashed lines marking the WSD schedule boundaries: end of
        warmup (epoch 5) and start of decay (epoch 121).

Run:
    python plot_training_curve.py
"""

import json
import matplotlib.pyplot as plt
from pathlib import Path

# ═══════════════════════════════════════════════════════════════════════════
# CONFIG — all adjustable parameters live here
# ═══════════════════════════════════════════════════════════════════════════

INPUT_PATH = Path("./runs/small_warmup-stable-decay/history.jsonl")
OUTPUT_PATH_PNG = Path("./Fig_S1_training_curve.png")

# WSD schedule boundaries (matching the Methods text: warmup 1-5, stable
# 6-120, decay 121-150)
WARMUP_END_EPOCH = 5
DECAY_START_EPOCH = 121

# Figure size and resolution
FIGSIZE = (6, 4.5)
DPI = 300

# Line style
TRAIN_COLOR = "#4472C4"   # blue
VAL_COLOR = "#C0504D"     # red
LINE_WIDTH = 1.8
BOUNDARY_LINE_COLOR = "gray"
BOUNDARY_LINE_STYLE = "--"
BOUNDARY_LINE_WIDTH = 1.0
BOUNDARY_LINE_ALPHA = 0.6

# Font sizes
LABEL_FONTSIZE = 12
TICK_FONTSIZE = 10
LEGEND_FONTSIZE = 10
ANNOTATION_FONTSIZE = 9

# Axis labels
X_LABEL = "Epoch"
Y_LABEL = "Loss"

# Whether to annotate the WSD boundaries ("Warmup end" / "Decay start")
ANNOTATE_BOUNDARIES = True

# Legend position
LEGEND_LOC = "upper right"

# ═══════════════════════════════════════════════════════════════════════════


def load_history(path: Path):
    epochs, train_losses, val_losses = [], [], []
    with open(path) as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            rec = json.loads(line)
            epochs.append(rec["epoch"])
            train_losses.append(rec["train_loss"])
            val_losses.append(rec["val_loss"])
    return epochs, train_losses, val_losses


def main():
    epochs, train_losses, val_losses = load_history(INPUT_PATH)
    print(f"Loaded records for {len(epochs)} epochs")

    fig, ax = plt.subplots(figsize=FIGSIZE)

    ax.plot(epochs, train_losses, color=TRAIN_COLOR, linewidth=LINE_WIDTH,
             label="Training loss")
    ax.plot(epochs, val_losses, color=VAL_COLOR, linewidth=LINE_WIDTH,
             label="Validation loss")

    # WSD schedule boundary dashed lines
    ax.axvline(WARMUP_END_EPOCH, color=BOUNDARY_LINE_COLOR,
                linestyle=BOUNDARY_LINE_STYLE, linewidth=BOUNDARY_LINE_WIDTH,
                alpha=BOUNDARY_LINE_ALPHA)
    ax.axvline(DECAY_START_EPOCH, color=BOUNDARY_LINE_COLOR,
                linestyle=BOUNDARY_LINE_STYLE, linewidth=BOUNDARY_LINE_WIDTH,
                alpha=BOUNDARY_LINE_ALPHA)

    if ANNOTATE_BOUNDARIES:
        ymin = min(min(train_losses), min(val_losses))
        ax.text(WARMUP_END_EPOCH, ymin, " Warmup end", fontsize=ANNOTATION_FONTSIZE,
                 color=BOUNDARY_LINE_COLOR, ha="left", va="bottom", rotation=90)
        ax.text(DECAY_START_EPOCH, ymin, " Decay start", fontsize=ANNOTATION_FONTSIZE,
                 color=BOUNDARY_LINE_COLOR, ha="left", va="bottom", rotation=90)

    ax.set_xlabel(X_LABEL, fontsize=LABEL_FONTSIZE)
    ax.set_ylabel(Y_LABEL, fontsize=LABEL_FONTSIZE)
    ax.tick_params(labelsize=TICK_FONTSIZE)
    ax.legend(loc=LEGEND_LOC, fontsize=LEGEND_FONTSIZE, frameon=False)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    fig.tight_layout()
    fig.savefig(OUTPUT_PATH_PNG, dpi=DPI)
    print(f"Saved: {OUTPUT_PATH_PNG}")


if __name__ == "__main__":
    main()

