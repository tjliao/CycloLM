"""
split_cpsea.py
==============
Perform a stratified random 80/20 split of the CPSea sequences.
Stratification key: cyclic_token x seq_len (e.g. [MC]_7, [SS]_10, [IP]_12)

Background:
    MMseqs2 clustering (30% identity) showed that >85% of sequences form
    their own singleton cluster, indicating that CPSea sequence diversity
    is very high. A sequence-level stratified random split is therefore
    sufficient to prevent data leakage.

Run directly:
    python split_cpsea.py

Output:
    cpsea_train.tsv       (id, cyclic_token, sequence)
    cpsea_val.tsv         (id, cyclic_token, sequence)
    cpsea_split_stats.txt (stratification stats report)
"""

import os
import random
from pathlib import Path

import pandas as pd


# ─────────────────────────────────────────────
# Parameters (edit here)
# ─────────────────────────────────────────────

DATA_DIR      = "data/processed/CPSea"
SEQUENCES_TSV = os.path.join(DATA_DIR, "cpsea_sequences.tsv")
OUT_DIR       = DATA_DIR

VAL_RATIO   = 0.20
RANDOM_SEED = 42


# ─────────────────────────────────────────────
# Main
# ─────────────────────────────────────────────

def main():
    random.seed(RANDOM_SEED)
    Path(OUT_DIR).mkdir(parents=True, exist_ok=True)

    # ── Load sequences ────────────────────────────────────────────────

    print(f"[1] Reading sequences: {SEQUENCES_TSV}")
    df = pd.read_csv(SEQUENCES_TSV, sep="\t", keep_default_na=False)
    df["seq_len"] = df["sequence"].str.len()
    df["stratum"] = df["cyclic_token"] + "_" + df["seq_len"].astype(str)

    print(f"    Total sequences: {len(df):,}")
    print(f"    Number of strata: {df['stratum'].nunique()}")

    # ── Stratified random 80/20 split ───────────────────────────────

    print(f"\n[2] Performing stratified split (VAL_RATIO={VAL_RATIO}, SEED={RANDOM_SEED})")

    train_idx   = []
    val_idx     = []
    stratum_log = []

    for stratum, group in df.groupby("stratum"):
        idx = group.index.tolist()
        random.shuffle(idx)

        n_val = max(1, round(len(idx) * VAL_RATIO))
        # If there's only 1 sequence, put it all in train
        if len(idx) == 1:
            n_val = 0

        val_idx.extend(idx[:n_val])
        train_idx.extend(idx[n_val:])

        stratum_log.append({
            "stratum": stratum,
            "n_total": len(idx),
            "n_train": len(idx) - n_val,
            "n_val":   n_val,
        })

    df_train = df.loc[train_idx, ["id", "cyclic_token", "sequence"]].reset_index(drop=True)
    df_val   = df.loc[val_idx,   ["id", "cyclic_token", "sequence"]].reset_index(drop=True)

    print(f"    train: {len(df_train):,}  val: {len(df_val):,}")
    print(f"    Actual val ratio: {len(df_val) / len(df):.3f}")

    # ── Write TSV output ────────────────────────────────────────────

    train_path = os.path.join(OUT_DIR, "cpsea_train.tsv")
    val_path   = os.path.join(OUT_DIR, "cpsea_val.tsv")
    df_train.to_csv(train_path, sep="\t", index=False)
    df_val.to_csv(val_path,     sep="\t", index=False)
    print(f"\n[3] Written -> {train_path}")
    print(f"    Written -> {val_path}")

    # ── Stats report ───────────────────────────────────────────────────

    stats_path = os.path.join(OUT_DIR, "cpsea_split_stats.txt")

    def split_stats_block(df_split, label):
        lines = []
        lines.append(f"{'-' * 52}")
        lines.append(f"  {label}  (total: {len(df_split):,})")
        lines.append(f"{'-' * 52}")

        df_split = df_split.copy()
        df_split["seq_len"] = df_split["sequence"].str.len()

        # Cyclization type distribution
        lines.append("\n  -- cyclic_token distribution --")
        for token, cnt in df_split["cyclic_token"].value_counts().items():
            pct = cnt / len(df_split) * 100
            lines.append(f"    {token}: {cnt:>10,}  ({pct:.1f}%)")

        # Length distribution per token
        lines.append("\n  -- Length distribution (per token) --")
        for token in ["[MC]", "[SS]", "[IP]"]:
            sub = df_split[df_split["cyclic_token"] == token]["seq_len"]
            if len(sub) == 0:
                continue
            lines.append(f"\n    {token}  (n={len(sub):,})")
            lines.append(f"      min={sub.min()}  max={sub.max()}  "
                         f"mean={sub.mean():.1f}  median={sub.median():.0f}")
            lines.append(f"      {'len':>4}  {'count':>10}  {'%':>6}")
            for length, cnt in sub.value_counts().sort_index().items():
                pct = cnt / len(sub) * 100
                lines.append(f"      {length:>4}  {cnt:>10,}  {pct:>5.1f}%")

        return "\n".join(lines)

    with open(stats_path, "w") as f:
        f.write("=== CPSea Train / Val Split Statistics ===\n\n")
        f.write(f"Total sequences:  {len(df):,}\n")
        f.write(f"Val ratio:        {VAL_RATIO}\n")
        f.write(f"Random seed:      {RANDOM_SEED}\n")
        f.write(f"Stratified by:    cyclic_token x seq_len\n")
        f.write(f"Split method:     sequence-level stratified random split\n")
        f.write(f"                  (MMseqs2 clustering showed >85% of sequences form\n")
        f.write(f"                   their own singleton cluster; given this high sequence\n")
        f.write(f"                   diversity, a direct stratified split is sufficient to\n")
        f.write(f"                   prevent data leakage)\n\n")

        # Overall split
        f.write("-- Overall split --\n")
        f.write(f"  train: {len(df_train):,}  ({len(df_train)/len(df)*100:.1f}%)\n")
        f.write(f"  val:   {len(df_val):,}  ({len(df_val)/len(df)*100:.1f}%)\n\n")

        # Per-stratum details
        f.write("-- Per-stratum split details --\n")
        f.write(f"  {'stratum':<15}  {'total':>8}  {'train':>8}  {'val':>8}\n")
        f.write(f"  {'-'*15}  {'-'*8}  {'-'*8}  {'-'*8}\n")
        for row in sorted(stratum_log, key=lambda x: x["stratum"]):
            f.write(f"  {row['stratum']:<15}  "
                    f"{row['n_total']:>8,}  "
                    f"{row['n_train']:>8,}  "
                    f"{row['n_val']:>8,}\n")

        # Detailed train / val statistics
        f.write(f"\n\n{split_stats_block(df_train, 'TRAIN')}\n")
        f.write(f"\n\n{split_stats_block(df_val, 'VAL')}\n")

    print(f"    Stats report -> {stats_path}")

    # Print a summary
    print("\n=== Summary ===")
    for label, df_split in [("TRAIN", df_train), ("VAL", df_val)]:
        df_split = df_split.copy()
        df_split["seq_len"] = df_split["sequence"].str.len()
        print(f"\n{label} ({len(df_split):,})")
        for token, cnt in df_split["cyclic_token"].value_counts().items():
            print(f"  {token}: {cnt:,} ({cnt/len(df_split)*100:.1f}%)")
        print(f"  seq_len: min={df_split['seq_len'].min()}  "
              f"max={df_split['seq_len'].max()}  "
              f"mean={df_split['seq_len'].mean():.1f}")

    print("\nDone.")


if __name__ == "__main__":
    main()
