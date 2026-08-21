"""
remove_overlap.py
==================
Remove the sequence that overlaps with CPSet from CPSea_PDB
(id=3AVN_H_307_314_relaxed).

Background:
    check_overlap.py detected 1 exact sequence match between CPSea_PDB and
    CPSet (sequence SHKIDNLD, cyclic_token [MC], PDB source 3AVN).
    Since CPSet has a small sample size (88 entries), it is prioritized to
    be kept as-is; CPSea_PDB has a much larger sample size (12,419 entries),
    so removing one entry does not affect its representativeness. The
    duplicate is therefore removed from CPSea_PDB.

Run:
    python remove_overlap.py

Effect:
    Overwrites cpsea_pdb_sequences.tsv (a .bak backup is created first)
    CPSea_PDB: 12,419 -> 12,418 entries
"""

from __future__ import annotations

import shutil
from pathlib import Path

import pandas as pd

# ===========================================================================
# CONFIG
# ===========================================================================

CONFIG = {
    "cpsea_pdb": "data/processed/CPSea_PDB/cpsea_pdb_sequences.tsv",
    "remove_id": "3AVN_H_307_314_relaxed",
}

# ===========================================================================
# Main
# ===========================================================================

def main():
    cfg = CONFIG
    path = Path(cfg["cpsea_pdb"])

    # Back up the original file
    backup_path = path.with_suffix(path.suffix + ".bak")
    if not backup_path.exists():
        shutil.copy(path, backup_path)
        print(f"[Backup] Original file backed up to: {backup_path}")
    else:
        print(f"[Backup] Backup already exists, skipping: {backup_path}")

    # Load data
    df = pd.read_csv(path, sep="\t")
    n_before = len(df)
    print(f"\n[Load] {path}")
    print(f"  Before removal: {n_before:,} entries")

    # Confirm the target row exists
    target_mask = df["id"] == cfg["remove_id"]
    n_target = target_mask.sum()

    if n_target == 0:
        print(f"\n[Warning] id='{cfg['remove_id']}' not found; it may have "
              f"already been removed. No changes made.")
        return
    elif n_target > 1:
        print(f"\n[Error] Found {n_target} rows matching this id, expected "
              f"exactly 1. Please check manually.")
        print(df[target_mask].to_string())
        return

    # Show the row about to be removed
    print(f"\n[About to remove]")
    print(df[target_mask][["id", "cyclic_token", "sequence"]].to_string(index=False))

    # Remove
    df_after = df[~target_mask].reset_index(drop=True)
    n_after = len(df_after)

    # Overwrite
    df_after.to_csv(path, sep="\t", index=False)

    print(f"\n[Done] After removal: {n_after:,} entries (removed {n_before - n_after})")
    print(f"[Done] Overwritten: {path}")


if __name__ == "__main__":
    main()
