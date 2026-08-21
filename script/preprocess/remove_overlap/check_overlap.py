"""
check_overlap.py
=================
Check for sequence overlap among the three test sets:
    - CPSea_PDB (Test set 1)
    - CPSet (Test set 2)
    - CyclicPepedia (Test set 3)

Check logic:
    CPSea_PDB vs CPSet:
        1. Exact sequence match
        2. Same PDB ID (prefix of the id column): from the same PDB
           structure but a different fragment
    CyclicPepedia vs CPSea_PDB:
        1. Exact sequence match (CyclicPepedia has no PDB ID, sequence
           comparison only)
    CyclicPepedia vs CPSet:
        1. Exact sequence match

Run:
    python check_overlap.py

Output (saved under ./overlap_check/):
    overlap_exact_match.tsv                    CPSea_PDB vs CPSet exact overlap
    overlap_same_pdbid.tsv                     CPSea_PDB vs CPSet same PDB ID, different sequence
    overlap_cyclicpepedia_vs_cpsea_pdb.tsv     CyclicPepedia vs CPSea_PDB exact overlap
    overlap_cyclicpepedia_vs_cpset.tsv         CyclicPepedia vs CPSet exact overlap
    overlap_summary.txt                        summary report
"""

from __future__ import annotations

import re
from pathlib import Path

import pandas as pd

# ===========================================================================
# CONFIG
# ===========================================================================

CONFIG = {
    "cpsea_pdb":       "data/processed/CPSea_PDB/cpsea_pdb_sequences.tsv",
    "cpset":           "data/processed/CPSet/cpset_sequences.tsv",
    "cyclicpepedia":   "data/processed/CyclicPepedia/cyclicpepedia_sequences.tsv",
    "out_dir":         "./overlap_check",
}

# ===========================================================================
# Utility functions
# ===========================================================================

def extract_pdb_id(id_str: str) -> str:
    """
    Extract the PDB ID (first 4 characters) from the id column.

    CPSea_PDB format example: 1A0P_A_75_86_relaxed  -> 1A0P
    CPSet     format example: 1E4W                  -> 1E4W

    Both formats are handled by taking the first segment before an
    underscore, then the first 4 characters, and uppercasing for
    consistent comparison (PDB IDs are case-insensitive).
    """
    first_segment = str(id_str).split("_")[0]
    return first_segment.upper()


def load_dataset(tsv_path: str, name: str) -> pd.DataFrame:
    """Read a tsv and return a DataFrame with an added pdb_id column."""
    df = pd.read_csv(tsv_path, sep="\t")
    assert "id" in df.columns, f"{name} is missing the 'id' column"
    assert "sequence" in df.columns, f"{name} is missing the 'sequence' column"

    df["pdb_id"] = df["id"].apply(extract_pdb_id)
    df["sequence"] = df["sequence"].astype(str).str.strip().str.upper()

    return df


# ===========================================================================
# Main
# ===========================================================================

# ===========================================================================
# CyclicPepedia overlap check (exact sequence match only)
# ===========================================================================

def check_cyclicpepedia_overlap(
    df_cp: pd.DataFrame,
    df_other: pd.DataFrame,
    other_name: str,
    out_path: Path,
) -> int:
    """
    Exact sequence match between CyclicPepedia and another dataset.
    Returns the number of affected CyclicPepedia entries.
    """
    cp_seqs    = set(df_cp["sequence"])
    other_seqs = set(df_other["sequence"])
    overlap    = cp_seqs & other_seqs

    matches = []
    for seq in overlap:
        cp_rows    = df_cp[df_cp["sequence"] == seq]
        other_rows = df_other[df_other["sequence"] == seq]
        for _, cr in cp_rows.iterrows():
            for _, or_ in other_rows.iterrows():
                matches.append({
                    "sequence":           seq,
                    "cyclicpepedia_cpid": cr["id"],
                    "cyclicpepedia_cyclic": cr.get("cyclization", cr.get("cyclic_token", "")),
                    f"{other_name}_id":   or_["id"],
                    f"{other_name}_cyclic": or_.get("cyclic_token", or_.get("cyclization", "")),
                })

    df_out = pd.DataFrame(matches)
    df_out.to_csv(out_path, sep="\t", index=False)

    n_affected = df_out["cyclicpepedia_cpid"].nunique() if len(df_out) > 0 else 0
    return n_affected, len(overlap)


def main():
    cfg = CONFIG
    out_dir = Path(cfg["out_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)

    print("[1/4] Loading data...")
    df_pdb = load_dataset(cfg["cpsea_pdb"], "CPSea_PDB")
    df_set = load_dataset(cfg["cpset"],     "CPSet")
    df_cp  = pd.read_csv(cfg["cyclicpepedia"], sep="\t")
    df_cp["sequence"] = df_cp["sequence"].astype(str).str.strip().str.upper()

    print(f"  CPSea_PDB:     {len(df_pdb):,} rows, {df_pdb['pdb_id'].nunique():,} unique PDB IDs")
    print(f"  CPSet:         {len(df_set):,} rows, {df_set['pdb_id'].nunique():,} unique PDB IDs")
    print(f"  CyclicPepedia: {len(df_cp):,} rows")

    # ── Check 1: Exact sequence match ────────────────────────────────────
    print("\n[2/4] Checking CPSea_PDB vs CPSet exact sequence match...")

    pdb_seqs = set(df_pdb["sequence"])
    set_seqs = set(df_set["sequence"])
    exact_overlap_seqs = pdb_seqs & set_seqs

    exact_matches = []
    if exact_overlap_seqs:
        for seq in exact_overlap_seqs:
            pdb_rows = df_pdb[df_pdb["sequence"] == seq]
            set_rows = df_set[df_set["sequence"] == seq]
            for _, pr in pdb_rows.iterrows():
                for _, sr in set_rows.iterrows():
                    exact_matches.append({
                        "sequence":        seq,
                        "cpsea_pdb_id":    pr["id"],
                        "cpsea_pdb_cyclic_token": pr["cyclic_token"],
                        "cpset_id":        sr["id"],
                        "cpset_cyclic_token": sr["cyclic_token"],
                    })

    df_exact = pd.DataFrame(exact_matches)
    df_exact.to_csv(out_dir / "overlap_exact_match.tsv", sep="\t", index=False)

    n_cpset_affected_exact = df_exact["cpset_id"].nunique() if len(df_exact) > 0 else 0
    print(f"  Exactly overlapping sequences: {len(exact_overlap_seqs)}")
    print(f"  Affected CPSea_PDB rows: {len(df_exact)}")
    print(f"  Affected CPSet entries: {n_cpset_affected_exact} / {len(df_set)} "
          f"({100*n_cpset_affected_exact/len(df_set):.1f}%)")

    # ── Check 2: Same PDB ID, different sequence ─────────────────────────
    print("\n[3/4] Checking CPSea_PDB vs CPSet for the same PDB ID (different sequence)...")

    common_pdb_ids = set(df_pdb["pdb_id"]) & set(df_set["pdb_id"])

    same_id_diff_seq = []
    for pid in common_pdb_ids:
        pdb_rows = df_pdb[df_pdb["pdb_id"] == pid]
        set_rows = df_set[df_set["pdb_id"] == pid]
        for _, pr in pdb_rows.iterrows():
            for _, sr in set_rows.iterrows():
                if pr["sequence"] != sr["sequence"]:
                    same_id_diff_seq.append({
                        "pdb_id":              pid,
                        "cpsea_pdb_id":        pr["id"],
                        "cpsea_pdb_sequence":  pr["sequence"],
                        "cpsea_pdb_cyclic_token": pr["cyclic_token"],
                        "cpset_id":            sr["id"],
                        "cpset_sequence":      sr["sequence"],
                        "cpset_cyclic_token":  sr["cyclic_token"],
                    })

    df_same_id = pd.DataFrame(same_id_diff_seq)
    df_same_id.to_csv(out_dir / "overlap_same_pdbid.tsv", sep="\t", index=False)

    n_cpset_affected_sameid = df_same_id["cpset_id"].nunique() if len(df_same_id) > 0 else 0
    print(f"  Shared PDB IDs: {len(common_pdb_ids)}")
    print(f"  Rows with different sequence but same origin: {len(df_same_id)}")
    print(f"  Affected CPSet entries: {n_cpset_affected_sameid} / {len(df_set)} "
          f"({100*n_cpset_affected_sameid/len(df_set):.1f}%)")

    # ── CyclicPepedia overlap check ───────────────────────────────────────
    print("\n[4/4] Checking CyclicPepedia vs CPSea_PDB / CPSet...")

    n_cp_vs_pdb, n_overlap_cp_pdb = check_cyclicpepedia_overlap(
        df_cp, df_pdb, "cpsea_pdb",
        out_dir / "overlap_cyclicpepedia_vs_cpsea_pdb.tsv"
    )
    n_cp_vs_set, n_overlap_cp_set = check_cyclicpepedia_overlap(
        df_cp, df_set, "cpset",
        out_dir / "overlap_cyclicpepedia_vs_cpset.tsv"
    )

    print(f"  CyclicPepedia vs CPSea_PDB: {n_overlap_cp_pdb} overlapping sequences, "
          f"affected CyclicPepedia entries: {n_cp_vs_pdb}")
    print(f"  CyclicPepedia vs CPSet:     {n_overlap_cp_set} overlapping sequences, "
          f"affected CyclicPepedia entries: {n_cp_vs_set}")

    # ── Summary report ─────────────────────────────────────────────────────
    total_cpset_affected_ids = set()
    if len(df_exact) > 0:
        total_cpset_affected_ids |= set(df_exact["cpset_id"])
    if len(df_same_id) > 0:
        total_cpset_affected_ids |= set(df_same_id["cpset_id"])

    summary_lines = [
        "=== CPSea_PDB vs CPSet Overlap Check Summary ===",
        "",
        f"CPSea_PDB total rows: {len(df_pdb):,}",
        f"CPSet     total rows: {len(df_set):,}",
        "",
        "--- Check 1: Exact Sequence Match ---",
        f"Identical sequences: {len(exact_overlap_seqs)}",
        f"Affected CPSet entries: {n_cpset_affected_exact} ({100*n_cpset_affected_exact/len(df_set):.1f}%)",
        "",
        "--- Check 2: Same PDB ID, Different Sequence ---",
        f"Shared PDB IDs: {len(common_pdb_ids)}",
        f"Pairs with different sequences: {len(df_same_id)}",
        f"Affected CPSet entries: {n_cpset_affected_sameid} ({100*n_cpset_affected_sameid/len(df_set):.1f}%)",
        "",
        "--- Overall impact ---",
        f"CPSet entries with at least one overlap risk (exact match or same PDB ID): "
        f"{len(total_cpset_affected_ids)} ({100*len(total_cpset_affected_ids)/len(df_set):.1f}%)",
        "",
        "--- CyclicPepedia vs CPSea_PDB ---",
        f"Overlapping sequences: {n_overlap_cp_pdb}",
        f"Affected CyclicPepedia entries: {n_cp_vs_pdb} ({100*n_cp_vs_pdb/len(df_cp):.1f}%)",
        "",
        "--- CyclicPepedia vs CPSet ---",
        f"Overlapping sequences: {n_overlap_cp_set}",
        f"Affected CyclicPepedia entries: {n_cp_vs_set} ({100*n_cp_vs_set/len(df_cp):.1f}%)",
        "",
        "--- Recommendation ---",
    ]

    if len(exact_overlap_seqs) == 0 and len(df_same_id) == 0:
        summary_lines.append("No overlap found; CPSea_PDB and CPSet can be treated as independent test sets.")
    elif len(exact_overlap_seqs) > 0:
        summary_lines.append(
            "Exact sequence matches were found. Consider removing the duplicate "
            "sequence(s) from one of the test sets, and describe how this was "
            "handled in the Methods section."
        )
        if len(df_same_id) > 0:
            summary_lines.append(
                "Cases with the same PDB ID but a different fragment were also found. "
                "Manual review of overlap_same_pdbid.tsv is recommended to determine "
                "whether this constitutes information leakage (e.g. by evaluating "
                "structural/sequence similarity)."
            )
    else:
        summary_lines.append(
            "No exact matches were found, but cases with the same PDB ID and a "
            "different fragment exist. Manual review of overlap_same_pdbid.tsv is "
            "recommended to assess the risk; this is usually low risk but still "
            "worth mentioning in the Limitations section."
        )

    summary_text = "\n".join(summary_lines)
    with open(out_dir / "overlap_summary.txt", "w") as f:
        f.write(summary_text)

    print("\n" + summary_text)
    print(f"\n[Done] Detailed results saved under: {out_dir}/")


if __name__ == "__main__":
    main()
