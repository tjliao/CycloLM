"""
preprocess_cpsea_for_cyclolm.py
=====================
Extract CPSea sequences (for CycloLM training) from CPSea_Basic.tsv and
CPSea PDB files.

Step 1: Read CPSea_Basic.tsv
        Keep cyclic_type in {HEADTAIL, DISULFIDE, ISOPEPTIDE}
        Map CPSea -> CycloLM token: HEADTAIL->[MC]  DISULFIDE->[SS]  ISOPEPTIDE->[IP]

Step 2: Multiprocess parsing of chain L sequences from PDB files
        Filter out sequences containing non-canonical amino acids
        (only the standard 20 AA are kept)

Step 3: Output
        cpsea_sequences.tsv  (id, cyclic_token, sequence)
        cpsea_sequences.fasta (used by the next script for MMseqs2 clustering)
        cpsea_stats.txt      (counts per cyclic_type)

Run directly:
    python preprocess_cpsea_for_cyclolm.py
"""

import os
import gzip
import multiprocessing as mp
from pathlib import Path

import pandas as pd
from tqdm import tqdm


# ─────────────────────────────────────────────
# Parameters (edit here)
# ─────────────────────────────────────────────

BASIC_TSV  = "data/raw/CPSea/CPSea_properties/CPSea_Basic.tsv"
PDB_DIR    = "data/raw/CPSea/CPSea_pdb"
OUT_DIR    = "data/processed/CPSea"

DEBUG_LIMIT = None   # set an integer (e.g. 1000) for a quick test run; None = process all
N_WORKERS   = 6


# ─────────────────────────────────────────────
# Constants
# ─────────────────────────────────────────────

CANONICAL_AA = set("ACDEFGHIKLMNPQRSTVWY")

# CPSea cyclic_type -> CycloLM token
CYCLIC_TYPE_MAP = {
    "HEADTAIL":   "[MC]",
    "DISULFIDE":  "[SS]",
    "ISOPEPTIDE": "[IP]",
}

AA3TO1 = {
    "ALA": "A", "ARG": "R", "ASN": "N", "ASP": "D", "CYS": "C",
    "GLN": "Q", "GLU": "E", "GLY": "G", "HIS": "H", "ILE": "I",
    "LEU": "L", "LYS": "K", "MET": "M", "PHE": "F", "PRO": "P",
    "SER": "S", "THR": "T", "TRP": "W", "TYR": "Y", "VAL": "V",
}


# ─────────────────────────────────────────────
# Shared utilities
# ─────────────────────────────────────────────

def open_pdb(pdb_path: str):
    if pdb_path.endswith(".gz"):
        return gzip.open(pdb_path, "rt", encoding="utf-8")
    return open(pdb_path, "r", encoding="utf-8")


def find_pdb_path(pdb_id: str) -> str | None:
    for ext in (".pdb.gz", ".pdb"):
        p = os.path.join(PDB_DIR, pdb_id + ext)
        if os.path.exists(p):
            return p
    return None


def parse_chain_L_sequence(pdb_path: str) -> str | None:
    """
    Parse the chain L amino acid sequence (one-letter code) from a PDB file.
    Only ATOM lines are read; residues are concatenated in residue-number order.
    If any residue in chain L does not map to one of the standard 20 AA, the
    entire sequence is discarded (returns None).
    Returns the sequence string, or None (if chain L is missing, parsing
    fails, or a non-canonical AA is present).
    """
    seen = {}
    try:
        with open_pdb(pdb_path) as f:
            for line in f:
                if not line.startswith("ATOM"):
                    continue
                if line[21] != "L":
                    continue
                res_name = line[17:20].strip()
                res_num  = int(line[22:26].strip())
                if res_num in seen:
                    continue
                one = AA3TO1.get(res_name)
                if one is None:
                    # Non-canonical AA found, discard the whole sequence
                    return None
                seen[res_num] = one
    except Exception:
        return None

    if not seen:
        return None

    return "".join(seen[k] for k in sorted(seen))


# ─────────────────────────────────────────────
# Step 2 per-entry worker (for multiprocessing)
# ─────────────────────────────────────────────

def process_one(row_dict: dict) -> tuple[dict | None, str]:
    """
    Returns (result_dict, status)
    status: "ok" | "missing" | "noncanonical"
    """
    pdb_id      = row_dict["id"]
    cyclic_token = row_dict["cyclic_token"]

    pdb_path = find_pdb_path(pdb_id)
    if pdb_path is None:
        return None, "missing"

    seq = parse_chain_L_sequence(pdb_path)
    if seq is None:
        return None, "missing"

    if not all(aa in CANONICAL_AA for aa in seq):
        return None, "noncanonical"

    return {
        "id":           pdb_id,
        "cyclic_token": cyclic_token,
        "sequence":     seq,
    }, "ok"


# ─────────────────────────────────────────────
# Main
# ─────────────────────────────────────────────

def main():
    Path(OUT_DIR).mkdir(parents=True, exist_ok=True)

    # ── Step 1: read and filter CPSea_Basic.tsv ─────────────────────

    print(f"[Step 1] Reading {BASIC_TSV}")
    df = pd.read_csv(BASIC_TSV, sep="\t", keep_default_na=False)

    total_raw = len(df)
    print(f"[Step 1] Raw total: {total_raw:,}")
    print(f"[Step 1] cyclic_type distribution:")
    print(df["cyclic_type"].value_counts().to_string())

    # Keep only the three valid types
    df = df[df["cyclic_type"].isin(CYCLIC_TYPE_MAP)].copy()
    df["cyclic_token"] = df["cyclic_type"].map(CYCLIC_TYPE_MAP)

    print(f"\n[Step 1] Kept HEADTAIL / DISULFIDE / ISOPEPTIDE: {len(df):,}")
    print(f"[Step 1] Excluded other types: {total_raw - len(df):,}\n")

    if DEBUG_LIMIT is not None:
        df = df.head(DEBUG_LIMIT)
        print(f"[Step 1] DEBUG mode: processing only the first {DEBUG_LIMIT:,} rows\n")

    # ── Step 2: multiprocess PDB chain L sequence parsing ────────────

    rows = df[["id", "cyclic_token"]].to_dict("records")

    results              = []
    skipped_missing      = 0
    skipped_noncanonical = 0

    print(f"[Step 2] Parsing PDB files with {N_WORKERS} CPU workers")
    with mp.Pool(N_WORKERS) as pool:
        for result, status in tqdm(
            pool.imap(process_one, rows),
            total=len(rows),
            desc="Step 2",
            unit="PDB",
        ):
            if status == "ok":
                results.append(result)
            elif status == "missing":
                skipped_missing += 1
            elif status == "noncanonical":
                skipped_noncanonical += 1

    print(f"\n[Step 2] Results:")
    print(f"  Kept:                                  {len(results):,}")
    print(f"  Skipped (PDB not found / no chain L):  {skipped_missing:,}")
    print(f"  Skipped (non-canonical AA):            {skipped_noncanonical:,}\n")

    if not results:
        print("[ERROR] No sequences passed the filter, please check PDB_DIR.")
        return

    df_out = pd.DataFrame(results, columns=["id", "cyclic_token", "sequence"])

    # ── Step 3: output ────────────────────────────────────────────────

    # 3a. TSV
    tsv_path = os.path.join(OUT_DIR, "cpsea_sequences.tsv")
    df_out.to_csv(tsv_path, sep="\t", index=False)
    print(f"[Step 3] TSV written -> {tsv_path}")

    # 3b. FASTA (used for MMseqs2)
    #     header format: >id|cyclic_token
    fasta_path = os.path.join(OUT_DIR, "cpsea_sequences.fasta")
    with open(fasta_path, "w") as f:
        for row in df_out.itertuples(index=False):
            f.write(f">{row.id}|{row.cyclic_token}\n{row.sequence}\n")
    print(f"[Step 3] FASTA written -> {fasta_path}")

    # 3c. Stats report
    stats_path = os.path.join(OUT_DIR, "cpsea_stats.txt")
    with open(stats_path, "w") as f:
        f.write("=== CPSea Sequence Statistics ===\n\n")
        f.write(f"Total sequences: {len(df_out):,}\n\n")

        f.write("-- cyclic_token distribution --\n")
        token_counts = df_out["cyclic_token"].value_counts()
        for token, count in token_counts.items():
            f.write(f"  {token}: {count:,}\n")

        f.write("\n-- Length distribution (per token) --\n")
        df_out["seq_len"] = df_out["sequence"].str.len()
        for token in ["[MC]", "[SS]", "[IP]"]:
            sub = df_out[df_out["cyclic_token"] == token]["seq_len"]
            if len(sub) == 0:
                continue
            f.write(f"\n  {token} (n={len(sub):,}):\n")
            f.write(f"    min={sub.min()}  max={sub.max()}  "
                    f"mean={sub.mean():.1f}  median={sub.median():.0f}\n")
            # Length distribution (count per length)
            for length, cnt in sub.value_counts().sort_index().items():
                f.write(f"    len={length:>3}: {cnt:,}\n")

    print(f"[Step 3] Stats report written -> {stats_path}\n")

    # Also print a summary to stdout
    print("=== Summary ===")
    print(f"Total sequences: {len(df_out):,}")
    print("\ncyclic_token distribution:")
    print(df_out["cyclic_token"].value_counts().to_string())
    df_out["seq_len"] = df_out["sequence"].str.len()
    print(f"\nSequence length: min={df_out['seq_len'].min()}  "
          f"max={df_out['seq_len'].max()}  "
          f"mean={df_out['seq_len'].mean():.1f}")

    print("\nDone. Next step: run split_cpsea.py for MMseqs2-based clustering and splitting.")


if __name__ == "__main__":
    main()
