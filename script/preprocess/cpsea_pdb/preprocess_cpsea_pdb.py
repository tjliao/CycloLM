"""
preprocess_cpsea_pdb.py
==========================
Process CPSea_PDB data, used as Test set 1 for CycloLM.
(Cyclization type is inferred from atom names + residue names.)

CPSea_PDB PDB format:
    Every PDB has a backbone cap (index 1-7); atom serials > 7 are the
    actual sequence atoms.
    Both ends of the cyclization bond have serial > 7, and both are in the
    chain L ATOM records.

Cyclization-type detection logic (priority SS > IP > MC):
    SS: name_a="SG", res_a="CYS" <-> name_b="SG", res_b="CYS"
    IP: NZ(LYS) <-> {CD,CG,OD1,OD2,OE1,OE2,ND2}(ASP/ASN/GLU/GLN)
        NZ(LYS) <-> C (backbone C, any residue)
        N (backbone N, any residue) <-> {CD,CG,OD1,OD2,OE1,OE2,ND2}(ASP/ASN/GLU/GLN)
    MC: name_a="N" <-> name_b="C" (cap already excluded, remaining N<->C is head-to-tail)

Output:
    cpsea_pdb_sequences.tsv  (id, cyclic_token, sequence)
    cpsea_pdb_stats.txt      (stats report)

Run directly:
    python preprocess_cpsea_pdb.py
"""

import gzip
import multiprocessing as mp
import os
from pathlib import Path

import pandas as pd
from tqdm import tqdm


# ─────────────────────────────────────────────
# Parameters
# ─────────────────────────────────────────────

BASIC_TSV = "data/raw/CPSea_PDB/CPSea_PDB_properties/CPSea_PDB_Basic.tsv"
PDB_DIR   = "data/raw/CPSea_PDB/CPSea_PDB_pdb"
OUT_DIR   = "data/processed/CPSea_PDB"

DEBUG_LIMIT = None   # set an integer for a quick test run, None = full run
N_WORKERS   = 6


# ─────────────────────────────────────────────
# Constants
# ─────────────────────────────────────────────

CANONICAL_AA = set("ACDEFGHIKLMNPQRSTVWY")

AA3TO1 = {
    "ALA": "A", "ARG": "R", "ASN": "N", "ASP": "D", "CYS": "C",
    "GLN": "Q", "GLU": "E", "GLY": "G", "HIS": "H", "ILE": "I",
    "LEU": "L", "LYS": "K", "MET": "M", "PHE": "F", "PRO": "P",
    "SER": "S", "THR": "T", "TRP": "W", "TYR": "Y", "VAL": "V",
}

# IP acceptor atoms and residues
IP_ACCEPTOR_ATOMS = {"CG", "CD", "OD1", "OD2", "OE1", "OE2", "ND2"}
IP_ACCEPTOR_RES   = {"ASP", "ASN", "GLU", "GLN"}

# Upper bound of cap atom serials (index 1-7 are the backbone cap, excluded)
CAP_MAX_SERIAL = 7


# ─────────────────────────────────────────────
# PDB parsing utilities
# ─────────────────────────────────────────────

def open_pdb(path: str):
    if path.endswith(".gz"):
        return gzip.open(path, "rt", encoding="utf-8")
    return open(path, "r", encoding="utf-8")


def find_pdb_path(pdb_id: str) -> str | None:
    for ext in (".pdb.gz", ".pdb"):
        p = os.path.join(PDB_DIR, pdb_id + ext)
        if os.path.exists(p):
            return p
    return None


def parse_chain_L_sequence(lines: list[str]) -> str | None:
    """
    Parse the chain L sequence from ATOM records.
    Returns None immediately if a non-canonical AA is found.
    """
    seen = {}
    for line in lines:
        if not line.startswith("ATOM"):
            continue
        try:
            chain    = line[21]
            res_name = line[17:20].strip()
            res_num  = int(line[22:26].strip())
        except (ValueError, IndexError):
            continue
        if chain != "L":
            continue
        if res_num in seen:
            continue
        one = AA3TO1.get(res_name)
        if one is None:
            return None
        seen[res_num] = one
    if not seen:
        return None
    return "".join(seen[k] for k in sorted(seen))


def detect_cyclic_type(lines: list[str]) -> str | None:
    """
    Determine the cyclization type using atom names + residue names.

    Logic:
        1. Build an info table for all chain L ATOM records (including
           serial <= 7, the cap).
        2. MC is detected independently: find the backbone C serial of the
           last residue, and check whether CONECT contains a
           serial=1 <-> last_C_serial bond (head-to-tail).
        3. SS/IP detection only looks at atoms with serial > 7 (cap
           excluded); scan CONECT bonds where both ends are in
           valid_serials, and classify by atom name.
        4. Priority: SS > IP > MC.

    Returns "HEADTAIL" / "DISULFIDE" / "ISOPEPTIDE" / None
    """
    # ── Build the full chain L atom info table (including the cap) ──
    # serial -> (atom_name, res_name, res_num)
    atom_info: dict[int, tuple[str, str, int]] = {}

    for line in lines:
        if not line.startswith("ATOM"):
            continue
        try:
            serial    = int(line[6:11].strip())
            atom_name = line[12:16].strip()
            res_name  = line[17:20].strip()
            chain     = line[21]
            res_num   = int(line[22:26].strip())
        except (ValueError, IndexError):
            continue
        if chain != "L":
            continue
        atom_info[serial] = (atom_name, res_name, res_num)

    if not atom_info:
        return None

    # ── MC independent detection ─────────────────────────────────────
    # MC's CONECT is serial=1 (cap/N-terminus) <-> the backbone C of the
    # last residue. Find all serials of the backbone C of the last
    # residue (max res_num).
    max_res_num = max(rnum for (_, _, rnum) in atom_info.values())
    last_C_serials = {
        s for s, (aname, rname, rnum) in atom_info.items()
        if rnum == max_res_num and aname == "C"
    }

    is_mc = False
    for line in lines:
        if not line.startswith("CONECT"):
            continue
        raw = line.rstrip("\n")
        try:
            atom1 = int(raw[6:11].strip())
        except (ValueError, IndexError):
            continue
        for start in (11, 16, 21, 26):
            chunk = raw[start:start + 5].strip()
            if not chunk:
                continue
            try:
                atom2 = int(chunk)
            except ValueError:
                continue
            # serial=1 <-> backbone C of the last residue (either direction)
            if ((atom1 == 1 and atom2 in last_C_serials) or
                    (atom2 == 1 and atom1 in last_C_serials)):
                is_mc = True
                break
        if is_mc:
            break

    # ── SS/IP detection (serial > 7, cap excluded) ───────────────────
    valid_serials = {s for s in atom_info if s > CAP_MAX_SERIAL}
    cyclic_token  = None

    for line in lines:
        if not line.startswith("CONECT"):
            continue
        raw = line.rstrip("\n")
        try:
            atom1 = int(raw[6:11].strip())
        except (ValueError, IndexError):
            continue
        if atom1 not in valid_serials:
            continue

        name_a, res_a, _ = atom_info[atom1]

        for start in (11, 16, 21, 26):
            chunk = raw[start:start + 5].strip()
            if not chunk:
                continue
            try:
                atom2 = int(chunk)
            except ValueError:
                continue
            if atom2 not in valid_serials:
                continue

            name_b, res_b, _ = atom_info[atom2]

            # ── SS: SG(CYS) <-> SG(CYS) ─────────────────────────────
            if (name_a == "SG" and res_a == "CYS" and
                    name_b == "SG" and res_b == "CYS"):
                return "DISULFIDE"   # highest priority, return immediately

            # ── IP ───────────────────────────────────────────────────
            is_ip = (
                # NZ(LYS) <-> acceptor atom (ASP/ASN/GLU/GLN)
                (name_a == "NZ" and res_a == "LYS" and
                 name_b in IP_ACCEPTOR_ATOMS and res_b in IP_ACCEPTOR_RES)
                or
                (name_b == "NZ" and res_b == "LYS" and
                 name_a in IP_ACCEPTOR_ATOMS and res_a in IP_ACCEPTOR_RES)
                or
                # NZ(LYS) <-> backbone C (any residue)
                (name_a == "NZ" and res_a == "LYS" and name_b == "C")
                or
                (name_b == "NZ" and res_b == "LYS" and name_a == "C")
                or
                # backbone N <-> acceptor atom (ASP/ASN/GLU/GLN)
                (name_a == "N" and
                 name_b in IP_ACCEPTOR_ATOMS and res_b in IP_ACCEPTOR_RES)
                or
                (name_b == "N" and
                 name_a in IP_ACCEPTOR_ATOMS and res_a in IP_ACCEPTOR_RES)
            )
            if is_ip:
                if cyclic_token != "DISULFIDE":
                    cyclic_token = "ISOPEPTIDE"
                continue

        if cyclic_token == "DISULFIDE":
            break

    # ── Final decision (priority: SS > IP > MC) ──────────────────────
    if cyclic_token is not None:
        return cyclic_token   # SS or IP
    if is_mc:
        return "HEADTAIL"
    return None


# ─────────────────────────────────────────────
# Per-entry worker (for multiprocessing)
# ─────────────────────────────────────────────

CYCLIC_TYPE_MAP = {
    "HEADTAIL":   "[MC]",
    "DISULFIDE":  "[SS]",
    "ISOPEPTIDE": "[IP]",
}


def process_one(pdb_id: str) -> tuple[dict | None, str]:
    pdb_path = find_pdb_path(pdb_id)
    if pdb_path is None:
        return None, "missing"

    try:
        with open_pdb(pdb_path) as f:
            lines = f.readlines()
    except Exception:
        return None, "missing"

    seq = parse_chain_L_sequence(lines)
    if seq is None:
        return None, "missing"

    if not all(aa in CANONICAL_AA for aa in seq):
        return None, "noncanonical"

    cyclic_type = detect_cyclic_type(lines)
    if cyclic_type is None:
        return None, "no_cyclic"

    cyclic_token = CYCLIC_TYPE_MAP.get(cyclic_type)
    if cyclic_token is None:
        return None, "no_cyclic"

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

    print(f"[Step 1] Reading {BASIC_TSV}")
    df = pd.read_csv(BASIC_TSV, sep="\t", keep_default_na=False)
    total_raw = len(df)
    print(f"[Step 1] Raw total: {total_raw:,}")

    if DEBUG_LIMIT is not None:
        df = df.head(DEBUG_LIMIT)
        print(f"[Step 1] DEBUG mode: processing only the first {DEBUG_LIMIT:,} rows")

    pdb_ids = df["id"].tolist()

    results          = []
    skipped_missing  = 0
    skipped_nocyclic = 0
    skipped_noncanon = 0
    nocyclic_ids     = []

    print(f"\n[Step 2] Parsing PDB files with {N_WORKERS} CPU workers")
    with mp.Pool(N_WORKERS) as pool:
        for (result, status), pdb_id in zip(
            tqdm(pool.imap(process_one, pdb_ids),
                 total=len(pdb_ids), desc="Step 2", unit="PDB"),
            pdb_ids,
        ):
            if status == "ok":
                results.append(result)
            elif status == "missing":
                skipped_missing += 1
            elif status == "no_cyclic":
                skipped_nocyclic += 1
                nocyclic_ids.append(pdb_id)
            elif status == "noncanonical":
                skipped_noncanon += 1

    print(f"\n[Step 2] Results:")
    print(f"  Kept:                          {len(results):,}")
    print(f"  PDB not found / no sequence:   {skipped_missing:,}")
    print(f"  Cyclization type undetermined: {skipped_nocyclic:,}")
    print(f"  Non-canonical AA:              {skipped_noncanon:,}")
    if nocyclic_ids:
        print(f"  PDBs with undetermined type (first 10): {nocyclic_ids[:10]}")

    if not results:
        print("[ERROR] No sequences passed the filter, please check the paths and format.")
        return

    df_out = pd.DataFrame(results, columns=["id", "cyclic_token", "sequence"])

    # TSV
    tsv_path = os.path.join(OUT_DIR, "cpsea_pdb_sequences.tsv")
    df_out.to_csv(tsv_path, sep="\t", index=False)
    print(f"\n[Step 3] TSV written -> {tsv_path}")

    # Stats report
    stats_path = os.path.join(OUT_DIR, "cpsea_pdb_stats.txt")
    df_out["seq_len"] = df_out["sequence"].str.len()

    with open(stats_path, "w") as f:
        f.write("=== CPSea_PDB Sequence Statistics (Test set 1) ===\n\n")
        f.write(f"Raw total:   {total_raw:,}\n")
        f.write(f"Kept total:  {len(df_out):,}\n\n")

        f.write("-- cyclic_token distribution --\n")
        for token, cnt in df_out["cyclic_token"].value_counts().items():
            pct = cnt / len(df_out) * 100
            f.write(f"  {token}: {cnt:,}  ({pct:.1f}%)\n")

        f.write("\n-- Length distribution (per token) --\n")
        for token in ["[MC]", "[SS]", "[IP]"]:
            sub = df_out[df_out["cyclic_token"] == token]["seq_len"]
            if len(sub) == 0:
                continue
            f.write(f"\n  {token}  (n={len(sub):,})\n")
            f.write(f"    min={sub.min()}  max={sub.max()}  "
                    f"mean={sub.mean():.1f}  median={sub.median():.0f}\n")
            for length, cnt in sub.value_counts().sort_index().items():
                pct = cnt / len(sub) * 100
                f.write(f"    len={length:>3}: {cnt:,}  ({pct:.1f}%)\n")

        if nocyclic_ids:
            f.write("\n-- PDBs with undetermined cyclization type --\n")
            for pid in nocyclic_ids:
                f.write(f"  {pid}\n")

    print(f"[Step 3] Stats report written -> {stats_path}")

    print("\n=== Summary ===")
    print(f"Total sequences: {len(df_out):,}")
    print("\ncyclic_token distribution:")
    for token, cnt in df_out["cyclic_token"].value_counts().items():
        print(f"  {token}: {cnt:,} ({cnt/len(df_out)*100:.1f}%)")
    print(f"\nSequence length: min={df_out['seq_len'].min()}  "
          f"max={df_out['seq_len'].max()}  "
          f"mean={df_out['seq_len'].mean():.1f}")

    print("\nDone.")


if __name__ == "__main__":
    main()
