"""
preprocess_cpset_v2.py
===================
Process CPSet data, used as Test set 2 for CycloLM.

Update (v2):
    1. HETATM_IGNORE now includes ACE and NME (terminal capping groups,
       not counted as non-canonical AA)
    2. IP subtype tracking: LYS-ASP / LYS-ASN / LYS-GLU / LYS-GLN / OTHER_IP
       - LYS-ASP: in-distribution (100% of CPSea IP entries are this type)
       - Others: OOD

Pipeline:
    Step 1: Read CPSet_dataset.csv
    Step 2: From {pdb_id}-CP.pdb, extract chain ID, sequence, and
            cyclization type
            - Sequence: only standard 20 AA accepted
            - Non-canonical AA: any ATOM or same-chain HETATM with a
              non-standard res_name -> noncanonical
            - Cyclization type: scan all CONECT records; only bonds where
              both ends are in the cyclic-peptide chain's ATOM records
              count
                SS: SG(CYS) <-> SG(CYS)
                IP: NZ(LYS) <-> {CD,CG,OD1,OD2,OE1,OE2,ND2}(ASP/ASN/GLU/GLN)
                    NZ(LYS) <-> C (any backbone)
                    N (any backbone) <-> {CD,CG,OD1,OD2,OE1,OE2,ND2}(ASP/ASN/GLU/GLN)
                MC: N(min_res) <-> C(max_res)
                Bonds found that don't fit any of the three above
                -> unknown_cyclic (saved separately)
                No cyclization bond found at all -> parse_failed
                (saved separately)
    Step 3: Output:
            cpset_sequences.tsv      -> successfully classified SS/IP/MC
                                         (includes ip_subtype column)
            cpset_mixed_cyclic.tsv   -> multiple cyclization types found
                                         (saved separately, for reviewer follow-up)
            cpset_unknown_cyclic.tsv -> a bond was found but its type is
                                         unknown (includes atom info)
            cpset_parse_failed.tsv   -> no cyclization bond found at all
            cpset_stats.txt          -> stats report (includes IP subtype
                                         distribution)

Run directly:
    python preprocess_cpset_v2.py
"""

import os
from pathlib import Path

import pandas as pd
from tqdm import tqdm


# ─────────────────────────────────────────────
# Parameters
# ─────────────────────────────────────────────

CSV_PATH   = "data/raw/CPSet/CPSet_dataset.csv"
CP_PDB_DIR = "data/raw/CPSet/CPSet_data/data"
OUT_DIR    = "data/processed/CPSet"

DEBUG_LIMIT = None   # set an integer for a quick test run, None = full run


# ─────────────────────────────────────────────
# Constants
# ─────────────────────────────────────────────

AA3TO1 = {
    "ALA": "A", "ARG": "R", "ASN": "N", "ASP": "D", "CYS": "C",
    "GLN": "Q", "GLU": "E", "GLY": "G", "HIS": "H", "ILE": "I",
    "LEU": "L", "LYS": "K", "MET": "M", "PHE": "F", "PRO": "P",
    "SER": "S", "THR": "T", "TRP": "W", "TYR": "Y", "VAL": "V",
}

# HETATM res_name values to ignore (water, common ions, terminal capping
# groups; not counted as non-canonical AA).
# v2 adds: ACE (N-terminal acetylation), NME (C-terminal N-methylamide)
HETATM_IGNORE = {"HOH", "WAT", "H2O", "DOD", "ACE", "NME"}

# IP acceptor atoms and residues
IP_ACCEPTOR_ATOMS = {"CG", "CD", "OD1", "OD2", "OE1", "OE2", "ND2"}
IP_ACCEPTOR_RES   = {"ASP", "ASN", "GLU", "GLN"}

# IP subtype classification
IN_DIST_IP = {"LYS-ASP"}
OOD_IP     = {"LYS-ASN", "LYS-GLU", "LYS-GLN", "OTHER_IP"}


# ─────────────────────────────────────────────
# Step 2: parse sequence and cyclization type from the CP PDB
# ─────────────────────────────────────────────

def parse_cp_pdb(pdb_id: str):
    """
    Parse sequence and cyclization type from {pdb_id}-CP.pdb.

    Returns (sequence, cyclic_token, ip_subtype, status, bond_info)
    status:
        "ok"              -> successfully classified as SS/IP/MC
        "not_found"       -> PDB file not found
        "no_aa"           -> no standard amino acids
        "noncanonical"    -> contains a non-canonical AA
        "mixed_cyclic"    -> multiple cyclization types found
        "unknown_cyclic"  -> a bond was found but doesn't fit SS/IP/MC
        "parse_failed"    -> no cyclization bond found at all

    ip_subtype (only set when cyclic_token == "[IP]", otherwise None):
        LYS-ASP   -> in-distribution
        LYS-ASN   -> OOD
        LYS-GLU   -> OOD
        LYS-GLN   -> OOD
        OTHER_IP  -> OOD (backbone N or backbone C involved in an
                     atypical ring topology)
    """
    cp_path = os.path.join(
        CP_PDB_DIR, pdb_id.lower(), f"{pdb_id.lower()}-CP.pdb"
    )
    if not os.path.exists(cp_path):
        return None, None, None, "not_found", None

    with open(cp_path, "r", encoding="utf-8", errors="ignore") as f:
        lines = f.readlines()

    # ── First pass: build the atom info table, identify the chain, and
    #    flag non-canonical AA ──────────────────────────────────────────
    seen_chain = None
    res_seen   = {}
    atom_info: dict[int, tuple[str, str, int, str]] = {}
    # atom_serial -> (atom_name, res_name, res_num, chain)

    for line in lines:
        record = line[:6].strip()
        if record not in ("ATOM", "HETATM"):
            continue
        try:
            atom_serial = int(line[6:11].strip())
            atom_name   = line[12:16].strip()
            res_name    = line[17:20].strip()
            chain       = line[21]
            res_num     = int(line[22:26].strip())
        except (ValueError, IndexError):
            continue

        atom_info[atom_serial] = (atom_name, res_name, res_num, chain)

        if record == "ATOM":
            if seen_chain is None:
                seen_chain = chain
            if chain != seen_chain:
                continue
            if res_num not in res_seen:
                one = AA3TO1.get(res_name)
                if one is None:
                    return None, None, None, "noncanonical", None
                res_seen[res_num] = one
        else:  # HETATM
            if seen_chain is not None and chain == seen_chain:
                if res_name not in AA3TO1 and res_name not in HETATM_IGNORE:
                    return None, None, None, "noncanonical", None

    if not res_seen:
        return None, None, None, "no_aa", None

    sequence    = "".join(res_seen[k] for k in sorted(res_seen))
    min_res_num = min(res_seen)
    max_res_num = max(res_seen)

    # Only the serial set from ATOM records (HETATM does not participate
    # in cyclization-bond detection)
    atom_serials_in_chain = set()
    for line in lines:
        if line[:4] != "ATOM":
            continue
        try:
            s  = int(line[6:11])
            ch = line[21]
        except (ValueError, IndexError):
            continue
        if ch == seen_chain:
            atom_serials_in_chain.add(s)

    # ── Second pass: parse CONECT ──────────────────────────────────────
    found_ss     = False
    found_mc     = False
    ip_subtype   = None   # None = IP not found
    unknown_bond = None

    for line in lines:
        if not line.startswith("CONECT"):
            continue
        raw = line.rstrip("\n")
        try:
            atom1 = int(raw[6:11].strip())
        except (ValueError, IndexError):
            continue
        if atom1 not in atom_serials_in_chain:
            continue

        info1 = atom_info.get(atom1)
        if info1 is None:
            continue
        name_a, res_a, resnum_a, _ = info1

        for start in (11, 16, 21, 26):
            chunk = raw[start:start + 5].strip()
            if not chunk:
                continue
            try:
                atom2 = int(chunk)
            except ValueError:
                continue
            if atom2 not in atom_serials_in_chain:
                continue

            info2 = atom_info.get(atom2)
            if info2 is None:
                continue
            name_b, res_b, resnum_b, _ = info2

            # ── SS ───────────────────────────────────────────────────
            if (name_a == "SG" and res_a == "CYS" and
                    name_b == "SG" and res_b == "CYS"):
                found_ss = True
                continue

            # ── IP: determine subtype ──────────────────────────────────
            # NZ(LYS) <-> acceptor sidechain (ASP/ASN/GLU/GLN)
            if (name_a == "NZ" and res_a == "LYS" and
                    name_b in IP_ACCEPTOR_ATOMS and res_b in IP_ACCEPTOR_RES):
                candidate = f"LYS-{res_b}"
                if ip_subtype is None:
                    ip_subtype = candidate
                continue

            if (name_b == "NZ" and res_b == "LYS" and
                    name_a in IP_ACCEPTOR_ATOMS and res_a in IP_ACCEPTOR_RES):
                candidate = f"LYS-{res_a}"
                if ip_subtype is None:
                    ip_subtype = candidate
                continue

            # NZ(LYS) <-> backbone C, or backbone N <-> acceptor sidechain
            is_other_ip = (
                (name_a == "NZ" and res_a == "LYS" and name_b == "C")
                or (name_b == "NZ" and res_b == "LYS" and name_a == "C")
                or (name_a == "N" and
                    name_b in IP_ACCEPTOR_ATOMS and res_b in IP_ACCEPTOR_RES)
                or (name_b == "N" and
                    name_a in IP_ACCEPTOR_ATOMS and res_a in IP_ACCEPTOR_RES)
            )
            if is_other_ip:
                if ip_subtype is None:
                    ip_subtype = "OTHER_IP"
                continue

            # ── MC: backbone N(min_res) <-> backbone C(max_res) ────────
            is_mc = (
                (name_a == "N" and resnum_a == min_res_num and
                 name_b == "C" and resnum_b == max_res_num)
                or
                (name_b == "N" and resnum_b == min_res_num and
                 name_a == "C" and resnum_a == max_res_num)
            )
            if is_mc:
                found_mc = True
                continue

            # ── Unknown cyclization bond ─────────────────────────────
            if (unknown_bond is None and
                    not name_a.startswith("H") and
                    not name_b.startswith("H")):
                unknown_bond = {
                    "atom1":        atom1,
                    "atom1_name":   name_a,
                    "atom1_res":    res_a,
                    "atom1_resnum": resnum_a,
                    "atom2":        atom2,
                    "atom2_name":   name_b,
                    "atom2_res":    res_b,
                    "atom2_resnum": resnum_b,
                }

    # ── Final decision ────────────────────────────────────────────────
    found_types = []
    if found_ss:          found_types.append("[SS]")
    if ip_subtype is not None: found_types.append("[IP]")
    if found_mc:          found_types.append("[MC]")

    # Multiple cyclization types
    if len(found_types) > 1:
        return sequence, None, ip_subtype, "mixed_cyclic", {
            "cyclic_tokens": ",".join(found_types)
        }

    # Single cyclization type
    if len(found_types) == 1:
        token = found_types[0]
        return sequence, token, ip_subtype if token == "[IP]" else None, "ok", None

    # Unknown cyclization bond
    if unknown_bond is not None:
        return sequence, None, None, "unknown_cyclic", unknown_bond

    return sequence, None, None, "parse_failed", None


# ─────────────────────────────────────────────
# Main
# ─────────────────────────────────────────────

def main():
    Path(OUT_DIR).mkdir(parents=True, exist_ok=True)

    # ── Step 1: read CSV ────────────────────────────────────────────────
    print(f"[Step 1] Reading {CSV_PATH}")
    df_csv    = pd.read_csv(CSV_PATH, keep_default_na=False)
    total_raw = len(df_csv)
    print(f"  Raw total: {total_raw}")

    if DEBUG_LIMIT is not None:
        df_csv = df_csv.head(DEBUG_LIMIT)
        print(f"  DEBUG mode: processing only the first {DEBUG_LIMIT} rows")

    pdb_ids      = df_csv["PDB"].tolist()
    affinity_map = dict(zip(df_csv["PDB"], df_csv["Binding affinity (Kcal/mol)"]))

    # ── Step 2: parse CP PDB ───────────────────────────────────────────
    print(f"\n[Step 2] Parsing CP PDB files")

    results         = []   # successful SS/IP/MC
    mixed_results   = []   # multiple cyclization types
    unknown_results = []   # unknown_cyclic
    failed_results  = []   # parse_failed

    n_not_found = 0
    n_no_aa     = 0
    n_noncanon  = 0

    for pdb_id in tqdm(pdb_ids, desc="Step 2", unit="PDB"):
        seq, cyclic_token, ip_sub, status, bond_info = parse_cp_pdb(pdb_id)

        if status == "not_found":
            n_not_found += 1
        elif status == "no_aa":
            n_no_aa += 1
        elif status == "noncanonical":
            n_noncanon += 1
        elif status == "mixed_cyclic":
            mixed_results.append({
                "id":               pdb_id,
                "cyclic_tokens":    bond_info["cyclic_tokens"],
                "ip_subtype":       ip_sub if ip_sub else "NA",
                "sequence":         seq,
                "binding_affinity": affinity_map.get(pdb_id, ""),
            })
        elif status == "unknown_cyclic":
            unknown_results.append({
                "id":       pdb_id,
                "sequence": seq,
                **bond_info,
            })
        elif status == "parse_failed":
            failed_results.append({
                "id":       pdb_id,
                "sequence": seq if seq else "",
            })
        else:  # ok
            results.append({
                "id":               pdb_id,
                "cyclic_token":     cyclic_token,
                "ip_subtype":       ip_sub if ip_sub else "NA",
                "sequence":         seq,
                "binding_affinity": affinity_map.get(pdb_id, ""),
            })

    print(f"\n  Success (SS/IP/MC):     {len(results)}")
    print(f"  Multiple cyclization:   {len(mixed_results)}")
    print(f"  PDB not found:          {n_not_found}")
    print(f"  Non-amino-acid cycle:   {n_no_aa}")
    print(f"  Non-canonical AA:       {n_noncanon}")
    print(f"  Unknown cyclization:    {len(unknown_results)}")
    print(f"  Parse failed:           {len(failed_results)}")

    # ── Step 3: output ──────────────────────────────────────────────────
    df_out   = pd.DataFrame(results)
    tsv_path = os.path.join(OUT_DIR, "cpset_sequences.tsv")
    df_out.to_csv(tsv_path, sep="\t", index=False)
    print(f"\n[Step 3] cpset_sequences.tsv -> {tsv_path}")

    if mixed_results:
        df_mix = pd.DataFrame(mixed_results)
        mix_path = os.path.join(OUT_DIR, "cpset_mixed_cyclic.tsv")
        df_mix.to_csv(mix_path, sep="\t", index=False)
        print(f"         cpset_mixed_cyclic.tsv -> {mix_path}")

    if unknown_results:
        df_unk   = pd.DataFrame(unknown_results)
        unk_path = os.path.join(OUT_DIR, "cpset_unknown_cyclic.tsv")
        df_unk.to_csv(unk_path, sep="\t", index=False)
        print(f"         cpset_unknown_cyclic.tsv -> {unk_path}")

    if failed_results:
        df_fail   = pd.DataFrame(failed_results)
        fail_path = os.path.join(OUT_DIR, "cpset_parse_failed.tsv")
        df_fail.to_csv(fail_path, sep="\t", index=False)
        print(f"         cpset_parse_failed.tsv -> {fail_path}")

    # Stats report
    stats_path = os.path.join(OUT_DIR, "cpset_stats.txt")
    with open(stats_path, "w") as f:
        f.write("=== CPSet Sequence Statistics (Test set 2) ===\n\n")
        f.write(f"Raw total:            {total_raw}\n")
        f.write(f"PDB not found:        {n_not_found}\n")
        f.write(f"Non-amino-acid cycle: {n_no_aa}\n")
        f.write(f"Non-canonical AA:     {n_noncanon}\n")
        f.write(f"Multiple cyclization: {len(mixed_results)}\n")
        f.write(f"Unknown cyclization:  {len(unknown_results)}\n")
        f.write(f"Parse failed:         {len(failed_results)}\n")
        f.write(f"Final output:         {len(results)}\n\n")

        if len(results) > 0:
            f.write("-- cyclic_token distribution --\n")
            for token, cnt in df_out["cyclic_token"].value_counts().items():
                pct = cnt / len(df_out) * 100
                f.write(f"  {token}: {cnt}  ({pct:.1f}%)\n")

            ip_df = df_out[df_out["cyclic_token"] == "[IP]"]
            if len(ip_df) > 0:
                f.write("\n-- IP subtype distribution --\n")
                for st, cnt in ip_df["ip_subtype"].value_counts().items():
                    pct = cnt / len(ip_df) * 100
                    tag = "in-distribution" if st in IN_DIST_IP else "OOD"
                    f.write(f"  {st}: {cnt}  ({pct:.1f}%)  [{tag}]\n")

            f.write("\n-- Length distribution --\n")
            df_out["seq_len"] = df_out["sequence"].str.len()
            for token in ["[MC]", "[SS]", "[IP]"]:
                sub = df_out[df_out["cyclic_token"] == token]["seq_len"]
                if len(sub) == 0:
                    continue
                f.write(f"\n  {token}  (n={len(sub)})\n")
                f.write(f"    min={sub.min()}  max={sub.max()}  "
                        f"mean={sub.mean():.1f}\n")

        if unknown_results:
            f.write("\n-- Unknown cyclization type --\n")
            for r in unknown_results:
                f.write(f"  {r['id']}: {r['atom1_name']}({r['atom1_res']}"
                        f"{r['atom1_resnum']}) <-> "
                        f"{r['atom2_name']}({r['atom2_res']}"
                        f"{r['atom2_resnum']})\n")

        if failed_results:
            f.write("\n-- Parse failed --\n")
            for r in failed_results:
                f.write(f"  {r['id']}\n")

    print(f"         cpset_stats.txt -> {stats_path}")

    # Terminal summary
    print("\n=== Summary ===")
    print(f"Raw total:            {total_raw}")
    print(f"PDB not found:        {n_not_found}")
    print(f"Non-amino-acid cycle: {n_no_aa}")
    print(f"Non-canonical AA:     {n_noncanon}")
    print(f"Multiple cyclization: {len(mixed_results)}")
    print(f"Unknown cyclization:  {len(unknown_results)}")
    print(f"Parse failed:         {len(failed_results)}")
    print(f"Final output:         {len(results)}")

    if len(results) > 0:
        print(f"\ncyclic_token distribution:")
        for token, cnt in df_out["cyclic_token"].value_counts().items():
            print(f"  {token}: {cnt} ({cnt/len(df_out)*100:.1f}%)")

        ip_df = df_out[df_out["cyclic_token"] == "[IP]"]
        if len(ip_df) > 0:
            print(f"\nIP subtype distribution:")
            for st, cnt in ip_df["ip_subtype"].value_counts().items():
                tag = "in-distribution" if st in IN_DIST_IP else "OOD"
                print(f"  {st}: {cnt} ({cnt/len(ip_df)*100:.1f}%)  [{tag}]")

    print("\nDone.")


if __name__ == "__main__":
    main()
