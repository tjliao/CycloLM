"""
preprocess_cyclicpepedia.py
─────────────────────────────────────────────────────────────────────────────
CycloLM - CyclicPepedia preprocessing script v7

Update (v7):
    1. classify_cyclization now returns a (cyclization_type, ip_subtype) tuple
    2. IP subtype tracking:
         LYS-ASP  -> in-distribution (100% of CPSea IP entries are this type)
         LYS-ASN  -> OOD
         LYS-GLU  -> OOD
         LYS-GLN  -> OOD
         OTHER_IP -> OOD (Ser/Thr/Tyr nucleophile, CO/Eta acceptor,
                     SMILES O-based)
    3. cyclicpepedia_sequences.tsv gains an ip_subtype column (non-IP rows
       are filled with NA)
    4. Stats report gains an IP subtype distribution section

Input (three xlsx files):
  Peptide_basic_info.xlsx
  Peptide_sequence_info.xlsx
  Peptide_structrure_info.xlsx

Output:
  cyclicpepedia_sequences.tsv         main test set (canonical AA only,
                                       cyclization type MC / SS / IP)
  cyclicpepedia_mixed_cyclic.tsv      multiple cyclization types (MC+SS,
                                       MC+IP, etc.)
  cyclicpepedia_unknown_cyclic.tsv    cyclization type undetermined but
                                       passed the canonical-AA filter
  cyclicpepedia_filter_comparison.tsv full comparison table (all entries)
  cyclicpepedia_filtered_out.tsv      entries removed by the canonical-AA
                                       filter

Design principles (v7):
  Amino_acid_chain      -> sequence source + canonical-AA filter (the
                            only filtering layer)
  Tran_amino_acid_chain -> cyclization type determination
  SMILES                 -> only used in Case C to distinguish MC vs IP
"""

import re
import sys
import pandas as pd
from pathlib import Path
from collections import defaultdict

try:
    from rdkit import Chem
except ImportError:
    print("[ERROR] RDKit is not installed. Please run: pip install rdkit")
    sys.exit(1)

# ─────────────────────────────────────────────────────────────────────────────
# Configuration
# ─────────────────────────────────────────────────────────────────────────────

INPUT_DIR  = Path("data/raw/CyclicPepedia")
OUTPUT_DIR = Path("data/processed/CyclicPepedia")

BASIC_FILE  = INPUT_DIR / "Peptide_basic_info.xlsx"
SEQ_FILE    = INPUT_DIR / "Peptide_sequence_info.xlsx"
STRUCT_FILE = INPUT_DIR / "Peptide_structrure_info.xlsx"

IN_DIST_IP = {"LYS-ASP"}
OOD_IP     = {"LYS-ASN", "LYS-GLU", "LYS-GLN", "OTHER_IP"}

# ─────────────────────────────────────────────────────────────────────────────
# Case C SMILES check: distinguish MC vs IP
# ─────────────────────────────────────────────────────────────────────────────

_MC_N = Chem.MolFromSmarts("[NH;R;$([NH][CH,CH2]C(=O))]")

_IP_N_LYS = Chem.MolFromSmarts(
    "[NH;R;$([NH]CCCC);!$([NH]CC(=O));!$([NH][CH,CH2]C(=O))]"
)

_IP_O = Chem.MolFromSmarts("[O;R;!$(OC(=O));!$(O=C)]")

_smiles_cache: dict = {}

def case_c_smiles_type(smiles: str) -> set:
    """
    Case C only: distinguish MC vs IP from the SMILES string.
    Returns a set that may contain 'MC', 'IP_LYS', 'IP_O'.
    """
    if not smiles or pd.isna(smiles):
        return set()

    smiles = str(smiles)
    if smiles in _smiles_cache:
        return _smiles_cache[smiles]

    mol = Chem.MolFromSmiles(smiles)
    if mol is None or mol.GetRingInfo().NumRings() == 0:
        _smiles_cache[smiles] = set()
        return set()

    types = set()

    if _MC_N and mol.HasSubstructMatch(_MC_N):
        for match in mol.GetSubstructMatches(_MC_N):
            for ring in mol.GetRingInfo().AtomRings():
                if match[0] in ring and len(ring) >= 6:
                    types.add("MC")
                    break
            if "MC" in types:
                break

    if _IP_N_LYS and mol.HasSubstructMatch(_IP_N_LYS):
        for match in mol.GetSubstructMatches(_IP_N_LYS):
            for ring in mol.GetRingInfo().AtomRings():
                if match[0] in ring and len(ring) >= 6:
                    types.add("IP_LYS")
                    break
            if "IP_LYS" in types:
                break

    if "IP_LYS" not in types and _IP_O and mol.HasSubstructMatch(_IP_O):
        for match in mol.GetSubstructMatches(_IP_O):
            for ring in mol.GetRingInfo().AtomRings():
                if match[0] in ring and len(ring) >= 6:
                    types.add("IP_O")
                    break
            if "IP_O" in types:
                break

    _smiles_cache[smiles] = types
    return types


# ─────────────────────────────────────────────────────────────────────────────
# Cyclization type determination: from Tran_amino_acid_chain
# ─────────────────────────────────────────────────────────────────────────────

SS_RESIDUES     = {"Cys"}
IP_NUCLEOPHILES = {"Lys", "Ser", "Thr", "Tyr"}
IP_ACCEPTORS    = {"Asp", "Glu", "Asn", "Gln", "CO", "Eta"}

# Acceptors Lys can pair with -> ip_subtype
LYS_ACCEPTOR_SUBTYPE = {
    "Asp": "LYS-ASP",
    "Asn": "LYS-ASN",
    "Glu": "LYS-GLU",
    "Gln": "LYS-GLN",
    "CO":  "OTHER_IP",
    "Eta": "OTHER_IP",
}

TERMINAL_TOKENS = {
    "CO", "Eta", "NH2", "H", "Ac", "NFo",
    "deamino", "CO2H", "NH", "COOH",
}


def parse_tran_chain(chain: str):
    if not chain or pd.isna(chain):
        return None

    chain = str(chain).split("$$")[0].strip()
    chain = re.sub(r"^H-", "", chain)
    chain = re.sub(r"-NH2$", "", chain)
    chain = re.sub(r"^deamino-?", "", chain, flags=re.IGNORECASE)

    raw = chain.split("--")
    real_residues = []
    bond_map = defaultdict(list)

    for pos, res in enumerate(raw):
        res = res.strip()
        if not res:
            continue

        bond_ids = re.findall(r"\((\d+)\)", res)
        clean = re.sub(r"\(\d+\)", "", res).strip()
        clean = re.sub(r"^(DL-|D-|L-|xi)", "", clean)
        clean = re.sub(r"^(NMe-|NFo-|N\(Me\)-)", "", clean, flags=re.IGNORECASE)
        clean = re.sub(r"\([^)]*\)", "", clean).strip()

        is_terminal = clean in TERMINAL_TOKENS or clean.upper() in {
            t.upper() for t in TERMINAL_TOKENS
        }

        if not is_terminal:
            real_residues.append((clean, pos))

        for bid in bond_ids:
            bond_map[bid].append((clean, pos))

    if not real_residues:
        return None
    if not bond_map:
        return None

    head_pos = real_residues[0][1]
    tail_pos  = real_residues[-1][1]

    return real_residues, dict(bond_map), head_pos, tail_pos


def classify_cyclization(tran_chain: str, smiles: str) -> tuple[str, str | None]:
    """
    v7: returns (cyclization_type, ip_subtype)
    ip_subtype is only set when cyclization_type == "IP", otherwise None.

    Case A: both ends are Cys -> SS
    Case B: not a head-tail pair, not Cys
        Lys nucleophile + Asp/Asn/Glu/Gln/CO/Eta acceptor -> IP, subtype
            determined by the acceptor
        Ser/Thr/Tyr nucleophile -> IP, subtype = OTHER_IP
        Otherwise -> skip this bond
    Case C: min_pos == head_pos AND max_pos == tail_pos
        Check SMILES -> MC / IP_LYS (acceptor determined from the head/tail
            of the Tran chain) / IP_O
    """
    parsed = parse_tran_chain(tran_chain)
    if parsed is None:
        return "unknown", None

    real_residues, bond_map, head_pos, tail_pos = parsed
    all_types  = set()
    ip_subtypes = set()

    for bid, endpoints in bond_map.items():
        if len(endpoints) < 2:
            continue

        names     = [ep[0] for ep in endpoints]
        positions = [ep[1] for ep in endpoints]
        min_pos   = min(positions)
        max_pos   = max(positions)

        # ── Case A: SS ────────────────────────────────────────────────
        if all(n in SS_RESIDUES for n in names):
            all_types.add("SS")
            continue

        # ── Case C: head-to-tail ──────────────────────────────────────
        if min_pos == head_pos and max_pos == tail_pos:
            smiles_types = case_c_smiles_type(smiles)
            if "MC" in smiles_types:
                all_types.add("MC")
            if "IP_LYS" in smiles_types:
                all_types.add("IP")
                # Check the head/tail residue of the Tran chain to
                # confirm the acceptor
                head_name = real_residues[0][0]
                tail_name = real_residues[-1][0]
                # head is Lys -> tail is the acceptor
                if head_name == "Lys":
                    subtype = LYS_ACCEPTOR_SUBTYPE.get(tail_name, "OTHER_IP")
                # tail is Lys -> head is the acceptor
                elif tail_name == "Lys":
                    subtype = LYS_ACCEPTOR_SUBTYPE.get(head_name, "OTHER_IP")
                else:
                    subtype = "OTHER_IP"
                ip_subtypes.add(subtype)
            if "IP_O" in smiles_types:
                all_types.add("IP")
                ip_subtypes.add("OTHER_IP")
            if not smiles_types:
                all_types.add("MC")  # conservative default
            continue

        # ── Case B: non-head-tail ─────────────────────────────────────
        has_nucleophile = any(n in IP_NUCLEOPHILES for n in names)
        has_acceptor    = any(n in IP_ACCEPTORS    for n in names)

        if has_nucleophile and has_acceptor:
            all_types.add("IP")
            # find the nucleophile and acceptor ends
            nuc_names = [n for n in names if n in IP_NUCLEOPHILES]
            acc_names = [n for n in names if n in IP_ACCEPTORS]
            for nuc in nuc_names:
                if nuc == "Lys":
                    for acc in acc_names:
                        ip_subtypes.add(LYS_ACCEPTOR_SUBTYPE.get(acc, "OTHER_IP"))
                else:
                    # Ser/Thr/Tyr nucleophile
                    ip_subtypes.add("OTHER_IP")

    if not all_types:
        return "unknown", None

    order = {"MC": 0, "SS": 1, "IP": 2}
    cyc_type = "+".join(sorted(all_types, key=lambda x: order.get(x, 99)))

    # ip_subtype: only returned for a pure IP entry; also returned for
    # mixed entries (for reference)
    final_ip_subtype = None
    if "IP" in all_types:
        if len(ip_subtypes) == 1:
            final_ip_subtype = next(iter(ip_subtypes))
        elif len(ip_subtypes) > 1:
            # Multiple subtypes (multiple IP bonds): prefer
            # in-distribution, otherwise OTHER_IP
            if "LYS-ASP" in ip_subtypes:
                final_ip_subtype = "LYS-ASP"
            else:
                final_ip_subtype = "OTHER_IP"

    return cyc_type, final_ip_subtype


# ─────────────────────────────────────────────────────────────────────────────
# AA sequence: from Amino_acid_chain
# ─────────────────────────────────────────────────────────────────────────────

THREE_TO_ONE = {
    "Ala":"A","Arg":"R","Asn":"N","Asp":"D","Cys":"C",
    "Gln":"Q","Glu":"E","Gly":"G","His":"H","Ile":"I",
    "Leu":"L","Lys":"K","Met":"M","Phe":"F","Pro":"P",
    "Ser":"S","Thr":"T","Trp":"W","Tyr":"Y","Val":"V",
    "xiIle":"I","xiThr":"T","aThr":"T","aIle":"I",
    # backbone-only modifications -> mapped to parent AA
    "Sar":"G","Hyp":"P","4OH-Pro":"P","3OH-Pro":"P",
    "D-Ala":"A","D-Arg":"R","D-Asn":"N","D-Asp":"D","D-Cys":"C",
    "D-Gln":"Q","D-Glu":"E","D-Gly":"G","D-His":"H","D-Ile":"I",
    "D-Leu":"L","D-Lys":"K","D-Met":"M","D-Phe":"F","D-Pro":"P",
    "D-Ser":"S","D-Thr":"T","D-Trp":"W","D-Tyr":"Y","D-Val":"V",
}

NONCANON_NAMES = {
    "Orn","Dab","Dap","Nle","Pen","Aib","Abu",
    "Nva","Hse","bAla","Eta","Put","Leuol","Ileol","Serol","Valol",
    "Dpr","2Nal","1Nal","Bmt","D-Abu","NFo","dhAbu","Bz","Unk","Thz",
    "NMe-Gly","NMe-Ala","NMe-Leu","NMe-Val","NMe-Phe","NMe-Ile",
    "NMe-Trp","NMe-Tyr","NMe-Met","NMe-Ser","NMe-Thr",
    "OAla","OVal","OIle","OLeu","HyVal","Hty","ProC",
}

SEQ_TERMINAL_TOKENS = {
    "CO","Eta","NH2","H","Ac","NFo","deamino","CO2H","NH","COOH",
}


def chain_to_aa_sequence(chain: str) -> str | None:
    if not chain or pd.isna(chain):
        return None

    chain = str(chain).split("$$")[0].strip()
    chain = re.sub(r"^H-", "", chain)
    chain = re.sub(r"-NH2$", "", chain)
    chain = re.sub(r"^deamino-?", "", chain, flags=re.IGNORECASE)

    seq = []
    for res in chain.split("--"):
        res = res.strip()
        if not res:
            continue

        clean = re.sub(r"\(\d+\)", "", res).strip()
        clean = re.sub(r"^(DL-|D-|L-|xi)", "", clean)
        clean = re.sub(r"^(NMe-|NFo-|N\(Me\)-)", "", clean, flags=re.IGNORECASE)
        clean = re.sub(r"\([^)]*\)", "", clean).strip()

        if clean in SEQ_TERMINAL_TOKENS or clean.upper() in {
            t.upper() for t in SEQ_TERMINAL_TOKENS
        }:
            continue
        if clean in THREE_TO_ONE:
            seq.append(THREE_TO_ONE[clean])
        elif clean in NONCANON_NAMES:
            seq.append("X")
        else:
            found = False
            for k, v in THREE_TO_ONE.items():
                if k.upper() == clean.upper():
                    seq.append(v)
                    found = True
                    break
            if not found:
                seq.append("X")

    return "".join(seq) if seq else None


# ─────────────────────────────────────────────────────────────────────────────
# Main
# ─────────────────────────────────────────────────────────────────────────────

def main():
    print("=== CyclicPepedia Preprocessing v7 ===\n")

    print("Loading data...")
    basic_df  = pd.read_excel(BASIC_FILE,  usecols=["CPID","Name"])
    seq_df    = pd.read_excel(SEQ_FILE,    usecols=[
        "CPID","Amino_acid_chain","Tran_amino_acid_chain",
        "Length","Instability","Boman_index","Charge","Aliphatic_index"
    ])
    struct_df = pd.read_excel(STRUCT_FILE, usecols=["CPID","SMILES"])

    df = basic_df.merge(seq_df, on="CPID", how="inner")
    df = df.merge(struct_df, on="CPID", how="left")
    print(f"Total entries: {len(df)}\n")

    # Diagnostics
    amino_bond = df["Amino_acid_chain"].str.contains(r"\(\d+\)", na=False, regex=True)
    tran_bond  = df["Tran_amino_acid_chain"].str.contains(r"\(\d+\)", na=False, regex=True)
    print(f"Amino_acid_chain has bond numbering     : {amino_bond.sum()} / {len(df)}")
    print(f"Tran_amino_acid_chain has bond numbering: {tran_bond.sum()} / {len(df)}\n")

    # ── Sequence source: Amino_acid_chain ────────────────────────────────────
    print("Converting AA sequences from Amino_acid_chain...")
    df["sequence"] = df["Amino_acid_chain"].apply(chain_to_aa_sequence)

    def all_canonical(seq):
        return bool(seq) and not pd.isna(seq) and "X" not in str(seq)

    df["chain_all_canonical"] = df["sequence"].apply(all_canonical)
    print(f"Canonical AA only (pass filter): {df['chain_all_canonical'].sum()} / {len(df)}\n")

    # ── Cyclization type + ip_subtype ─────────────────────────────────────────
    print("Determining cyclization type (v7 logic)...")
    results = df.apply(
        lambda row: classify_cyclization(
            row["Tran_amino_acid_chain"], row["SMILES"]
        ),
        axis=1
    )
    df["cyclization"] = results.apply(lambda x: x[0])
    df["ip_subtype"]  = results.apply(lambda x: x[1] if x[1] else "NA")

    print(df["cyclization"].value_counts().to_string())
    print()

    # IP subtype distribution (pass filter only)
    ip_passed = df[df["chain_all_canonical"] & (df["cyclization"] == "IP")]
    if len(ip_passed) > 0:
        print("IP subtype distribution (pass filter, pure IP):")
        for st, cnt in ip_passed["ip_subtype"].value_counts().items():
            tag = "in-distribution" if st in IN_DIST_IP else "OOD"
            print(f"  {st}: {cnt}  [{tag}]")
        print()

    # ── Length grouping ──────────────────────────────────────────────────────
    df["seq_length"] = df["sequence"].apply(
        lambda s: len(s) if s and not pd.isna(s) else None
    )

    def length_group(n):
        if pd.isna(n): return "unknown"
        n = int(n)
        if n < 5:      return "<5"
        elif n <= 16:  return "5-16"
        else:          return ">16"

    df["length_group"] = df["seq_length"].apply(length_group)

    passed = df[df["chain_all_canonical"]]
    print("Length group (pass filter):")
    print(passed["length_group"].value_counts().sort_index().to_string())
    print()
    print("Cyclization type x length group (pass filter):")
    print(pd.crosstab(passed["cyclization"], passed["length_group"]).to_string())
    print()

    # ── Output ─────────────────────────────────────────────────────────────
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    out_cols = [
        "CPID","Name","sequence","cyclization","ip_subtype",
        "seq_length","length_group","chain_all_canonical",
        "Instability","Boman_index","Charge","Aliphatic_index",
    ]
    rename_map = {
        "CPID":"cpid","Name":"name",
        "Instability":"instability","Boman_index":"boman_index",
        "Charge":"charge","Aliphatic_index":"aliphatic_index",
    }
    full_df = df[out_cols].rename(columns=rename_map)

    # Full comparison table
    p = OUTPUT_DIR / "cyclicpepedia_filter_comparison.tsv"
    full_df.to_csv(p, sep="\t", index=False)
    print(f"Full comparison table -> {p}  ({len(full_df)} entries)")

    # Main test set: pass_filter + single cyclization (MC / SS / IP)
    main_mask = (
        full_df["chain_all_canonical"] &
        full_df["cyclization"].isin(["MC","SS","IP"])
    )
    main_df = full_df[main_mask].drop(columns=["chain_all_canonical"])
    p = OUTPUT_DIR / "cyclicpepedia_sequences.tsv"
    main_df.to_csv(p, sep="\t", index=False)
    print(f"Main test set         -> {p}  ({len(main_df)} entries)")

    # Multiple cyclization
    mixed_mask = (
        full_df["chain_all_canonical"] &
        full_df["cyclization"].str.contains(r"\+", na=False)
    )
    p = OUTPUT_DIR / "cyclicpepedia_mixed_cyclic.tsv"
    full_df[mixed_mask].to_csv(p, sep="\t", index=False)
    print(f"Multiple cyclization   -> {p}  ({full_df[mixed_mask].shape[0]} entries)")

    # unknown
    unknown_mask = (
        full_df["chain_all_canonical"] &
        (full_df["cyclization"] == "unknown")
    )
    p = OUTPUT_DIR / "cyclicpepedia_unknown_cyclic.tsv"
    full_df[unknown_mask].to_csv(p, sep="\t", index=False)
    print(f"Unknown cyclization    -> {p}  ({full_df[unknown_mask].shape[0]} entries)")

    # Entries removed by the filter
    filtered_out_cols = [
        "CPID","Name","sequence","cyclization","ip_subtype",
        "seq_length","length_group",
        "Amino_acid_chain","Tran_amino_acid_chain",
        "Instability","Boman_index","Charge","Aliphatic_index",
    ]
    filtered_df = df[~df["chain_all_canonical"]][filtered_out_cols].rename(columns={
        "CPID":"cpid","Name":"name",
        "Amino_acid_chain":"amino_acid_chain",
        "Tran_amino_acid_chain":"tran_amino_acid_chain",
        "Instability":"instability","Boman_index":"boman_index",
        "Charge":"charge","Aliphatic_index":"aliphatic_index",
    })
    filtered_df = filtered_df.sort_values("cyclization")
    p = OUTPUT_DIR / "cyclicpepedia_filtered_out.tsv"
    filtered_df.to_csv(p, sep="\t", index=False)
    print(f"Entries removed by filter -> {p}  ({len(filtered_df)} entries)")
    print()
    print("Cyclization type distribution among removed entries:")
    print(filtered_df["cyclization"].value_counts().to_string())

    # ── Final summary ─────────────────────────────────────────────────────
    print("\n=== Final Summary ===")
    print("Main test set cyclization type distribution:")
    print(main_df["cyclization"].value_counts().to_string())

    ip_main = main_df[main_df["cyclization"] == "IP"]
    if len(ip_main) > 0:
        print("\nMain test set IP subtype distribution:")
        for st, cnt in ip_main["ip_subtype"].value_counts().items():
            tag = "in-distribution" if st in IN_DIST_IP else "OOD"
            print(f"  {st}: {cnt} ({cnt/len(ip_main)*100:.1f}%)  [{tag}]")

    print()
    print("Main test set length group distribution:")
    print(main_df["length_group"].value_counts().sort_index().to_string())
    print("\nDone.")


if __name__ == "__main__":
    main()
