"""
dataset.py
==========
PyTorch Dataset and MLM masking logic for CycloLM.

Input format (per sequence):
    [CLS] [cyclic_token] AA AA AA ... [PAD] [PAD]
     pos0      pos1      pos2 ...     padded to MAX_SEQ_LEN

Masking strategy:
    - Ratio: 30% (adjusted for short sequences, at least 1 token is masked)
    - Only AA tokens are masked; [CLS], [MC], [SS], [IP], [PAD] are never masked
    - Selected tokens are all replaced with [MASK] (pure-mask strategy)
    - Loss is computed only over the masked positions
"""

import random
import torch
from torch.utils.data import Dataset
import pandas as pd

from model import (
    VOCAB, PAD_IDX, MASK_IDX, CLS_IDX,
    CYCLIC_IDXS, MAX_SEQ_LEN, AMINO_ACIDS
)


# ─────────────────────────────────────────────
# Tokenizer
# ─────────────────────────────────────────────

def tokenize(cyclic_token: str, sequence: str) -> list[int]:
    """
    Convert a cyclization type token and an AA sequence into a list of
    token ids.
    Format: [CLS] [cyclic_token] AA AA AA ...

    Args:
        cyclic_token: "[MC]", "[SS]", or "[IP]"
        sequence:     amino acid sequence string, e.g. "ARLKPGWQ"

    Returns:
        list of token ids, without padding
    """
    ids = [CLS_IDX, VOCAB[cyclic_token]]
    for aa in sequence:
        ids.append(VOCAB[aa])
    return ids


def pad_and_mask(token_ids: list[int], max_len: int = MAX_SEQ_LEN):
    """
    Pad a list of token ids to max_len.

    Returns:
        input_ids:      (max_len,) LongTensor
        attention_mask: (max_len,) LongTensor, 1=real token, 0=padding
    """
    seq_len = len(token_ids)
    assert seq_len <= max_len, \
        f"Sequence length {seq_len} exceeds MAX_SEQ_LEN {max_len}"

    padded = token_ids + [PAD_IDX] * (max_len - seq_len)
    attention_mask = [1] * seq_len + [0] * (max_len - seq_len)

    return (
        torch.tensor(padded,         dtype=torch.long),
        torch.tensor(attention_mask, dtype=torch.long),
    )


# ─────────────────────────────────────────────
# MLM Masking
# ─────────────────────────────────────────────

# Indices of all AA tokens (used for random replacement; we currently use
# pure masking, kept here for potential future use)
AA_IDXS = [VOCAB[aa] for aa in AMINO_ACIDS]

# Token indices that must never be masked
NON_MASKABLE = {PAD_IDX, MASK_IDX, CLS_IDX} | CYCLIC_IDXS

MASK_RATIO = 0.30


def apply_mlm_masking(
    input_ids: torch.Tensor,   # (seq_len,)
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Apply MLM masking to a single sequence.

    Strategy:
        - Only AA tokens are masked (excluding [CLS], [MC][SS][IP], [PAD])
        - Number masked = max(1, round(n_aa x MASK_RATIO))
        - Selected positions are all replaced with [MASK]

    Returns:
        masked_ids:  (seq_len,) input_ids after masking
        labels:      (seq_len,) the real token id at masked positions,
                     -100 everywhere else (the CrossEntropyLoss
                     ignore_index convention)
        mask_positions: (seq_len,) bool tensor, True = masked position
    """
    seq_len = input_ids.size(0)

    # Find all maskable positions (AA tokens)
    maskable_positions = [
        i for i in range(seq_len)
        if input_ids[i].item() not in NON_MASKABLE
    ]

    n_aa     = len(maskable_positions)
    n_mask   = max(1, round(n_aa * MASK_RATIO)) if n_aa > 0 else 0
    n_mask   = min(n_mask, n_aa)  # cannot exceed the total number of AA

    # Randomly select the positions to mask
    selected = random.sample(maskable_positions, n_mask) if n_mask > 0 else []
    selected_set = set(selected)

    # Build masked_ids and labels
    masked_ids = input_ids.clone()
    labels     = torch.full((seq_len,), fill_value=-100, dtype=torch.long)

    for pos in selected:
        labels[pos]     = input_ids[pos]   # record the original token
        masked_ids[pos] = MASK_IDX         # replace with [MASK]

    mask_positions = torch.zeros(seq_len, dtype=torch.bool)
    for pos in selected_set:
        mask_positions[pos] = True

    return masked_ids, labels, mask_positions


# ─────────────────────────────────────────────
# Dataset
# ─────────────────────────────────────────────

class CPSeaDataset(Dataset):
    """
    Dataset used for CycloLM training.

    Reads cpsea_train.tsv or cpsea_val.tsv; MLM masking is applied
    dynamically in each __getitem__ call (masking differs every epoch).

    Args:
        tsv_path:  path to cpsea_train.tsv or cpsea_val.tsv
        max_len:   target padding length, defaults to MAX_SEQ_LEN
    """

    def __init__(self, tsv_path: str, max_len: int = MAX_SEQ_LEN):
        self.max_len = max_len

        df = pd.read_csv(tsv_path, sep="\t", keep_default_na=False)
        required_cols = {"cyclic_token", "sequence"}
        missing = required_cols - set(df.columns)
        if missing:
            raise ValueError(f"TSV is missing columns: {missing}")

        # Filter out sequences longer than max_len ([CLS] + cyclic_token + AA <= max_len)
        df["seq_len"] = df["sequence"].str.len()
        df["token_len"] = df["seq_len"] + 2  # +2 for [CLS] and cyclic_token
        n_before = len(df)
        df = df[df["token_len"] <= max_len].reset_index(drop=True)
        n_after = len(df)
        if n_before != n_after:
            print(f"[Dataset] Filtered out {n_before - n_after:,} over-length sequences "
                  f"({n_after:,} remaining)")

        self.cyclic_tokens = df["cyclic_token"].tolist()
        self.sequences     = df["sequence"].tolist()

        print(f"[Dataset] Loaded {len(self.sequences):,} sequences from {tsv_path}")

    def __len__(self) -> int:
        return len(self.sequences)

    def __getitem__(self, idx: int) -> dict:
        cyclic_token = self.cyclic_tokens[idx]
        sequence     = self.sequences[idx]

        # Tokenize
        token_ids = tokenize(cyclic_token, sequence)

        # Pad
        input_ids, attention_mask = pad_and_mask(token_ids, self.max_len)

        # MLM masking
        masked_ids, labels, mask_positions = apply_mlm_masking(input_ids)

        return {
            "input_ids":      masked_ids,       # (max_len,) after masking
            "attention_mask": attention_mask,   # (max_len,)
            "labels":         labels,           # (max_len,) -100 = ignore
            "mask_positions": mask_positions,   # (max_len,) bool, for stats
        }


# ─────────────────────────────────────────────
# Quick self-test
# ─────────────────────────────────────────────

if __name__ == "__main__":
    import os
    from torch.utils.data import DataLoader

    # ── Tokenize test ──────────────────────────────────────────────
    print("=== Tokenize test ===")
    ids = tokenize("[MC]", "ARLKPGWQ")
    tokens = [k for k, v in VOCAB.items() if v in ids]
    print(f"  Sequence length (incl. CLS+cyclic): {len(ids)}")
    print(f"  token ids: {ids}")

    # ── Masking test ──────────────────────────────────────────────
    print("\n=== Masking test ===")
    input_ids, attn = pad_and_mask(ids)
    masked, labels, mask_pos = apply_mlm_masking(input_ids)

    id_to_token = {v: k for k, v in VOCAB.items()}
    original_tokens = [id_to_token[i.item()] for i in input_ids]
    masked_tokens   = [id_to_token[i.item()] for i in masked]

    print(f"  Original: {original_tokens}")
    print(f"  Masked:   {masked_tokens}")
    print(f"  Masked positions: {mask_pos.nonzero(as_tuple=True)[0].tolist()}")
    print(f"  labels (non -100): { {i: labels[i].item() for i in mask_pos.nonzero(as_tuple=True)[0].tolist()} }")

    # ── Dataset test (requires an actual data file) ──────────────────────
    DATA_PATH = "data/processed/CPSea/cpsea_train.tsv"
    if os.path.exists(DATA_PATH):
        print("\n=== Dataset test ===")
        dataset = CPSeaDataset(DATA_PATH)
        loader  = DataLoader(dataset, batch_size=4, shuffle=True, num_workers=0)
        batch   = next(iter(loader))
        print(f"  input_ids shape:      {batch['input_ids'].shape}")
        print(f"  attention_mask shape: {batch['attention_mask'].shape}")
        print(f"  labels shape:         {batch['labels'].shape}")
        n_masked = (batch["labels"] != -100).sum().item()
        print(f"  Masked tokens in this batch: {n_masked}")
    else:
        print(f"\n[Skipping Dataset test] {DATA_PATH} not found")
