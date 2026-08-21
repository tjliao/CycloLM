"""
quickstart_generate.py
─────────────────────────────────────────────────────────────────────────────
Minimal example: load a trained CycloLM checkpoint and generate a few
cyclic peptide sequences.

CycloLM generates unconditionally: every AA position starts as [MASK] and
the model predicts all positions in a single forward pass (no iterative
decoding), sampling only from the 20 standard amino acids.

Run:
    python quickstart_generate.py

Requirements:
    - A trained checkpoint (see the README for how to download it)
    - src/model.py on the Python path
"""

import sys
from pathlib import Path

import torch
import torch.nn.functional as F

sys.path.append(str(Path(__file__).resolve().parent.parent / "src"))
from model import CycloLM, VOCAB, AMINO_ACIDS, PAD_IDX, MASK_IDX, CLS_IDX

# ═══════════════════════════════════════════════════════════════════════════
# CONFIG
# ═══════════════════════════════════════════════════════════════════════════

CHECKPOINT   = "../script/train/runs/small_warmup-stable-decay/best_model.pt"
MODEL_SIZE   = "small"     # must match the checkpoint you loaded
DEVICE       = "cpu"       # "cuda" if you have a GPU available

CYC_TYPE     = "SS"        # "MC" (mainchain), "SS" (disulfide), or "IP" (isopeptide)
LENGTH       = 10          # sequence length in amino acids
NUM_SAMPLES  = 5           # how many sequences to generate
TEMPERATURE  = 1.0
SEED         = 42

# CycloLM was trained on sequences of 5-16 AA. Lengths in this range are
# the most reliable; longer lengths are increasingly out-of-distribution.

# ═══════════════════════════════════════════════════════════════════════════


def load_model(checkpoint_path: str, model_size: str, device: str) -> CycloLM:
    model = CycloLM(model_size=model_size)
    state_dict = torch.load(checkpoint_path, map_location=device, weights_only=True)

    # pos_encoding.pe is a fixed sinusoidal formula with no trainable
    # parameters. The checkpoint stores it at the MAX_SEQ_LEN in effect
    # at training time, which may differ from the current model.py's
    # MAX_SEQ_LEN. Excluding this key lets the model regenerate it at the
    # current size (values for shared positions are identical either way).
    state_dict = {k: v for k, v in state_dict.items() if k != "pos_encoding.pe"}
    model.load_state_dict(state_dict, strict=False)

    model.eval()
    model.to(device)
    return model


@torch.no_grad()
def generate(
    model: CycloLM, cyc_type: str, length: int, num_samples: int,
    temperature: float, device: str,
) -> list[str]:
    """
    Generate `num_samples` sequences for a given cyclization type and length.

    Input format: [CLS] [cyc_type] [MASK] x length
    All positions are predicted in one forward pass; sampling is restricted
    to the 20 standard amino acids (logits for special tokens are dropped
    before softmax).
    """
    aa_idxs = [VOCAB[aa] for aa in AMINO_ACIDS]
    cyc_token_idx = VOCAB[f"[{cyc_type}]"]

    input_ids = torch.tensor(
        [[CLS_IDX, cyc_token_idx] + [MASK_IDX] * length],
        device=device,
    )
    attention_mask = torch.ones_like(input_ids)

    sequences = []
    for _ in range(num_samples):
        logits = model(input_ids, attention_mask)          # (1, 2+length, vocab_size)
        aa_logits = logits[0, 2:, :][:, aa_idxs]            # (length, 20)
        probs = F.softmax(aa_logits / temperature, dim=-1)
        sampled = torch.multinomial(probs, 1).squeeze(-1)   # (length,)
        sequences.append("".join(AMINO_ACIDS[i] for i in sampled.tolist()))

    return sequences


def main():
    torch.manual_seed(SEED)

    print(f"Loading CycloLM ({MODEL_SIZE}) from {CHECKPOINT} ...")
    model = load_model(CHECKPOINT, MODEL_SIZE, DEVICE)

    print(f"\nGenerating {NUM_SAMPLES} sequences "
          f"(cyclization={CYC_TYPE}, length={LENGTH}, temperature={TEMPERATURE})\n")
    sequences = generate(model, CYC_TYPE, LENGTH, NUM_SAMPLES, TEMPERATURE, DEVICE)

    for i, seq in enumerate(sequences, 1):
        print(f"  {i}. {seq}")


if __name__ == "__main__":
    main()
