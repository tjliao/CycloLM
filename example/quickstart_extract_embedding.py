"""
quickstart_extract_embedding.py
─────────────────────────────────────────────────────────────────────────────
Minimal example: load a trained CycloLM checkpoint and extract a
sequence-level embedding for a handful of example cyclic peptides.

The embedding is the mean of the model's last-layer hidden states over
the amino acid positions only ([CLS] and the cyclization-type token are
excluded from the average).

Run:
    python quickstart_extract_embedding.py

Requirements:
    - A trained checkpoint (see the README for how to download it)
    - src/model.py and src/dataset.py on the Python path
"""

import sys
from pathlib import Path

import torch

sys.path.append(str(Path(__file__).resolve().parent.parent / "src"))
from model import CycloLM, PAD_IDX, MAX_SEQ_LEN
from dataset import tokenize, pad_and_mask

# ═══════════════════════════════════════════════════════════════════════════
# CONFIG
# ═══════════════════════════════════════════════════════════════════════════

CHECKPOINT = "../script/train/runs/small_warmup-stable-decay/best_model.pt"
MODEL_SIZE = "small"   # must match the checkpoint you loaded
DEVICE     = "cpu"     # "cuda" if you have a GPU available

# A few example sequences, one per cyclization type. Swap these for your
# own sequences, or read them from a tsv with "cyclic_token" and
# "sequence" columns (see data/processed/CPSea/cpsea_sequences.tsv for
# the expected format).
EXAMPLE_SEQUENCES = [
    {"id": "example_mc", "cyclic_token": "[MC]", "sequence": "ARLKPGWQ"},
    {"id": "example_ss", "cyclic_token": "[SS]", "sequence": "CAKLDPGC"},
    {"id": "example_ip", "cyclic_token": "[IP]", "sequence": "KLPGRSD"},
]

# ═══════════════════════════════════════════════════════════════════════════


def load_model(checkpoint_path: str, model_size: str, device: str) -> CycloLM:
    model = CycloLM(model_size=model_size)
    state_dict = torch.load(checkpoint_path, map_location=device, weights_only=True)

    # See quickstart_generate.py for why pos_encoding.pe is excluded here.
    state_dict = {k: v for k, v in state_dict.items() if k != "pos_encoding.pe"}
    model.load_state_dict(state_dict, strict=False)

    model.eval()
    model.to(device)
    return model


@torch.no_grad()
def extract_embeddings(model: CycloLM, examples: list[dict], device: str) -> torch.Tensor:
    """
    Tokenize and pad a batch of examples, then extract mean-pooled
    sequence embeddings using the same tokenizer as training
    (dataset.tokenize / dataset.pad_and_mask).

    Returns a (n_examples, hidden_dim) tensor.
    """
    input_ids_batch = []
    attention_mask_batch = []
    for ex in examples:
        token_ids = tokenize(ex["cyclic_token"], ex["sequence"])
        input_ids, attention_mask = pad_and_mask(token_ids, MAX_SEQ_LEN)
        input_ids_batch.append(input_ids)
        attention_mask_batch.append(attention_mask)

    input_ids = torch.stack(input_ids_batch).to(device)
    attention_mask = torch.stack(attention_mask_batch).to(device)

    return model.get_representations(input_ids, attention_mask)


def main():
    print(f"Loading CycloLM ({MODEL_SIZE}) from {CHECKPOINT} ...")
    model = load_model(CHECKPOINT, MODEL_SIZE, DEVICE)

    print(f"\nExtracting embeddings for {len(EXAMPLE_SEQUENCES)} example sequences...")
    embeddings = extract_embeddings(model, EXAMPLE_SEQUENCES, DEVICE)

    print(f"\nEmbedding shape: {tuple(embeddings.shape)}  "
          f"(n_examples, hidden_dim)\n")
    for ex, emb in zip(EXAMPLE_SEQUENCES, embeddings):
        print(f"  {ex['id']:<12} {ex['cyclic_token']} {ex['sequence']:<12} "
              f"embedding[:5] = {emb[:5].tolist()}")


if __name__ == "__main__":
    main()
