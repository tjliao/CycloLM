"""
model.py
========
CycloLM model architecture: a Transformer Encoder PLM designed
specifically for cyclic peptides.

Vocabulary (27 tokens):
    Standard 20 amino acids: A R N D C Q E G H I L K M F P S T W Y V
    Special function tokens: [PAD] [MASK] [CLS]
    Cyclization type tokens: [MC] [SS] [IP]

Sequence input format:
    [CLS] [MC] A R L K P G W Q [PAD] [PAD] ...
     idx0  idx1 ...

Two versions (controlled by the model_size parameter):
    "small"  : ~35M parameters, for quick validation on RTX 3060
    "base"   : ~85M parameters, for the full training run on A100
"""

import torch
import torch.nn as nn
import math


# ─────────────────────────────────────────────
# Vocabulary
# ─────────────────────────────────────────────

AMINO_ACIDS = list("ACDEFGHIKLMNPQRSTVWY")  # 20 standard AA

SPECIAL_TOKENS = ["[PAD]", "[MASK]", "[CLS]"]
CYCLIC_TOKENS  = ["[MC]", "[SS]", "[IP]"]

ALL_TOKENS = AMINO_ACIDS + SPECIAL_TOKENS + CYCLIC_TOKENS

VOCAB = {token: idx for idx, token in enumerate(ALL_TOKENS)}
# Confirm vocab size = 26
assert len(VOCAB) == 26, f"Vocab size should be 26, got {len(VOCAB)}"

PAD_IDX  = VOCAB["[PAD]"]
MASK_IDX = VOCAB["[MASK]"]
CLS_IDX  = VOCAB["[CLS]"]

# Indices of the cyclization type tokens (never masked)
CYCLIC_IDXS = {VOCAB["[MC]"], VOCAB["[SS]"], VOCAB["[IP]"]}


# ─────────────────────────────────────────────
# Model hyperparameters
# ─────────────────────────────────────────────

MODEL_CONFIGS = {
    "small": {
        "hidden_dim":  480,
        "num_layers":  12,
        "num_heads":   8,
        "ffn_dim":     1920,
    },
    "base": {
        "hidden_dim":  768,
        "num_layers":  12,
        "num_heads":   12,
        "ffn_dim":     3072,
    },
}

# Max sequence length: [CLS] + [cyclic_token] + up to 16 AA + padding = 18
# Set to 20 (originally) for a small margin; currently 100 to leave room
# for longer out-of-distribution sequences during evaluation.
MAX_SEQ_LEN = 20


# ─────────────────────────────────────────────
# Positional Encoding
# ─────────────────────────────────────────────

class SinusoidalPositionalEncoding(nn.Module):
    """
    Standard sinusoidal positional encoding (Vaswani et al. 2017).
    Cyclic peptides have no true "start point", but the cyclization type
    token in the input format already serves as a conditioning signal.
    Positional encoding here helps the model distinguish relative
    positions within the sequence.
    """

    def __init__(self, hidden_dim: int, max_len: int = MAX_SEQ_LEN, dropout: float = 0.1):
        super().__init__()
        self.dropout = nn.Dropout(p=dropout)

        pe = torch.zeros(max_len, hidden_dim)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(
            torch.arange(0, hidden_dim, 2, dtype=torch.float)
            * (-math.log(10000.0) / hidden_dim)
        )
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        pe = pe.unsqueeze(0)  # (1, max_len, hidden_dim)
        self.register_buffer("pe", pe)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (batch, seq_len, hidden_dim)
        x = x + self.pe[:, :x.size(1), :]
        return self.dropout(x)


# ─────────────────────────────────────────────
# CycloLM
# ─────────────────────────────────────────────

class CycloLM(nn.Module):
    """
    CycloLM: a cyclic-peptide-specific Transformer Encoder PLM.

    Args:
        model_size: "small" (~35M, RTX 3060) or "base" (~85M, A100)
        dropout:    dropout rate, default 0.1
    """

    def __init__(self, model_size: str = "small", dropout: float = 0.1):
        super().__init__()

        assert model_size in MODEL_CONFIGS, \
            f"model_size must be 'small' or 'base', got '{model_size}'"

        cfg = MODEL_CONFIGS[model_size]
        self.hidden_dim = cfg["hidden_dim"]
        self.model_size = model_size

        vocab_size = len(VOCAB)

        # Token embedding
        self.token_embedding = nn.Embedding(
            vocab_size, self.hidden_dim, padding_idx=PAD_IDX
        )

        # Positional encoding
        self.pos_encoding = SinusoidalPositionalEncoding(
            self.hidden_dim, max_len=MAX_SEQ_LEN, dropout=dropout
        )

        # Transformer Encoder
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=self.hidden_dim,
            nhead=cfg["num_heads"],
            dim_feedforward=cfg["ffn_dim"],
            dropout=dropout,
            activation="gelu",
            batch_first=True,        # (batch, seq, dim)
            norm_first=True,         # Pre-LN, more stable training
        )
        self.encoder = nn.TransformerEncoder(
            encoder_layer,
            num_layers=cfg["num_layers"],
            enable_nested_tensor=False,
        )

        # MLM prediction head
        # Two layers: Linear -> GELU -> LayerNorm -> Linear (project back
        # to vocab size)
        self.mlm_head = nn.Sequential(
            nn.Linear(self.hidden_dim, self.hidden_dim),
            nn.GELU(),
            nn.LayerNorm(self.hidden_dim),
            nn.Linear(self.hidden_dim, vocab_size),
        )

        self._init_weights()

    def _init_weights(self):
        """Xavier uniform init for linear layers; embeddings use normal(0, 0.02)."""
        for module in self.modules():
            if isinstance(module, nn.Linear):
                nn.init.xavier_uniform_(module.weight)
                if module.bias is not None:
                    nn.init.zeros_(module.bias)
            elif isinstance(module, nn.Embedding):
                nn.init.normal_(module.weight, mean=0.0, std=0.02)
                if module.padding_idx is not None:
                    module.weight.data[module.padding_idx].zero_()

    def forward(
        self,
        input_ids:      torch.Tensor,   # (batch, seq_len)
        attention_mask: torch.Tensor,   # (batch, seq_len), 1=real token, 0=padding
    ) -> torch.Tensor:
        """
        Returns MLM logits, shape: (batch, seq_len, vocab_size).
        """
        # key_padding_mask: True = ignore this position (PyTorch's
        # convention is the opposite of the usual attention_mask convention)
        key_padding_mask = (attention_mask == 0)  # (batch, seq_len)

        # Token embedding + positional encoding
        x = self.token_embedding(input_ids)       # (batch, seq_len, hidden_dim)
        x = self.pos_encoding(x)

        # Transformer encoder
        x = self.encoder(x, src_key_padding_mask=key_padding_mask)

        # MLM head
        logits = self.mlm_head(x)                 # (batch, seq_len, vocab_size)

        return logits

    def get_representations(
        self,
        input_ids:      torch.Tensor,
        attention_mask: torch.Tensor,
    ) -> torch.Tensor:
        """
        Representation extraction: mean-pool the last layer's hidden
        states over all AA tokens.
        Excludes [CLS], the cyclization type token, and [PAD]; only AA
        tokens are averaged.

        Returns shape: (batch, hidden_dim)
        """
        key_padding_mask = (attention_mask == 0)

        x = self.token_embedding(input_ids)
        x = self.pos_encoding(x)
        x = self.encoder(x, src_key_padding_mask=key_padding_mask)
        # x: (batch, seq_len, hidden_dim)

        # Build the AA token mask:
        # exclude [PAD], [MASK], [CLS], and the three cyclization type tokens
        non_aa_ids = {PAD_IDX, MASK_IDX, CLS_IDX} | CYCLIC_IDXS
        aa_mask = torch.ones_like(input_ids, dtype=torch.bool)  # (batch, seq_len)
        for idx in non_aa_ids:
            aa_mask &= (input_ids != idx)

        # Mean: sum over AA positions only, then divide by the AA count
        aa_mask_float = aa_mask.unsqueeze(-1).float()           # (batch, seq_len, 1)
        sum_repr  = (x * aa_mask_float).sum(dim=1)              # (batch, hidden_dim)
        count     = aa_mask_float.sum(dim=1).clamp(min=1e-9)    # (batch, 1)
        mean_repr = sum_repr / count                             # (batch, hidden_dim)

        return mean_repr

    def count_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)


# ─────────────────────────────────────────────
# Quick self-test
# ─────────────────────────────────────────────

if __name__ == "__main__":
    for size in ["small", "base"]:
        model = CycloLM(model_size=size)
        n_params = model.count_parameters()
        print(f"[{size}] Parameters: {n_params:,} ({n_params/1e6:.1f}M)")

        # Simulate a batch: [CLS] [MC] A R L K P G W Q [PAD] [PAD]
        batch_size = 4
        seq_len    = 12
        input_ids      = torch.randint(0, len(VOCAB), (batch_size, seq_len))
        attention_mask = torch.ones(batch_size, seq_len, dtype=torch.long)
        attention_mask[:, -2:] = 0  # last two positions are padding

        logits = model(input_ids, attention_mask)
        print(f"[{size}] logits shape: {logits.shape}")  # (4, 12, 27)

        reprs = model.get_representations(input_ids, attention_mask)
        print(f"[{size}] repr shape:   {reprs.shape}\n")  # (4, hidden_dim)
