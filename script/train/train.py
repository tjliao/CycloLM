"""
train.py
========
CycloLM MLM training script.

Edit CONFIG, then run:
    python train.py

Output (saved under CONFIG["out"]):
    best_model.pt      checkpoint with the lowest val loss
    last_model.pt       checkpoint from the last epoch
    model_config.json  model and training configuration
    history.jsonl       loss / lr / perplexity for every epoch
"""

from __future__ import annotations

import json
import math
import random
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.amp import GradScaler, autocast
from torch.utils.data import DataLoader
from tqdm import tqdm

import sys
sys.path.append(str(Path(__file__).resolve().parent.parent.parent / "src"))
from model import CycloLM, VOCAB
from dataset import CPSeaDataset


# ===========================================================================
# CONFIG
# ===========================================================================

CONFIG = {
    # ── Data ─────────────────────────────────────────────────────────────────
    "train":      "data/processed/CPSea/cpsea_train.tsv",
    "val":        "data/processed/CPSea/cpsea_val.tsv",
    "out":        "./runs/small_warmup-stable-decay",
    "debug_size": None,   # an int (e.g. 1000) for a quick test run, None = full run

    # ── Model ────────────────────────────────────────────────────────────────
    # "small" : ~33.5M parameters, for RTX 3060
    # "base"  : ~85.7M parameters, for A100
    "model_size": "small",
    "dropout":    0.1,

    # ── Training ─────────────────────────────────────────────────────────────
    "epochs":          150,    # total training epochs (fixed, decided from pilot run data)
    "batch_size":      512,
    "eval_batch_size": 512,
    "weight_decay":    0.01,
    "grad_clip":       1.0,

    # ── WSD (Warmup-Stable-Decay) LR schedule ───────────────────────────────
    # epoch 1-warmup_epochs   : warmup (lr_start -> lr, linear)
    # epoch warmup+1-stable   : constant lr (pilot run showed continued
    #                           improvement over this range)
    # epoch stable+1-epochs   : cosine decay (lr -> lr_min)
    "lr":             1e-4,
    "lr_start":       1e-5,   # starting lr for warmup
    "lr_min":         1e-6,   # end-of-decay lr
    "warmup_epochs":  5,
    "stable_epochs":  120,    # end of the constant-lr phase (from pilot run ratio analysis)

    # ── Speed ────────────────────────────────────────────────────────────────
    "mixed_precision": True,  # float16, roughly 1.5-2x faster on RTX 30xx
    "compile":         False, # torch.compile (PyTorch >= 2.0, slower first epoch)

    # ── Misc ─────────────────────────────────────────────────────────────────
    "num_workers": 4,
    "device":      "cuda",
    "seed":        42,
}


# ===========================================================================
# (nothing to edit below this line)
# ===========================================================================


def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


# ---------------------------------------------------------------------------
# Train one epoch
# ---------------------------------------------------------------------------

def train_epoch(
    model, loader, optimizer, scaler,
    device, grad_clip, epoch, use_amp,
) -> float:
    model.train()
    total_loss = total_toks = 0

    pbar = tqdm(loader, desc=f"Epoch {epoch} train",
                leave=False, unit="batch", dynamic_ncols=True)

    for batch in pbar:
        input_ids = batch["input_ids"].to(device)
        attn_mask = batch["attention_mask"].to(device)
        labels    = batch["labels"].to(device)

        optimizer.zero_grad(set_to_none=True)

        with autocast("cuda", enabled=use_amp):
            logits = model(input_ids, attn_mask)
            # logits: (batch, seq_len, vocab_size)
            # labels: (batch, seq_len), -100 = ignored
            loss = nn.functional.cross_entropy(
                logits.view(-1, logits.size(-1)),
                labels.view(-1),
                ignore_index=-100,
            )

        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
        scaler.step(optimizer)
        scaler.update()

        n = (labels != -100).sum().item()
        total_loss += loss.item() * n
        total_toks += n
        pbar.set_postfix(loss=f"{total_loss / max(1, total_toks):.4f}")

    return total_loss / max(1, total_toks)


# ---------------------------------------------------------------------------
# Evaluation: loss + per-token accuracy (only over masked positions)
# ---------------------------------------------------------------------------

@torch.no_grad()
def eval_epoch(
    model, loader, device, desc="eval", use_amp=False,
) -> dict:
    model.eval()
    total_loss    = total_toks = 0
    total_correct = 0

    for batch in tqdm(loader, desc=desc, leave=False,
                      unit="batch", dynamic_ncols=True):
        input_ids = batch["input_ids"].to(device)
        attn_mask = batch["attention_mask"].to(device)
        labels    = batch["labels"].to(device)

        with autocast("cuda", enabled=use_amp):
            logits = model(input_ids, attn_mask)
            loss   = nn.functional.cross_entropy(
                logits.view(-1, logits.size(-1)),
                labels.view(-1),
                ignore_index=-100,
            )

        n = (labels != -100).sum().item()
        total_loss += loss.item() * n
        total_toks += n

        # Per-token MLM accuracy (masked positions only)
        preds   = logits.argmax(dim=-1)          # (batch, seq_len)
        mask    = labels != -100                  # (batch, seq_len)
        total_correct += (preds[mask] == labels[mask]).sum().item()

    avg_loss = total_loss / max(1, total_toks)
    accuracy = total_correct / max(1, total_toks)
    return {
        "loss":     avg_loss,
        "ppl":      math.exp(avg_loss),
        "accuracy": accuracy,
    }


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    cfg = CONFIG
    set_seed(cfg["seed"])

    out_dir = Path(cfg["out"])
    out_dir.mkdir(parents=True, exist_ok=True)

    device  = torch.device(cfg["device"])
    use_amp = cfg["mixed_precision"] and device.type == "cuda"
    print(f"Device: {device}  |  AMP: {use_amp}  |  compile: {cfg['compile']}")

    # ── Data ─────────────────────────────────────────────────────────────────

    print(f"\n[Data] Loading training set: {cfg['train']}")
    train_dataset = CPSeaDataset(cfg["train"])

    print(f"[Data] Loading validation set: {cfg['val']}")
    val_dataset = CPSeaDataset(cfg["val"])

    if cfg["debug_size"] is not None:
        from torch.utils.data import Subset
        train_dataset = Subset(train_dataset, range(cfg["debug_size"]))
        val_dataset   = Subset(val_dataset,   range(max(1, cfg["debug_size"] // 4)))
        print(f"[Data] Debug mode: train={len(train_dataset):,}, val={len(val_dataset):,}")

    dl_train = DataLoader(
        train_dataset,
        batch_size=cfg["batch_size"],
        shuffle=True,
        num_workers=cfg["num_workers"],
        pin_memory=(device.type == "cuda"),
    )
    dl_val = DataLoader(
        val_dataset,
        batch_size=cfg["eval_batch_size"],
        shuffle=False,
        num_workers=cfg["num_workers"],
        pin_memory=(device.type == "cuda"),
    )

    print(f"[Data] train batches: {len(dl_train):,}  |  val batches: {len(dl_val):,}")

    # ── Model ────────────────────────────────────────────────────────────────

    model = CycloLM(model_size=cfg["model_size"], dropout=cfg["dropout"]).to(device)

    if cfg["compile"]:
        print("[Model] torch.compile (the first epoch will be slower)")
        model = torch.compile(model)

    n_params = model.count_parameters()
    print(f"[Model] {cfg['model_size']}  |  Parameters: {n_params:,} ({n_params/1e6:.1f}M)")

    # Save configuration
    with open(out_dir / "model_config.json", "w") as f:
        json.dump({"model_size": cfg["model_size"], "train_config": cfg}, f, indent=2)

    # ── Optimizer / Scheduler / Scaler ───────────────────────────────────────

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=cfg["lr_start"],        # warmup starts from lr_start
        weight_decay=cfg["weight_decay"],
    )
    scaler = GradScaler("cuda", enabled=use_amp)

    # ── Training loop ────────────────────────────────────────────────────────

    best_val_loss = float("inf")
    history       = []

    decay_epochs = cfg["epochs"] - cfg["stable_epochs"]  # length of the cosine decay phase

    print(f"\n[Train] Starting training for {cfg['epochs']} epochs\n"
          f"[Train] WSD schedule: warmup 1-{cfg['warmup_epochs']}, "
          f"stable {cfg['warmup_epochs']+1}-{cfg['stable_epochs']} (lr={cfg['lr']:.0e}), "
          f"decay {cfg['stable_epochs']+1}-{cfg['epochs']} (cosine -> {cfg['lr_min']:.0e})\n")

    for epoch in range(1, cfg["epochs"] + 1):
        t0 = time.time()

        # WSD schedule: warmup -> constant lr -> cosine decay
        if epoch <= cfg["warmup_epochs"]:
            # 1) Warmup: linearly increasing lr
            new_lr = (
                cfg["lr_start"]
                + (cfg["lr"] - cfg["lr_start"]) * epoch / cfg["warmup_epochs"]
            )
        elif epoch <= cfg["stable_epochs"]:
            # 2) Stable: constant lr
            new_lr = cfg["lr"]
        else:
            # 3) Decay: cosine decay -> lr_min
            progress = (epoch - cfg["stable_epochs"]) / decay_epochs
            new_lr = cfg["lr_min"] + 0.5 * (cfg["lr"] - cfg["lr_min"]) * (
                1 + math.cos(math.pi * progress)
            )

        for pg in optimizer.param_groups:
            pg["lr"] = new_lr

        # Train
        train_loss = train_epoch(
            model, dl_train, optimizer, scaler,
            device, cfg["grad_clip"], epoch, use_amp,
        )

        # Val
        val_metrics = eval_epoch(
            model, dl_val, device,
            desc=f"Epoch {epoch} val", use_amp=use_amp,
        )

        current_lr = optimizer.param_groups[0]["lr"]
        elapsed    = time.time() - t0

        row = {
            "epoch":      epoch,
            "train_loss": round(train_loss,              6),
            "val_loss":   round(val_metrics["loss"],     6),
            "val_ppl":    round(val_metrics["ppl"],      4),
            "val_acc":    round(val_metrics["accuracy"], 4),
            "lr":         round(current_lr,              8),
            "elapsed_s":  round(elapsed,                 1),
        }
        print(json.dumps(row))
        history.append(row)

        # Checkpoint
        torch.save(model.state_dict(), out_dir / "last_model.pt")
        if val_metrics["loss"] < best_val_loss:
            best_val_loss = val_metrics["loss"]
            torch.save(model.state_dict(), out_dir / "best_model.pt")
            print(f"  best model saved (val_loss={best_val_loss:.6f})")

    # Save history
    with open(out_dir / "history.jsonl", "w") as f:
        for row in history:
            f.write(json.dumps(row) + "\n")

    # Final summary
    best_row = min(history, key=lambda r: r["val_loss"])
    print(f"\n[Done] Best epoch={best_row['epoch']}  "
          f"val_loss={best_row['val_loss']}  "
          f"val_ppl={best_row['val_ppl']}  "
          f"val_acc={best_row['val_acc']}")
    print(f"[Done] Outputs -> {out_dir}/")


if __name__ == "__main__":
    main()
