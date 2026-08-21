# CycloLM

A Transformer-based protein language model trained via masked language
modeling on cyclic peptide sequences. CycloLM supports three cyclization
types — mainchain (MC), disulfide (SS), and isopeptide (IP) — and can be
used both to extract sequence-level representations and to generate new
cyclic peptide sequences.

This repository contains the data-preprocessing pipeline, training code,
and minimal usage examples for CycloLM.

> This repository accompanies a manuscript currently in preparation. A
> citation will be added here once a preprint or publication is available.

## Repository structure

```
CycloLM/
├── data/
│   └── processed/
│       ├── CPSea/                 # training + validation source (2.71M sequences)
│       ├── CPSea_PDB/             # test set 1
│       ├── CPSet/                 # test set 2
│       └── CyclicPepedia/         # test set 3
├── example/
│   ├── quickstart_generate.py             # minimal example: generate sequences
│   └── quickstart_extract_embedding.py    # minimal example: extract embeddings
├── script/
│   ├── preprocess/
│   │   ├── preprocess_cpsea.py
│   │   ├── preprocess_cpsea_pdb.py
│   │   ├── preprocess_cpset.py
│   │   ├── preprocess_cyclicpepedia.py
│   │   ├── check_overlap.py
│   │   └── remove_overlap.py
│   └── train/
│       ├── split_cpsea.py
│       ├── train.py
│       ├── plot-loss.py
│       └── runs/
│           └── small_warmup-stable-decay/
│               ├── best_model.pt      # not tracked by git, see "Pretrained checkpoint" below
│               ├── history.jsonl
│               └── model_config.json
├── src/
│   ├── model.py        # CycloLM architecture
│   └── dataset.py       # PyTorch Dataset + MLM masking logic
├── requirements.txt
├── LICENSE
└── README.md
```

## Installation

```bash
git clone https://github.com/tjliao/CycloLM.git
cd CycloLM
pip install -r requirements.txt
```

Tested with Python 3.10+. `rdkit` and `openpyxl` are only needed if you
plan to re-run `preprocess_cyclicpepedia.py` from the raw CyclicPepedia
Excel files.

## Data

Processed, ready-to-use sequence data for all four databases is included
under `data/processed/`. Each database was reduced to a `(id, cyclic_token,
sequence)` table (see each database's `*_sequences.tsv` file).

`CPSea` (the largest, ~2.71M sequences) is stored compressed as
`cpsea_sequences.tsv.gz`. `split_cpsea.py` (see below) reads this file
directly — pandas detects the `.gz` extension automatically, so no manual
decompression is required. If you'd like a plain-text copy for manual
inspection (`head`, `grep`, etc.), decompress it with:

```bash
gunzip -k data/processed/CPSea/cpsea_sequences.tsv.gz
```

The other three databases (`CPSea_PDB`, `CPSet`, `CyclicPepedia`) are
small enough to be stored uncompressed.

### Regenerating the processed data from raw sources (optional)

The processed `.tsv` files above are already sufficient to reproduce
training. If you want to regenerate them from scratch — e.g. to verify
the extraction logic, or because you've obtained an updated version of a
source database — the scripts under `script/preprocess/` do this:

| Script | Source database | Notes |
|---|---|---|
| `preprocess_cpsea.py` | CPSea | requires the original CPSea PDB structure files and `CPSea_Basic.tsv` |
| `preprocess_cpsea_pdb.py` | CPSea_PDB | same PDB-parsing approach as above |
| `preprocess_cpset.py` | CPSet | requires the original CPSet PDB structure files and `CPSet_dataset.csv` |
| `preprocess_cyclicpepedia.py` | CyclicPepedia | requires the original CyclicPepedia Excel exports; needs `rdkit` |
| `check_overlap.py` | — | checks for sequence overlap between CPSea_PDB, CPSet, and CyclicPepedia |
| `remove_overlap.py` | — | removes the one confirmed overlapping sequence from CPSea_PDB (run after `check_overlap.py`) |

Each script's docstring documents its expected input paths and format.
The raw source databases themselves are not included in this repository
— see the original publications for CPSea, CPSet, and CyclicPepedia to
obtain them. `preprocess_cpsea.py` / `preprocess_cpsea_pdb.py` /
`preprocess_cpset.py` can be run in any order; `check_overlap.py` and
`remove_overlap.py` should be run after `preprocess_cpsea_pdb.py` and
`preprocess_cpset.py` have both completed.

## Reproducing the train/val split

```bash
cd script/train
python split_cpsea.py
```

This performs an 80/20 stratified random split of CPSea (stratified by
cyclization type x sequence length, seed=42), writing `cpsea_train.tsv`
and `cpsea_val.tsv` back into `data/processed/CPSea/`.

## Training

```bash
cd script/train
python train.py
```

Trains the "small" (~33.5M parameter) CycloLM for 150 epochs using a
warmup-stable-decay learning rate schedule. Edit the `CONFIG` dictionary
at the top of `train.py` to change the model size, batch size, epoch
count, or output directory. Outputs (`best_model.pt`, `last_model.pt`,
`model_config.json`, `history.jsonl`) are written to
`script/train/runs/small_warmup-stable-decay/` by default.

To plot the training/validation loss curve after training:

```bash
python plot-loss.py
```

## Pretrained checkpoint

`best_model.pt` (~128MB) is not tracked in this git repository. Download
it from the [Releases page](https://github.com/tjliao/CycloLM/releases)
and place it at:

```
script/train/runs/small_warmup-stable-decay/best_model.pt
```

```bash
wget https://github.com/tjliao/CycloLM/releases/download/<TAG>/best_model.pt \
  -O script/train/runs/small_warmup-stable-decay/best_model.pt
```

(Replace `<TAG>` with the actual release tag once published.)

## Quickstart

Two minimal, self-contained examples are provided under `example/`. Run
them from the repository root so the relative paths resolve correctly:

```bash
# Generate cyclic peptide sequences
python example/quickstart_generate.py

# Extract sequence-level embeddings
python example/quickstart_extract_embedding.py
```

Both scripts load the checkpoint from
`script/train/runs/small_warmup-stable-decay/best_model.pt` by default —
edit the `CHECKPOINT` variable near the top of each file if yours is
somewhere else.

## License

Released under the MIT License — see [LICENSE](LICENSE).
