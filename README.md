# Abnormal chest X-ray detection with an autoencoder

Computer Vision course project (Project 4, with a denoising extension option).

**Question:** if an autoencoder learns to reconstruct only *normal* chest X-rays,
does its reconstruction error help tell normal images from pneumonia images?

**Data:** [PneumoniaMNIST](https://medmnist.com/) (MedMNIST), 64×64 grayscale,
labels `0 = normal`, `1 = pneumonia`. Downloaded automatically into `data/`.

## Setup

```bash
pip install -r requirements.txt
```

On Google Colab: clone the repo, `cd` into it, run the same command, and use a GPU runtime.

## Run

All commands are run from the repo root.

| Command | What it does |
|---|---|
| `python -m src.data` | Downloads the data and prints how many normal / pneumonia images each split has |
| `python -m src.pca --components 64` | PCA baseline: fits on normal train images, reports test metrics |
| `python -m src.train --epochs 30 --latent-channels 4` | Trains the autoencoder on normal images, reports test metrics |

Results (metrics as JSON, model weights as `.pt`) are written to `results/`.

## Layout

```
src/
  utils.py     shared paths, seed, device
  data.py      loading + normal-only filter            (student A)
  evaluate.py  ROC-AUC, PR-AUC, threshold, sens/spec   (student A)
  pca.py       PCA baseline                            (student A)
  model.py     convolutional autoencoder, scores       (student B)
  train.py     training loop + evaluation              (student B)
notebooks/     exploration and figures
results/       metrics and figures for the report (model weights are not committed)
data/          downloaded dataset (not committed)
```

## Evaluation rules

- The autoencoder and PCA see **only normal** training images.
- The decision threshold is chosen on the **val** split and applied unchanged to **test**.
- Test is used once per final configuration, never for tuning.

## Plan

| Week | Milestone |
|---|---|
| 1 | Proposal: question, data access, examples, scope |
| 2 | Splits, metrics, baseline definition |
| 3 | PCA baseline results |
| 4–5 | Autoencoder working (checkpoint at end of week 4) |
| 6 | Comparison 1: AE vs PCA · Comparison 2: bottleneck size |
| 7 | Error analysis: missed pneumonia, false alarms |
| 8 | Report, demo, submission |
