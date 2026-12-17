# DDP-MIL (Dual-Domain Prototype Multiple Instance Learning)

Official implementation of **Rethinking Representation Domains in Multiple Instance Learning for Whole-Slide Image Classification**.

DDP-MIL learns slide-level predictions from precomputed patch embeddings across two representations: the original **feature representation** and a **frequency representation** derived independently for each patch embedding via a one-dimensional orthonormal rFFT. Within each representation, an independently parameterized MIL learner combines a gated-attention bag pathway and a TopK prototype pathway, and all four pathway probabilities are integrated by **unified validation-calibrated linear decision fusion**.

> This repository contains source code only. Patient data, WSI files, extracted features, split files, pretrained encoders, and trained checkpoints are not distributed.

## Highlights

- Dual feature and frequency representations for weakly supervised WSI classification.
- Instance-wise orthonormal rFFT log-power spectrum with adaptive band pooling ($F=256$) and total-energy compensation ($F+1=257$).
- Independently parameterized MIL learners in each representation combining gated-attention bag aggregation ($m=512, q=128$) and TopK class-prototype discrimination ($K=8, \tau=0.2, \rho=0.75$).
- Unified four-pathway validation-calibrated linear probability fusion ($T_w=0.01, w_{\min}=0.01$), guaranteeing at least $1\%$ contribution per pathway without test-label leakage.
- Independent switches for all four pathways (feature bag, feature prototype, frequency bag, frequency prototype) for controlled ablation studies.
- WSI bag-attention and prototype-attention visualization utilities.

## Method overview

For a bag of patch embeddings `X` with shape `[N, d]`:

1. **Feature representation**: Retains the original encoder embeddings $\mathbf{x}_i \in \mathbb{R}^d$ and projects them via `Linear -> LayerNorm -> ReLU` to $m=512$.
2. **Frequency representation**: Applies a one-dimensional orthonormal `rFFT` along each patch embedding's feature dimension, forms the log-power spectrum $\log(1+|z_{i,k}|^2)$, pools into $F=256$ contiguous bands with instance-wise normalization, and appends total log mean-square feature energy $e_i$ to form a fixed $257$-dimensional spectral descriptor.
3. **Dual-pathway learners**: Within each representation, a gated-attention bag pathway and a TopK masked prototype pathway produce four pathway probability vectors $\mathbf{p}_{m}^{(b)}$ ($b\in\{s,f\},\, m\in\{\mathrm{bag},\mathrm{proto}\}$).
4. **Unified four-pathway decision fusion**: Standalone validation AUCs $\mathbf{A}_{\mathrm{val}}$ calibrate four bounded pathway weights $\widetilde{\mathbf{w}}=\operatorname{softmax}(\mathbf{A}_{\mathrm{val}}/T_w)$ and $w_k = w_{\min} + (1 - 4w_{\min})\widetilde{w}_k$ ($T_w=0.01, w_{\min}=0.01$), yielding $\mathbf{p} = \sum_{k} w_k \mathbf{p}_k$. Test labels are never accessed during calibration.

The training objective combines class-weighted cross-entropy on the fused prediction, auxiliary bag- and prototype-pathway cross-entropy losses ($\beta=0.5, \zeta=0.5$), and a prototype diversity regularizer ($\eta=0.05, \delta_{\mathrm{inter}}=0.1, \delta_{\mathrm{intra}}=0.7, \lambda_{\mathrm{intra}}=0.2$).

## Repository layout

```text
DDP-MIL/
|-- model.py                    # DDP-MIL architecture, frequency transform, and four-pathway fusion
|-- data.py                     # Split parsing and feature-bag loading
|-- config.py                   # Dataset metadata (TCGA_RCC, CPTAC, Camelyon16, TCGA_NSCLC)
|-- train.py                    # Training, validation calibration, testing, and metrics
|-- tests/
|   `-- test_model.py           # Forward/backward, calibration, and ablation smoke tests
|-- Vis/
|   |-- common/                 # Shared model, WSI, feature, and heatmap helpers
|   |-- patch_encoder/          # Optional ResNet-50 patch encoder
|   |-- wsi_attention/          # Spatial, frequency, and fused bag heatmaps
|   `-- prototype_attention/    # Prototype heatmaps and similarity matrices
|-- requirements.txt
|-- CITATION.cff
`-- .gitignore
```

## Installation

Python 3.8 or newer is supported; Python 3.10 or newer is recommended.

```bash
git clone https://github.com/lifromzz/DDP-MIL.git
cd DDP-MIL

python -m venv .venv
# Linux/macOS: source .venv/bin/activate
# Windows PowerShell: .venv\Scripts\Activate.ps1

python -m pip install --upgrade pip
pip install -r requirements.txt
```

Install a PyTorch build that matches your CUDA version when using a GPU. CPU execution is supported for unit tests, while full WSI experiments require a CUDA GPU.

For native WSI reading, install the OpenSlide runtime in addition to `openslide-python`. If OpenSlide is unavailable, the visualization code can construct a canvas from extracted patches.

## Data preparation

### Precomputed features

Store one PyTorch file per slide containing either a tensor of shape `[num_patches, feature_dim]` or a dictionary containing that tensor under the key selected by `--stage` (default: `l3`).

```text
data/
`-- TCGA_RCC/
    `-- ssl_BT_r50_level1_256/
        |-- TCGA-A3-3306-01Z-00-DX1.pt
        |-- TCGA-A3-3311-01Z-00-DX1.pt
        `-- ...
```

Built-in feature extractors:

| Feature name | Dimension |
|---|---:|
| `ssl_BT_r50_level1_256` (R50-SSL) | 2048 |
| `ssl_BT_r50_level1_224` (R50-SSL) | 2048 |
| `prov_level1_256` (PGP-SSL / Prov-GigaPath) | 1536 |
| `prov_gigapath_level1_256` | 1536 |
| `ssl_DINO_p16_vit_level1_256` | 384 |

For a custom extractor, pass its name together with `--input-dim`.

### Split files

Every split table must contain:

- `file_name` or `filename`: the slide identifier, without the `.pt` suffix.
- `label`: a zero-based integer class label.

You can store features and split files anywhere and pass `--feature-dir` and `--split-path` without modifying the source code.

## Training and evaluation

Run one TCGA-RCC fold with the paper's default settings ($K=8, \rho=0.75, F=256, T_w=0.01, w_{\min}=0.01$, gradient accumulation over 12 bags):

```bash
python train.py \
  --dataset TCGA_RCC \
  --feature-name ssl_BT_r50_level1_256 \
  --feature-dir /path/to/features \
  --split-path /path/to/Kfold_4_seed0.xlsx \
  --split 0 \
  --device cuda
```

Omit `--split` (or use `--split -1`) to run all configured folds. Supported datasets include `TCGA_RCC`, `CPTAC`, `Camelyon16`, and `TCGA_NSCLC`.

Key paper-default hyperparameters:

```text
--embed-dim 512
--attention-dim 128
--num-prototypes 8
--prototype-temperature 0.2
--prototype-topk-ratio 0.75
--frequency-representation band_magnitude
--num-frequency-bands 256
--fusion-temp 0.01
--fusion-min-weight 0.01
--bag-loss-weight 0.5
--proto-ce-weight 0.5
--proto-push-weight 0.05
--train-batch-size 1
--gradient-accumulation 12
--learning-rate 1e-4
--weight-decay 1e-5
--epochs 100
--patience 20
--selection-metric auc
```

Run `python train.py --help` for the complete CLI reference.

Each split saves:

```text
runs/<dataset>/<feature>/split_<id>/
|-- best.pth
|-- config.json
|-- test_metrics.csv
`-- test_predictions.csv
```

After all splits finish, `summary.csv` aggregates mean and standard deviation of accuracy, macro AUC, macro F1, macro precision, and macro recall for every pathway and fused output.

## Ablation examples

Feature representation only:

```bash
python train.py --dataset TCGA_RCC --split 0 \
  --no-use-frequency-bag --no-use-frequency-proto
```

Frequency representation only:

```bash
python train.py --dataset TCGA_RCC --split 0 \
  --no-use-feature-bag --no-use-feature-proto
```

Frequency representation ablation:

```bash
python train.py --dataset TCGA_RCC --split 0 \
  --frequency-representation magnitude
```

## Visualization

Generate spatial, frequency, and fused bag-level attention heatmaps:

```bash
python Vis/wsi_attention/visualize_wsi.py \
  --slide TCGA-A3-3306-01Z-00-DX1 \
  --dataset-root /path/to/TCGA-RCC \
  --checkpoint runs/TCGA_RCC/ssl_BT_r50_level1_256/split_0/best.pth \
  --config runs/TCGA_RCC/ssl_BT_r50_level1_256/split_0/config.json
```

Generate prototype-attention maps and prototype-similarity matrices:

```bash
python Vis/prototype_attention/visualize_prototypes.py \
  --slide TCGA-A3-3306-01Z-00-DX1 \
  --dataset-root /path/to/TCGA-RCC \
  --checkpoint runs/TCGA_RCC/ssl_BT_r50_level1_256/split_0/best.pth \
  --config runs/TCGA_RCC/ssl_BT_r50_level1_256/split_0/config.json \
  --branch both --pred_only
```

## Tests

```bash
pytest -q
```

The test suite verifies spectral descriptor shapes, paper defaults, four-pathway validation-AUC calibration and linear probability fusion, multi-bag forward/backward passes, and all pathway switches.

## Reproducibility notes

- Random seeds are fixed across Python, NumPy, PyTorch, and CUDA, with deterministic cuDNN execution.
- Model selection, early stopping, and four-pathway fusion calibration use validation AUC only.
- Calibrated pathway fusion weights are stored inside the saved checkpoint and applied unchanged at test time.

## Citation

If this repository supports your research, please cite the associated paper. Citation metadata is provided in `CITATION.cff`.
