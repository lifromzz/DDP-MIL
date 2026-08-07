# DualBranchPrototypeMIL

Research implementation of **dual-branch prototype multiple-instance learning with feature-frequency fusion** for whole-slide image (WSI) classification.

The model consumes precomputed patch embeddings. A feature-domain branch learns directly from the embeddings, while a frequency-domain branch builds a complementary spectral view along each embedding vector. Each branch combines bag-level evidence with class-specific prototype evidence, and the final prediction uses validation-calibrated branch weights.

> This repository contains source code only. Patient data, WSI files, extracted features, split files, pretrained encoders, and trained checkpoints are not distributed.

## Highlights

- Dual feature and frequency branches for complementary WSI representations.
- Class-specific prototype tokens with top-k prototype attention.
- Optional gated bag attention in both branches.
- Independent switches for the four bag/prototype paths.
- Validation-only calibration of feature-frequency fusion weights.
- Cross-validation support for TCGA-RCC, CPTAC, TCGA-BRCA, and TCGA-ESCA.
- WSI bag-attention and prototype-attention visualization utilities.

## Method overview

For a bag of patch embeddings `X` with shape `[N, D]`:

1. The **feature branch** projects the original embeddings with `Linear -> LayerNorm -> ReLU`.
2. The **frequency branch** applies an `rFFT` to each embedding along its feature dimension. The default representation pools the log-power spectrum into frequency bands and appends total energy. It does not apply an FFT across the unordered MIL instance axis.
3. Each enabled branch produces bag-level and/or prototype-level class probabilities.
4. Feature and frequency probabilities are fused using weights calibrated on the validation split. Test labels are never used for calibration.

The training objective includes fused cross-entropy, enabled bag-level and prototype-level cross-entropy terms, and an optional prototype diversity regularizer.

## Repository layout

```text
DualBranchPrototypeMIL/
|-- model.py                    # Model and spectral representation
|-- data.py                     # Split parsing and feature-bag loading
|-- config.py                   # Dataset metadata and portable path resolution
|-- train.py                    # Training, validation, testing, and metrics
|-- tests/
|   `-- test_model.py           # Forward/backward and ablation smoke tests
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
git clone https://github.com/<your-account>/DualBranchPrototypeMIL.git
cd DualBranchPrototypeMIL

python -m venv .venv
# Linux/macOS: source .venv/bin/activate
# Windows PowerShell: .venv\Scripts\Activate.ps1

python -m pip install --upgrade pip
pip install -r requirements.txt
```

Install a PyTorch build that matches your CUDA version when using a GPU. CPU execution is supported for small tests, but full WSI experiments normally require a CUDA GPU and substantial memory.

For native WSI reading, install the OpenSlide runtime for your operating system in addition to `openslide-python`. If OpenSlide is unavailable, the visualization code can construct a canvas from extracted patches.

## Data preparation

### Precomputed features

Store one PyTorch file per slide. A file may contain either a tensor of shape `[num_patches, feature_dim]` or a dictionary containing that tensor under the key selected by `--stage` (default: `l3`).

```text
data/
`-- TCGA_RCC/
    `-- ssl_BT_r50_level1_256/
        |-- TCGA-A3-3306-01Z-00-DX1.pt
        |-- TCGA-A3-3311-01Z-00-DX1.pt
        `-- ...
```

The built-in feature dimensions are:

| Feature name | Dimension |
|---|---:|
| `ssl_DINO_p16_vit_level1_256` | 384 |
| `prov_level1_256` | 1536 |
| `prov_gigapath_level1_256` | 1536 |
| `ssl_BT_r50_level1_224` | 2048 |
| `ssl_BT_r50_level1_256` | 2048 |

For a custom extractor, pass its name together with `--input-dim`.

### Split files

Every split table must contain:

- `file_name` or `filename`: the slide identifier, without the `.pt` suffix.
- `label`: a zero-based integer class label.

TCGA-RCC and CPTAC use an Excel workbook with sheets named `train_fold0`, `val_fold0`, `test_fold0`, and so on. TCGA-BRCA and TCGA-ESCA use a directory containing `train_seed0.csv`, `val_seed0.csv`, `test_seed0.csv`, and so on.

The default layout is:

```text
splits/
|-- TCGA_RCC/Kfold_4_seed0.xlsx
|-- CPTAC/Kfold_4_seed0_new.xlsx
|-- TCGA_BRCA/{train,val,test}_seed0.csv
`-- TCGA_ESCA/{train,val,test}_seed0.csv
```

You can keep data anywhere and pass `--feature-dir` and `--split-path`; no source-code edits are required.

## Training and evaluation

Run one TCGA-RCC fold:

```bash
python train.py \
  --dataset TCGA_RCC \
  --feature-name ssl_BT_r50_level1_256 \
  --feature-dir /path/to/features \
  --split-path /path/to/Kfold_4_seed0.xlsx \
  --split 0 \
  --device cuda
```

Omit `--split` (or use `--split -1`) to run all configured folds. The default output directory is `runs/`.

Useful options:

```text
--epochs 100
--selection-metric auc
--num-prototypes 16
--prototype-topk-ratio 0.15
--frequency-representation {band_magnitude,magnitude,real_imag}
--num-frequency-bands 256
--use-bag-attention / --no-use-bag-attention
--use-feature-bag / --no-use-feature-bag
--use-feature-proto / --no-use-feature-proto
--use-frequency-bag / --no-use-frequency-bag
--use-frequency-proto / --no-use-frequency-proto
```

Run `python train.py --help` for the complete interface.

Each split produces:

```text
runs/<dataset>/<feature>/split_<id>/
|-- best.pth
|-- config.json
|-- test_metrics.csv
`-- test_predictions.csv
```

After all requested splits finish, `summary.csv` reports the mean and standard deviation of accuracy, AUC, macro F1, macro precision, and macro recall for every available prediction branch.

## Ablation examples

Feature-domain only:

```bash
python train.py --dataset TCGA_RCC --split 0 \
  --no-use-frequency-bag --no-use-frequency-proto
```

Frequency-domain only:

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

The visualization utilities expect this WSI layout by default:

```text
<dataset-root>/
|-- labels.csv                         # optional
|-- KICH/
|   |-- <slide>.svs
|   |-- Patches/patches_level1_256/<slide>/<index>_<x>_<y>.jpg
|   `-- represention/ssl_BT_r50_level1_256/stage4/<slide>.pt
|-- KIRC/
`-- KIRP/
```

Generate three bag-level heatmaps:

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

To extract patch features on demand, add `--extract` and set the `DBPMIL_ENCODER_WEIGHT` environment variable to the compatible BT ResNet-50 checkpoint.

## Tests

```bash
pytest -q
```

The tests exercise spectral transformations, multi-bag forward/backward passes, and all four feature/frequency bag/prototype switches.

## Reproducibility notes

- Random seeds are applied to Python, NumPy, PyTorch, and CUDA.
- cuDNN benchmarking is disabled and deterministic mode is enabled.
- Checkpoints are selected on the validation metric only.
- Fusion weights are calibrated on validation branch performance and stored in the checkpoint.
- The test split is evaluated once after the best validation checkpoint is restored.
- Missing feature files and bags below `--min-patches` are skipped; a split with no valid slides raises an error.

## Citation

If this repository supports your research, please cite the associated paper after its bibliographic record becomes available. Repository metadata for citation managers is provided in `CITATION.cff`.

## License

No open-source license has been assigned yet. Add a license file before public release if you intend others to reuse or redistribute the code.
