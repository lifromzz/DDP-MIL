# Visualization

This directory contains two command-line visualization workflows:

- `wsi_attention/visualize_wsi.py` exports feature-domain, frequency-domain, and fused bag-attention heatmaps.
- `prototype_attention/visualize_prototypes.py` exports per-prototype heatmaps, winning-class maps, top patches, and prototype-similarity matrices.

Both commands require a trained checkpoint and its generated `config.json`. See the main repository README for the expected WSI, patch, and feature layout and complete command examples.

OpenSlide is optional when patch images are available. To use `--extract`, set `DBPMIL_ENCODER_WEIGHT` to a compatible BT ResNet-50 checkpoint.
