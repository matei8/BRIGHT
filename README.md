# BRIGHT – Variant C: Cross-Attention Fusion Network

## 1. Overview

Variant C explores a cross-attention-based multimodal fusion strategy for building damage assessment using the BRIGHT dataset.

The model combines:
- Pre-disaster optical satellite imagery (RGB).
- Post-disaster Synthetic Aperture Radar (SAR) imagery.

The objective is to investigate whether cross-attention can improve the interaction between optical and SAR representations, particularly for identifying damaged and destroyed buildings.

## 2. Architecture

Variant C is based on a two-stream U-Net architecture with bidirectional window-based cross-attention.

### Main components

1. **Optical Encoder**
   - Processes the three-channel optical input.
   - Extracts visual and structural building information.

2. **SAR Encoder**
   - Processes the single-channel SAR input.
   - Extracts information relevant to structural changes and damage.

3. **Cross-Attention Fusion**
   - Applied at the deeper encoder levels.
   - Uses bidirectional attention between optical and SAR feature maps.
   - Allows each modality to incorporate information from the other modality.

4. **Shared U-Net Decoder**
   - Receives concatenated features from the encoder levels.
   - Produces a four-class semantic segmentation map.

### Cross-attention mechanism

Cross-attention is applied at encoder levels 4 and 5, using window-based attention with a window size of 8.

At each selected level:
- Optical features act as queries attending to SAR features.
- SAR features act as queries attending to optical features.
- The attention outputs are combined with their original features through residual connections.
- The refined features are concatenated and passed to the shared decoder.

At the first three encoder levels, the original feature concatenation strategy is retained.

## 3. Model Configuration

| Parameter | Value |
|---|---|
| Architecture | Cross-Attention Fusion Network |
| Optical input channels | 3 |
| SAR input channels | 1 |
| Encoder channels | 48, 96, 192, 384, 768 |
| Attention levels | 4 and 5 |
| Attention type | Bidirectional window-based |
| Window size | 8 |
| Number of classes | 4 |
| Total parameters | 36,922,900 |

## 4. Dataset

The model uses the official BRIGHT `standard_ML` split.

- 4,246 paired image tiles.
- 2,918 training tiles.
- 450 validation tiles.
- Remaining tiles reserved for testing.

Expected directory structure:

```text
BRIGHT/
├── pre-event/
├── post-event/
├── target/
└── splits/
    └── standard_ML/
        ├── train_set.txt
        ├── val_set.txt
        └── test_set.txt
```

The dataset must be downloaded separately.

## 5. Training Configuration

The full training configuration is defined in `config/baseline.toml` and `config/env/cluster.toml`.

| Parameter | Value |
|---|---|
| Model | cross_attention |
| Random seed | 42 |
| Training samples | 800,000 |
| Batch size | 16 |
| Crop size | 640 × 640 |
| Optimizer | AdamW |
| Learning rate | 1e-4 |
| Weight decay | 5e-3 |
| Loss | Cross-Entropy + 0.75 × Lovasz-Softmax |
| Mixed precision | BF16 |
| Hardware | NVIDIA A100 80GB |
| Validation frequency | Every 10 epochs |

The full schedule corresponds to approximately 275 epochs and 50,050 training steps.

## 6. Model Testing

The architecture can be tested using:

```bash
python scripts/test_model_c.py
```

The test verifies:
- Model initialization.
- Forward propagation.
- Output shape.
- Numerical stability.
- Loss computation.
- Backpropagation.
- Gradient validity.

Expected output:

```text
Device: cuda
Output shape: (2, 4, 64, 64)
Output finite: True
Gradients finite: True
Parameters: 36,922,900
VARIANT C TEST PASSED
```

The architecture was successfully tested on:
- CPU.
- Google Colab NVIDIA Tesla T4.
- Politehnica GPU cluster NVIDIA A100 80GB.

## 7. Training on the GPU Cluster

The training job is submitted from the repository root:

```bash
sbatch -p dgxa100 cluster/train.slurm \
    cross_attention_c_seed42 \
    --set train.model=cross_attention
```

The training script supports checkpoint resumption.

To resume an interrupted experiment, submit the same command again. The SLURM script automatically uses `--resume` and loads the latest checkpoint.

Monitor the job:

```bash
squeue -u $USER
```

Monitor training logs:

```bash
tail -f slurm-bright-<JOB_ID>.out
```

## 8. Checkpoints and Experiment Tracking

Training outputs are stored in:

```text
checkpoints/cross_attention_c_seed42/
├── best.pth
└── last.pth
```

- `best.pth`: model checkpoint with the highest validation mIoU.
- `last.pth`: latest completed training state, including optimizer and training progress.

Experiment metrics are stored in:

```text
results/cross_attention_c_seed42/
├── metrics.csv
└── run_config.json
```

The CSV file records training loss and validation metrics, including:
- Validation mIoU.
- Event mIoU.
- Per-class IoU.
- Localization F1.
- Classification F1.
- Overall Accuracy.

## 9. Preliminary Results

The following values represent the best validation checkpoint observed during the current training run.

| Metric | Value |
|---|---:|
| Best validation mIoU | **67.28** |
| Event mIoU | **50.14** |
| Intact IoU | **72.89** |
| Damaged IoU | **39.29** |
| Destroyed IoU | **60.73** |
| Localization F1 | 88.56 |
| Classification F1 | 73.32 |
| Overall Accuracy | 95.60 |

Best validation checkpoint: epoch 240.

**Note:** These are preliminary validation results. The full training run and final test-set evaluation must be completed before reporting final performance.

## 10. Research Motivation

Variant C investigates whether explicit cross-modal feature interaction can improve multimodal damage assessment compared with simple feature concatenation.

The preliminary validation results indicate promising improvements, particularly for the destroyed class.

Further evaluation will investigate:
- Generalization to unseen disaster events.
- Final test-set performance.
- Comparison with the early-fusion and two-stream baselines.
- The effect of cross-attention on individual damage classes.
- Parameter count and computational cost.

## 11. Branch Information

Git branch:

```text
variant-c-cross-attention
```

Architecture implementation:

```text
architecture/cross_attention.py
```

Model registration:

```text
architecture/__init__.py
```

Model test:

```text
scripts/test_model_c.py
```
