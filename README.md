# Variant C – Dual-Encoder U-Net with Bidirectional Cross-Attention

## 1. Overview

Variant C is a multimodal deep learning architecture developed for building damage assessment using the BRIGHT dataset.

The task is to identify buildings and classify their damage levels by combining two complementary remote sensing modalities:

- **Pre-disaster optical imagery:** RGB images containing visual and structural information about buildings before a disaster.
- **Post-disaster SAR imagery:** Synthetic Aperture Radar images providing information about changes and damage after a disaster.

The model performs semantic segmentation into four classes:

1. Background
2. Intact buildings
3. Damaged buildings
4. Destroyed buildings

The main objective of Variant C is to improve multimodal feature interaction by introducing bidirectional cross-attention between the optical and SAR branches at deeper encoder levels.

Unlike simple feature concatenation, cross-attention allows each modality to selectively use information from the other modality.

---

## 2. Dataset

The experiments use the BRIGHT dataset.

| Dataset split | Number of tiles |
|---|---:|
| Training | 2,918 |
| Validation | 450 |
| Test | 878 |
| Total | 4,246 |

Each sample consists of:
- A pre-disaster optical RGB image.
- A post-disaster SAR image.
- A corresponding semantic segmentation mask.

The dataset covers 14 disaster events and 23 geographical regions.

The official train, validation and test splits are used throughout the experiments.

---

## 3. Model Architecture

Variant C follows a dual-encoder U-Net architecture with multimodal feature fusion.

The model contains three main components:

1. Separate optical and SAR encoders.
2. Multimodal feature fusion using concatenation and bidirectional cross-attention.
3. A shared U-Net decoder.

### 3.1. Dual Encoders

The model uses two separate encoder branches:

- **Optical encoder:** processes the three-channel RGB input.
- **SAR encoder:** processes the SAR input independently.

Each encoder extracts hierarchical features at multiple spatial resolutions.

Using separate encoders allows each modality to learn its own representations before the features are combined.

This is important because optical and SAR imagery have different characteristics:

- Optical images provide visible structural and contextual information.
- SAR images provide complementary information about surface changes and damage.

### 3.2. Early and Intermediate Feature Fusion

At the first three encoder levels, features from the two modalities are combined using channel-wise concatenation.

The operation can be represented as:

\[
F_{\text{fused}} =
\operatorname{Concat}(F_{\text{optical}},F_{\text{SAR}})
\]

This approach preserves information from both modalities while keeping the initial fusion mechanism relatively simple.

### 3.3. Bidirectional Cross-Attention

The main architectural contribution of Variant C is the use of bidirectional window-based cross-attention at the two deepest encoder levels (levels 4 and 5).

At these levels, the model has access to more abstract and semantically meaningful representations.

Instead of independently processing the two modalities or simply concatenating their features, cross-attention allows one modality to attend to features from the other modality.

The attention mechanism is applied in both directions:

**Optical-to-SAR attention**

Optical features provide queries, while SAR features provide keys and values:

\[
Q_o = F_oW_Q,\quad
K_s = F_sW_K,\quad
V_s = F_sW_V
\]

\[
A_{o\leftarrow s} =
\operatorname{Softmax}
\left(
\frac{Q_oK_s^T}{\sqrt{d}}
\right)V_s
\]

This allows optical representations to incorporate relevant information from SAR features.

**SAR-to-optical attention**

The reverse interaction is also performed:

\[
Q_s = F_sW_Q,\quad
K_o = F_oW_K,\quad
V_o = F_oW_V
\]

\[
A_{s\leftarrow o} =
\operatorname{Softmax}
\left(
\frac{Q_sK_o^T}{\sqrt{d}}
\right)V_o
\]

This allows SAR representations to incorporate relevant information from optical features.

The two attention directions enable complementary information exchange between the modalities.

### 3.4. Window-Based Attention

Cross-attention is implemented using local windows rather than computing attention globally over the entire feature map.

The window size used is:

\[
8 \times 8
\]

Window-based attention reduces computational complexity and memory consumption compared with global attention.

It also allows the model to focus on local spatial relationships between optical and SAR features.

### 3.5. Shared U-Net Decoder

After multimodal feature fusion, the resulting representations are processed by a shared U-Net decoder.

The decoder progressively restores spatial resolution using hierarchical features and skip connections.

The final prediction is a four-class semantic segmentation map.

### 3.6. Model Complexity

| Property | Value |
|---|---|
| Architecture | Dual-Encoder U-Net |
| Modalities | Optical RGB + SAR |
| Encoder branches | 2 |
| Fusion at levels 1–3 | Feature concatenation |
| Fusion at levels 4–5 | Bidirectional window cross-attention |
| Attention window size | 8 × 8 |
| Decoder | Shared U-Net decoder |
| Output classes | 4 |
| Total parameters | 36,922,900 |

---

## 4. Training Methodology

Both experiments use the same architecture and training configuration. Only the random seed changes.

### 4.1. Loss Function

The model is trained using a combination of Cross-Entropy Loss and Lovasz-Softmax Loss:

\[
L_{\text{total}} =
L_{\text{CE}} + 0.75L_{\text{Lovasz}}
\]

**Cross-Entropy Loss**

Cross-Entropy provides pixel-level classification supervision and encourages correct class predictions.

**Lovasz-Softmax Loss**

Lovasz-Softmax is used to optimize a surrogate of the Intersection over Union (IoU) metric.

Combining the two losses supports both pixel-wise classification and segmentation overlap optimization.

### 4.2. Optimizer

AdamW is used for model optimization.

| Parameter | Value |
|---|---:|
| Optimizer | AdamW |
| Learning rate | 0.0001 |
| Weight decay | 0.005 |
| Batch size | 16 |
| Crop size | 640 × 640 |
| Maximum epochs | 275 |
| Mixed precision | BF16 |
| Random seed | 42 / 43 |

### 4.3. Validation

The model is evaluated on the validation split every 10 epochs.

The validation metrics include:

- Mean Intersection over Union (mIoU).
- Event-level mIoU.
- IoU for individual classes.
- Localization F1.
- Classification F1.
- Overall Accuracy.

The best checkpoint is selected based on validation mIoU.

The final test evaluation uses the best validation checkpoint, rather than automatically using the last training epoch.

---

## 5. Experimental Setup

Training was performed on the university GPU cluster.

The execution environment used:

| Component | Configuration |
|---|---|
| GPU | NVIDIA A100-SXM4-80GB |
| GPU partition | dgxa100 |
| Job scheduler | SLURM |
| Container runtime | Apptainer |
| Deep learning framework | PyTorch |
| Precision | BF16 |
| Environment | `bright.sif` |

The container was used to provide a consistent software environment for training and evaluation.

The dataset was stored separately from the Git repository and accessed through the `BRIGHT_DATA_ROOT` environment variable.

### 5.1. Random Seed Experiments

Two independent runs were performed:

| Experiment | Random seed | Run name |
|---|---:|---|
| Run 1 | 42 | `cross_attention_c_seed42` |
| Run 2 | 43 | `cross_attention_c_seed43` |

All other training parameters were kept unchanged.

### 5.2. Resuming Training

The seed 43 experiment reached the SLURM wall-time limit after epoch 260.

The training script saved the latest checkpoint (`last.pth`), allowing training to resume without repeating the completed epochs.

The experiment was manually resubmitted to the A100 partition using the same run name.

Training resumed from epoch 260 and successfully completed all 275 epochs.

The best checkpoint for seed 43 was selected from epoch 220.

---

## 6. Validation Results

The best validation checkpoints were obtained at different epochs.

| Metric | Seed 42 | Seed 43 |
|---|---:|---:|
| Best epoch | 270 | 220 |
| Best validation mIoU | 67.47% | 66.89% |

The two runs achieved similar validation performance, although seed 42 obtained a slightly higher best validation mIoU.

---

## 7. Test Results

Both best checkpoints were evaluated on the official test split containing 878 tiles.

### 7.1. Overall Performance

| Metric | Seed 42 | Seed 43 | Mean |
|---|---:|---:|---:|
| mIoU | 65.10% | 64.83% | **64.97%** |
| Event mIoU | 49.54% | 49.64% | **49.59%** |
| Localization F1 | 88.43% | 87.45% | **87.94%** |
| Classification F1 | 71.85% | 71.16% | **71.50%** |
| Overall Accuracy | 95.48% | 95.45% | **95.47%** |

### 7.2. Class-wise IoU

| Class | Seed 42 | Seed 43 | Mean |
|---|---:|---:|---:|
| Background | 96.22% | 96.11% | **96.16%** |
| Intact | 72.11% | 70.80% | **71.46%** |
| Damaged | 38.31% | 39.45% | **38.88%** |
| Destroyed | 53.75% | 52.98% | **53.37%** |

### 7.3. Performance Across Random Seeds

The difference in test mIoU between the two runs is approximately 0.26 percentage points.

Seed 42 achieved slightly higher mIoU, localization F1 and classification F1.

Seed 43 achieved a higher IoU for the damaged class.

Overall Accuracy remained almost identical across both runs.

These results indicate preliminary consistency across two different random initializations.

However, two independent runs are not sufficient to establish strong statistical significance.

---

## 8. Interpretation

Variant C combines optical and SAR representations using two different fusion strategies.

At shallower encoder levels, feature concatenation provides a straightforward way to combine modality-specific information.

At deeper levels, bidirectional cross-attention allows the two modalities to exchange more selective semantic information.

The test results show:

- High overall accuracy.
- Strong building localization performance.
- Better IoU for intact buildings than for damaged buildings.
- More moderate performance for damaged buildings.
- Higher IoU for destroyed buildings than for damaged buildings.

The relatively low damaged-class IoU suggests that distinguishing intermediate damage from intact or destroyed buildings remains challenging.

The similar test mIoU values across seeds 42 and 43 suggest that the observed performance is not strongly dependent on a single random initialization.

---

## 9. Output Files

Each experiment has its own results and checkpoints.

### Seed 42

```text
results/cross_attention_c_seed42/
    metrics.csv
    eval_val_best.json
    eval_test_best.json
    run_config.json

checkpoints/cross_attention_c_seed42/
    best.pth
    last.pth
```

### Seed 43

```text
results/cross_attention_c_seed43/
    metrics.csv
    eval_val_best.json
    eval_test_best.json
    run_config.json
    run_config_resume_e261.json

checkpoints/cross_attention_c_seed43/
    best.pth
    last.pth
```

The `best.pth` checkpoint is used for final evaluation.

The `metrics.csv` file contains the training and validation history.

The JSON evaluation files contain the detailed metrics, including per-class, per-event and per-disaster-type results.

---

## 10. Reproducibility

The seed 43 experiment can be launched on the university cluster using:

```bash
export BRIGHT_DATA_ROOT="$HOME/datasets/BRIGHT"

sbatch -p dgxa100 cluster/train.slurm \
  cross_attention_c_seed43 \
  --config config/seed43.toml \
  --set train.model=cross_attention
```

The original configuration remains available in `config/baseline.toml`, while `config/seed43.toml` contains the seed 43 configuration.

For interrupted experiments, the training script supports checkpoint resumption.

---

## 11. Current Status

Variant C has completed training and test evaluation for two independent random seeds.

| Item | Status |
|---|---|
| Architecture implementation | Completed |
| Cross-attention integration | Completed |
| Model smoke tests | Passed |
| Seed 42 training | Completed |
| Seed 43 training | Completed |
| Seed 43 checkpoint resumption | Completed |
| Test evaluation – seed 42 | Completed |
| Test evaluation – seed 43 | Completed |
| Two-seed comparison | Completed |

**Mean test mIoU across the two runs: 64.97%.**

The next step is to compare Variant C with Variants A and B using their corresponding test evaluation results and the same evaluation protocol.
