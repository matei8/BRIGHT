# BRIGHT – Cross-Attention Fusion Network for Building Damage Assessment

## 1. Project Overview

This project implements and evaluates a multimodal deep learning model for building damage assessment using the **BRIGHT dataset**.

The model combines:
- Pre-disaster optical satellite imagery (RGB).
- Post-disaster Synthetic Aperture Radar (SAR) imagery.

The objective is to identify buildings and classify their damage into three categories: intact, damaged, and destroyed.

The proposed architecture uses two independent encoders and bidirectional window-based cross-attention to enable information exchange between optical and SAR features at deeper encoder levels.

**Main characteristics:**
- Dual-encoder architecture.
- Bidirectional cross-attention at encoder levels 4 and 5.
- Window-based attention with an 8 × 8 window size.
- 8 attention heads per direction.
- Shared U-Net decoder.
- 36,922,900 trainable parameters.
- Evaluation using two random seeds: 42 and 43.

## 2. Dataset

The project uses the BRIGHT dataset, which contains paired pre-disaster optical imagery and post-disaster SAR imagery.

### Dataset characteristics

| Property | Value |
|---|---|
| Total image pairs | 4,246 |
| Disaster events | 14 |
| Geographical regions | 23 |
| Image resolution | 1024 × 1024 |
| Optical input | RGB, 3 channels |
| SAR input | 1 channel |
| Segmentation classes | 4 |

### Dataset split

| Split | Number of tiles |
|---|---:|
| Training | 2,918 |
| Validation | 450 |
| Test | 878 |
| **Total** | **4,246** |

### Segmentation classes

| Class | Description |
|---|---|
| Background | Pixels outside buildings |
| Intact | Undamaged buildings |
| Damaged | Partially or moderately damaged buildings |
| Destroyed | Severely damaged or destroyed buildings |

The dataset is stored outside the repository:

```text
~/datasets/BRIGHT/
├── pre-event/
├── post-event/
└── target/
```

The dataset root is specified using the `BRIGHT_DATA_ROOT` environment variable.

## 3. Architecture

### 3.1 Dual-Encoder Design

The network uses two independent encoders:

- The optical encoder receives a 3-channel RGB image.
- The SAR encoder receives a 1-channel SAR image.

Both encoders have the following channel configuration:

```text
[48, 96, 192, 384, 768]
```

Each encoder extracts features independently at five resolution levels.

### 3.2 Multimodal Feature Fusion

The fusion strategy depends on the encoder level.

**First three levels – Feature concatenation**

At levels 1, 2, and 3, optical and SAR features are concatenated along the channel dimension:

```python
fused = torch.cat([optical_features[i], sar_features[i]], dim=1)
```

**Levels 4 and 5 – Bidirectional cross-attention**

At the two deepest levels, the network uses cross-attention in both directions:

- Optical features query SAR features.
- SAR features query optical features.

The two resulting feature representations are concatenated and passed to the decoder.

This allows each modality to incorporate contextual information from the other modality.

### 3.3 Window-Based Cross-Attention

The cross-attention module is implemented in `architecture/cross_attention.py` using the `WindowCrossAttention` class.

Its main configuration is:

| Parameter | Value |
|---|---:|
| Number of attention heads | 8 |
| Window size | 8 × 8 |
| Attention type | Scaled dot-product attention |
| Query normalization | LayerNorm |
| Context normalization | LayerNorm |

The module receives two feature maps:

- Query features.
- Context features.

Both feature maps are converted from channel-first format `(B, C, H, W)` to channel-last format `(B, H, W, C)` before attention is applied.

#### Attention projections

The module uses four linear projections:

- `q_proj` – generates query representations.
- `k_proj` – generates key representations.
- `v_proj` – generates value representations.
- `out_proj` – projects the attention output.

Separate LayerNorm operations are applied to the query and context features before projection.

#### Window partitioning

Feature maps are divided into non-overlapping local windows of size 8 × 8.

If the height or width is not divisible by the window size, padding is applied before partitioning. After attention and reconstruction, the padded regions are removed so that the output retains the original spatial dimensions.

#### Scaled dot-product attention

Attention is computed using PyTorch's `torch.nn.functional.scaled_dot_product_attention`:

```python
F.scaled_dot_product_attention(q, k, v)
```

The attended features are projected through `out_proj` and added to the original query features through a residual connection:

```python
output = query_features + attended
```

The operation is applied independently in both directions.

### 3.4 Decoder

The fused features from all five encoder levels are passed to the shared `FusionDecoder` used in Variant B.

The decoder produces the final segmentation output with four classes:

- Background
- Intact
- Damaged
- Destroyed

### 3.5 Model Size

The complete network contains:

**36,922,900 trainable parameters.**

## 4. Training Configuration

The model was trained using PyTorch on the university GPU cluster.

### Training hyperparameters

| Parameter | Value |
|---|---:|
| Optimizer | AdamW |
| Learning rate | 0.0001 |
| Weight decay | 0.005 |
| Batch size | 16 |
| Crop size | 640 × 640 |
| Maximum epochs | 275 |
| Random seeds | 42 and 43 |
| Loss function | Cross-Entropy + 0.75 × Lovasz-Softmax |
| Validation frequency | Every 10 epochs |
| Mixed precision | BF16 |

The best checkpoint was selected based on validation mIoU.

### Hardware and execution environment

Training was performed on NVIDIA A100 GPUs using:
- SLURM for job scheduling.
- Apptainer for the containerized environment.
- PyTorch 2.5.1 with CUDA 12.4.

Training was configured to resume from saved checkpoints when jobs reached the cluster wall-time limit.

### Reproducibility

Two independent training runs were performed:

| Run | Random seed | Best validation mIoU |
|---|---:|---:|
| `cross_attention_c_seed42` | 42 | 67.47% |
| `cross_attention_c_seed43` | 43 | 66.89% |

The test results reported below correspond to the best validation checkpoints from each run.

## 5. Experimental Results

### 5.1 Test Set Performance

Both models were evaluated on the official test split containing 878 tiles.

| Metric | Seed 42 | Seed 43 | Mean |
|---|---:|---:|---:|
| mIoU (%) | 65.10 | 64.83 | **64.97** |
| Event mIoU (%) | 49.54 | 49.64 | **49.59** |
| Localization F1 (%) | 88.43 | 87.45 | **87.94** |
| Classification F1 (%) | 71.85 | 71.16 | **71.50** |
| Overall Accuracy (%) | 95.48 | 95.45 | **95.47** |

The model achieves an average test mIoU of **64.97%** and an average localization F1 of **87.94%** across the two runs.

The localization F1 indicates that the network is effective at identifying building regions. The classification F1 is lower, reflecting the additional difficulty of assigning the correct damage category.

### 5.2 Per-Class IoU

The following table presents the IoU for each segmentation class.

| Class | Seed 42 | Seed 43 | Mean |
|---|---:|---:|---:|
| Background | 96.22 | 96.11 | **96.16** |
| Intact | 72.11 | 70.80 | **71.46** |
| Damaged | 38.31 | 39.45 | **38.88** |
| Destroyed | 53.75 | 52.98 | **53.37** |

The strongest performance is obtained for the background and intact classes.

The destroyed class achieves moderate performance, while the damaged class is the most challenging category for the network. This suggests that distinguishing partially damaged buildings from intact or destroyed structures remains difficult.

The damaged-class IoU is also relatively consistent between the two runs, with Seed 43 performing slightly better than Seed 42.

### 5.3 Performance Across Disaster Events

Event-level mIoU provides additional information about the model's generalization across different disaster scenarios.

**Seed 42:**

| Disaster event | mIoU (%) |
|---|---:|
| Turkey earthquake | 49.91 |
| Hawaii wildfire | 50.74 |
| Morocco earthquake | 43.63 |
| Haiti earthquake | 41.39 |
| La Palma volcano | 63.34 |
| Congo volcano | 62.25 |
| Beirut explosion | 56.62 |
| Bata explosion | 41.42 |
| Libya flood | 57.26 |
| Noto earthquake | 36.64 |
| Marshall wildfire | 53.97 |
| Ukraine conflict | 45.00 |
| Myanmar hurricane | 41.85 |
| Mexico hurricane | 49.55 |

The best results for Seed 42 are obtained on La Palma volcano and Congo volcano. Noto earthquake, Haiti earthquake, and Bata explosion are among the most challenging events.

The variation between events indicates that model performance depends on the characteristics of each disaster scenario and the associated imagery.

### 5.4 Performance Across Disaster Types

**Seed 42:**

| Disaster type | mIoU (%) |
|---|---:|
| Earthquake | 49.65 |
| Wildfire | 59.76 |
| Volcano | 63.31 |
| Explosion | 48.50 |
| Flood | 57.26 |
| Conflict | 45.00 |
| Hurricane | 55.16 |

The highest mIoU is obtained for volcanic events, followed by wildfires and floods. Conflict and explosion events are more challenging.

These results should be interpreted with consideration of the number and diversity of events represented in each category.

### 5.5 Consistency Across Random Seeds

The two training runs produce similar overall test performance.

| Metric | Absolute difference |
|---|---:|
| mIoU | 0.26 percentage points |
| Event mIoU | 0.10 percentage points |
| Localization F1 | 0.99 percentage points |
| Classification F1 | 0.70 percentage points |
| Overall Accuracy | 0.03 percentage points |

The small differences in mIoU, event mIoU, and overall accuracy suggest that the model achieves relatively consistent results across these two random seeds.

However, two runs are not sufficient to establish statistical significance or make strong claims about robustness.

## 6. Evaluation Metrics

The experiments use the following metrics:

- **IoU (Intersection over Union):** measures the overlap between predicted and ground-truth regions for each class.
- **mIoU:** mean Intersection over Union across the four segmentation classes.
- **Event mIoU:** evaluates segmentation performance across individual disaster events.
- **Localization F1:** measures building localization performance.
- **Classification F1:** measures building damage classification performance.
- **Overall Accuracy (OA):** measures the proportion of correctly classified pixels.

The per-class IoU values include background, intact, damaged, and destroyed. The reported mIoU is the mean across these four classes.

## 7. Repository Structure

```text
BRIGHT/
├── architecture/
│   ├── __init__.py
│   └── cross_attention.py
├── config/
│   ├── baseline.toml
│   ├── env/
│   │   └── cluster.toml
│   └── seed43.toml
├── scripts/
│   ├── train.py
│   └── test_model_c.py
├── cluster/
│   ├── bright.def
│   └── train.slurm
├── checkpoints/
│   ├── cross_attention_c_seed42/
│   └── cross_attention_c_seed43/
└── results/
    ├── cross_attention_c_seed42/
    └── cross_attention_c_seed43/
```

The exact repository may contain additional configuration, data-loading, evaluation, and utility files.

### Important output files

Each run produces:

```text
results/cross_attention_c_seed42/
├── eval_val_best.json
├── eval_test_best.json
├── metrics.csv
└── run_config.json
```

The same structure is used for Seed 43.

The checkpoint directories contain:

- `best.pth` – checkpoint with the best validation mIoU.
- `last.pth` – most recent training checkpoint, used for resuming training.

## 8. Running the Project

### 8.1 Configure the dataset path

On the cluster:

```bash
export BRIGHT_DATA_ROOT="$HOME/datasets/BRIGHT"
```

### 8.2 Run the model smoke test

Inside the Apptainer environment:

```bash
apptainer exec --nv ~/bright.sif python scripts/test_model_c.py
```

The smoke test checks the model's forward pass, output shape, finite outputs, and gradient computation.

### 8.3 Train with seed 42

```bash
sbatch -p dgxa100 cluster/train.slurm cross_attention_c_seed42 --set train.model=cross_attention
```

### 8.4 Train with seed 43

```bash
sbatch -p dgxa100 cluster/train.slurm cross_attention_c_seed43 --config config/seed43.toml --set train.model=cross_attention
```

### 8.5 Monitor training

```bash
squeue -u "$USER"
```

To inspect a job's output:

```bash
tail -f slurm-bright-JOB_ID.out
```

Replace `JOB_ID` with the corresponding SLURM job ID.

## 9. Conclusions

The Cross-Attention Fusion Network combines optical and SAR information using independent encoders and bidirectional cross-attention at the two deepest feature levels.

The experiments demonstrate that the model achieves:

- An average test mIoU of **64.97%** across two random seeds.
- An average event mIoU of **49.59%**.
- An average localization F1 of **87.94%**.
- An average classification F1 of **71.50%**.
- An average overall accuracy of **95.47%**.

The results show strong building localization performance, while damage classification remains more challenging, particularly for the damaged category.

Performance also varies across disaster events and types, highlighting the difficulty of generalizing across different disaster scenarios.

The two runs produce similar overall results, providing an initial indication of consistency across random seeds. Further experiments with additional seeds and more detailed ablation studies would be useful to better understand the contribution of cross-attention to multimodal feature fusion.

## 10. References

- **BRIGHT Dataset:** Building damage assessment dataset containing paired pre-disaster optical and post-disaster SAR imagery.
- **U-Net:** Convolutional network architecture for image segmentation.
- **PyTorch:** Deep learning framework used for implementation and training.
- **Scaled Dot-Product Attention:** Attention operation used in the cross-attention modules.
