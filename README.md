# BRIGHT Baseline — U-Net (Variant A)

Clean, from-our-own-code implementation of the early-fusion U-Net baseline for
multimodal building-damage segmentation on the **BRIGHT** dataset (pre-event optical
RGB + post-event SAR → per-pixel `background / intact / damaged / destroyed`). This is
the reference every later experiment is measured against:

| ID | Change | Why |
|----|--------|-----|
| **A (current stage)** | U-Net, early 4-channel fusion | reference point |
| B | two-stream encoders (optical / SAR) + concat fusion | the two sensors look very different |
| C | cross-attention fusion | SAR doesn't align pixel-perfectly with optical |
| D | decoupled localization + damage heads, on the fusion of B and of C | best benchmark models do this |
| E4 | class-weighted loss for "Damaged" | minority class, baseline's weakest (~39% IoU) |
| E5 | encoder initialization (scratch vs pretrained) | ImageNet should help optical, little for SAR |
| E6 | cross-event transfer | zero-shot mIoU is <40% for every benchmark model |

## Setup (each person, once per machine)

**1. Python environment**: Python **≥ 3.11** (the config loader uses `tomllib`).

```bash
conda create -n bright python=3.12 -y
conda activate bright
# install the torch build matching your CUDA, e.g. CUDA 12.4:
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu124
pip install -r requirements.txt
```

**2. Point the code at the data**: the folder holding `pre-event/ post-event/ target/`
(4,246 `.tif`s each). Paths are personal, so they are **not** stored in git; set
`BRIGHT_DATA_ROOT` instead:

```bash
# Linux / macOS, stored in the conda env (applied on every `conda activate bright`):
conda env config vars set BRIGHT_DATA_ROOT=/path/to/BRIGHT_DATASET
conda activate bright

# Windows (then open a new terminal):
setx BRIGHT_DATA_ROOT "D:\path\to\BRIGHT_DATASET"
```

Or keep the data at `../dataset/BRIGHT` (next to the repo), which is the default. A wrong path
fails immediately with a message listing what is missing.

**3. Smoke test** (~3 min on a small GPU; checks the whole pipeline; numbers are meaningless):

```bash
python scripts/train.py --env local --run-name smoke
```

## Configuration: one codebase, any machine

Settings are layered; later layers win:

| # | Layer | What goes there |
|---|-------|-----------------|
| 1 | `config/baseline.toml` | **The experiment**: data, normalization, crop, splits, training recipe. Same on every machine. |
| 2 | `config/env/<profile>.toml` | **Machine-specific only**: batch size, workers, precision, eval windowing, smoke-test length. |
| 3 | `$BRIGHT_DATA_ROOT` | Your data path. |
| 4 | `--set key=value` | One-off overrides, e.g. `--set train.learning_rate=3e-4` (the old `--epochs`, `--batch-size`, ... flags still work and map to these). |

| | base (official recipe) | `local` (smoke test, small GPU) | `cluster` (A100 / H100) |
|---|---|---|---|
| crop | 640 | 512 | 640 |
| batch | 16 | 2 | 16 |
| schedule | `max_samples = 800000` → 275 epochs ≈ 50k steps (= official `--max_iters`) | 2 epochs × 50 steps | 800k samples |
| validation | every 10 epochs, full 1024 tiles | every epoch, 20 tiles, 512 windows | every 10 epochs, full 1024 tiles |
| precision | fp16 | fp32 | bf16 |
| workers | 4 | 4 | 16 |

The schedule is in **samples**, like the official `--max_iters` (which counts samples, not
steps): `epochs = ceil(max_samples / samples_per_epoch)`, so changing the batch size never
silently shortens training. Set `train.max_samples = 0` to use `train.epochs` instead.

**Your own profile.** If your GPU needs different settings, create `config/env/<name>.toml`
with *only* the keys you change and use `--env <name>`:

```toml
# config/env/matei.toml
[train]
train_batch_size = 4
[runtime]
amp = "fp16"
num_workers = 0   # Windows
```

**Rules**

- Profiles and `--set` may only change keys that **exist in `baseline.toml`**: a typo
  (`train.learning_rat`) raises an error instead of being silently ignored.
- **Only cluster runs are reported.** `local` changes crop/batch/schedule, so its numbers are
  meaningless; it exists to catch bugs before spending cluster time.
- Never put experiment choices (normalization, crop, recipe) in a personal profile; change
  them in `baseline.toml`, in a commit everyone sees.

## Training and evaluation

```bash
python scripts/train.py --env local --run-name smoke                  # smoke test
python scripts/train.py --env cluster --run-name unet_a_s42           # full official schedule
python scripts/train.py --env cluster --run-name unet_a_s42 --resume  # continue an interrupted run
python scripts/evaluate.py --env cluster --run unet_a_s42 --split test [--ckpt last] [--save-preds]
```

| output | content |
|------|---------|
| `results/<run>/run_config.json` | resolved config (all layers), schedule, git commit, GPU/torch versions: *what actually ran* |
| `results/<run>/metrics.csv` | per epoch: train loss, samples/s, `data_wait_frac` (high = data loading is the bottleneck), val metrics |
| `results/<run>/eval_<split>_<ckpt>.json` | full report: overall, **event-level mIoU**, per-event, per-disaster-type, confusion matrix |
| `checkpoints/<run>/best.pth`, `last.pth` | best-on-val weights / full resumable state (incl. RNG) |

An existing run is never overwritten: without `--resume`, `train.py` refuses to start if
`checkpoints/<run>/last.pth` exists. Ctrl+C / SIGTERM stops cleanly (exit code 3); `last.pth`
keeps the last completed epoch.

Metrics follow the official repo (ported code, checked numerically against it): set-level
**mIoU** (main), **event-level mIoU** (mean over the 14 events), **F1_loc**, **F1_clf**, OA,
per-class IoU. Model selection uses **val only**; test is evaluated once at the end.

## Variant C: cross-attention fusion

`--set train.model=cross_attention`. Design, settings and results: [docs/variant_c.md](docs/variant_c.md).

## Variant D: decoupled heads

B and C predict four classes at once. D splits this into *where are the buildings* and *how damaged
are they*, and keeps the damage prediction only where a building is detected
(`architecture/decoupled.py`, `decoupled_loss` in `src/losses.py`):

```
optical (B,3,H,W) -> optical encoder --+--> building head ------------> building / not (B,2,H,W) --+
                                       |    (optical only, 0.13M)                                  |
                                       v                                                         mask
SAR (B,1,H,W) ----> SAR encoder ----> fusion (B or C) -> decoder ----> damage (B,3,H,W) -----------+
                                                                       intact/damaged/destroyed    |
                                                                                                   v
                                                                              final map (B,H,W), classes 0-3
```

| run | fusion | parameters | compare with |
|---|---|---|---|
| `unet_d_concat_s<seed>` | concatenation at every level (B) | 31.14M | B (31.01M) |
| `unet_d_attention_s<seed>` | cross-attention at levels 4 and 5 (C) | 37.06M | C (36.92M) |

- **Loss:** `damage + building_weight * building`, each the usual CE + 0.75 Lovász. The building loss
  uses all labelled pixels; the damage loss only building pixels, so the damage head never sees
  background. `train.building_weight = 1.0`, set in advance.
- **Test time:** a pixel is background if the building head says so, otherwise the most likely damage
  class. All metrics work as for A-C; F1_loc is now the F1 of the building head itself.
- **Data:** BRIGHT only, no xBD, so D differs from B / C only in its output. The closest control is
  B + auxiliary head without xBD (`b_aux_loc` below): also a building head, but unused at test time.
- `train_loss` is the sum of both losses, so it is not comparable with the curves of A-C.

```bash
python scripts/test_model_d.py          # quick checks, no data needed
for s in 42 43; do
  sbatch cluster/train.slurm unet_d_concat_s$s    --set train.model=decoupled_concat    --set train.seed=$s
  sbatch cluster/train.slurm unet_d_attention_s$s --set train.model=decoupled_attention --set train.seed=$s
done
```

Choose between the two on **val**, then report test.

## Auxiliary building head (variant B + aux)

Variant B can train a second, optical-only head that segments buildings. It shares the optical
encoder and gives it a direct localization signal; it is ignored at test time (except with
`aux.distance`, below), so the damage prediction and all metrics work exactly as for B. Everything is off by default (`[aux]` in
`config/baseline.toml`).

| run | what it adds to B | flags |
|---|---|---|
| `b_aux_loc` | building loss on BRIGHT's own labels | `--set train.model=two_stream --set aux.building_head=true` |
| `b_aux_xbd` | the same + 8 xBD tiles per step | the above and `--set aux.xbd_batch_size=8` |
| `b_aux_dist` | the head also predicts the distance to the building outline | the above and `--set aux.distance=true` |

`loss = damage + 0.4 * building`. With xBD the building term is the average of the BRIGHT and the
xBD loss, so its total weight is the same in both runs. xBD batches do not update the BatchNorm
running statistics (evaluation is on BRIGHT).

**Distance output** (`aux.distance`, `src/distance.py`): signed distance to the outline in pixels
(+ inside, - outside, cut off at 20), L1 loss with weight 1.0, learned from BRIGHT and xBD. The last
layer of the damage decoder reads this map, so here the head **is** used at test time (+0.13M
parameters). `--set aux.distance_to_decoder=false` trains the distance output without that connection.

**Error analysis** (val split): `sbatch cluster/misses.slurm <runs>` (edges or whole buildings?) and
`sbatch cluster/visual.slurm <runs>` (figures, shift check).

**xBD setup** (once per machine; [xview2.org](https://xview2.org), CC BY-NC-SA 4.0, everyone
downloads their own copy). Only the pre-disaster files are used:

```bash
tar xzf <train archive> --wildcards '*_pre_disaster*'     # -> train/{images,labels,targets}
python scripts/prepare_xbd.py --root /path/to/xBD         # writes train/index.csv, checks masks
export XBD_DATA_ROOT=/path/to/xBD
```

`hurricane-matthew` is excluded by default: its tiles overlap 70 of the 73 tiles of BRIGHT's
`haiti-earthquake` (all 15 test tiles). `metrics.csv` gets three extra columns (`train_building_loss`,
`train_xbd_loss`, `val_building_head_f1`).

## Running on the cluster (fep, A100 / H100)

One-time setup on fep:

```bash
git clone git@github.com:matei8/BRIGHT.git && cd BRIGHT     # then: git checkout <branch>
# container (Python 3.11 + torch 2.5.1/CUDA 12.4); build on a node, or build locally and rsync:
srun -A student -p haswell --cpus-per-task=8 --mem=16G --time=01:00:00 --pty bash   # CPU node
apptainer build --fakeroot --ignore-fakeroot-command ~/bright.sif cluster/bright.def
apptainer test ~/bright.sif     # -> python ok, torch 2.5.1+cu124
exit
# in ~/.bashrc:
export BRIGHT_DATA_ROOT=/path/on/cluster/to/BRIGHT_DATASET   # holds pre-event/ post-event/ target/
export BRIGHT_SIF=~/bright.sif
```

Submit **from the repo root**:

```bash
sbatch cluster/train.slurm unet_a_s42                          # H100 (default partition dgxh100)
sbatch -p dgxa100 cluster/train.slurm unet_a_s42               # A100
sbatch cluster/train.slurm unet_a_s43 --set train.seed=43      # another seed
sbatch cluster/train.slurm unet_a_fp32 --set runtime.amp=none  # fp32 control run
sbatch cluster/train.slurm unet_b_s42 --set train.model=two_stream   # variant B, same recipe
squeue -u $USER;  tail -f slurm-bright-<jobid>.out
```

The job copies the 21 GB dataset to node-local disk if there is room (otherwise reads the
shared copy), trains with `--env cluster --resume`, then evaluates `best.pth` on val and test.
The job asks for 6 h (the `student` account allows at most 12 h per job; a full run on an H100
is ~2 h, on an A100 more). Near the limit, SLURM's early SIGTERM makes training stop cleanly and the job
**resubmits itself**; the new job resumes.

Always `git pull` and commit before submitting: `run_config.json` records the commit, and a
run from uncommitted code prints a warning because it can't be traced back.

## Decision: build it here, mirroring the official repo

> **Build our own clean U-Net in this `codebase/`, implementing the exact
> architecture and training recipe used in the official BRIGHT repo (which *is* the
> paper's U-Net) — rather than running the repo's research scripts in place, or
> inventing a different U-Net.** Train on the **local GPU** with a
> **reduced schedule**, using a **4-channel early-fusion input** (optical RGB + a single
> SAR band).

**Why not just run the repo.** `ProjectBaseline/BRIGHT/bda_benchmark/script/standard_ML/train_UNet.py`
is research-grade: hardcoded paths, hardcoded `.cuda()`, an 800k-iteration schedule,
val/test interleaved in the train loop, no seeding or clean checkpointing. It's a poor
base to grow variants B–E from, and it ships **no pretrained weights**
(`saved_weights/`, `model_checkpoints/` are empty), so the baseline must be trained
regardless.

**Why not reinvent from scratch.** The repo's model, loss, and metrics are exactly what
the paper's published numbers are measured against. We mirror the architecture faithfully
and **port the generic components verbatim** (Lovász loss, `Evaluator` metrics) rather
than risk subtle numeric drift that would contaminate the later "one change at a time"
comparisons.

**Honesty note on the published number.** The published U-Net row (64.94 set-level mIoU)
used a **6-channel** input (RGB + SAR replicated to 3 channels) and the full schedule. We
build the **4-channel** design the paper *describes* (RGB + 1 SAR), on a reduced schedule,
so our number will not match 64.94. Treat **64.94 as the external anchor we cite**, and
**our 4-channel U-Net as the internal control** for B–E under one identical harness.

## Project layout

Classic ML-project structure: configuration, library code, model architecture, runnable
scripts, and per-run outputs each get their own place.

```
codebase/
  config/
    baseline.toml            # experiment: data, norm stats, splits, training recipe
    env/{local,cluster}.toml # machine profiles layered on top (see Configuration)
  src/                       # importable library code
    dataset.py               # BrightDataset: 4-ch (optical 3 + SAR 1), official split
    transforms.py            # channel-aware normalize + crop/flip/rot (from imutils)
    losses.py                # CE + Lovász-softmax (ported verbatim)
    metrics.py               # Evaluator: loc(2) / clf(4) / total(4) (ported verbatim)
    engine.py                # shared train-epoch + evaluate() loop (reused by B–E)
    utils.py                 # seed, device, logging, run-dir + checkpoint helpers
  architecture/
    __init__.py              # build_model(cfg): picks the model from train.model
    unet.py                  # UNet(in_channels=4, num_classes=4) — variant A (train.model = "unet")
    two_stream.py            # two encoders, per-level concat fusion — variant B (train.model = "two_stream")
    cross_attention.py       # B with cross-attention at levels 4-5 — variant C (train.model = "cross_attention")
    decoupled.py             # building mask + damage head on B's or C's fusion — variant D
  scripts/
    eda.py                   # EDA phase  → results/eda/
    preprocess.py            # compute optical+SAR norm stats [+ optional --precrop cache]
    train.py                 # training + in-loop validation, save best checkpoint
    evaluate.py              # load checkpoint → full metric suite on val/test + error analysis
  splits/standard_ML/        # official train/val/test name lists (copied from the repo)
  results/
    <run>/                   # config snapshot, metrics.csv, training curves, predictions
    eda/                     # EDA deliverable: plots + stats.json + summary.md
  checkpoints/
    <run>/                   # best.pth, last.pth
  requirements.txt
  README.md                  # this file
```

**Design notes.** `src/` is the reusable library (data **and** the small shared
loss/metrics/engine/utils pieces that B–E will inherit). `scripts/` are thin entry
points. `architecture/` holds only model definitions — the one file that changes between
variants. Each run writes its weights to `checkpoints/<run>/` and everything else
(config snapshot, metric CSV, curves, predicted maps) to `results/<run>/`, so runs are
self-documenting and reproducible.

## Current state (verified)

- **Data is ready.** `../dataset/BRIGHT/{pre-event,post-event,target}` each hold 4,246
  `.tif`s. Pre-event optical tiles are `(1024,1024,3)` uint8; post-event SAR tiles are
  `(1024,1024)` single-band uint8; target tiles hold labels `{0,1,2,3}` (255 = ignore).
- **Official split** (use as-is, do **not** re-split): `splits/standard_ML/{train,val,test}_set.txt`
  = **2918 / 450 / 878** (sums to 4246; 7:1:2 per event, then merged).
- **Reference code ported from** `../../ProjectBaseline/BRIGHT/bda_benchmark/`:
  `model/UNet.py`, `util_func/lovasz_loss.py`, `util_func/metrics.py`,
  `dataset/make_data_loader.py`, `dataset/imutils.py`.
- **Recipe to match:** AdamW, lr `1e-4`, weight decay `5e-3`; loss
  `CE + 0.75·Lovász-softmax`; augmentations random crop / fliplr / flipud / rot90;
  optical normalized with ImageNet mean/std, SAR with its own stats.
- **Environment caveat (Windows).** `import torch` aborts with
  `OMP: Error #15 … libiomp5md.dll already initialized` unless
  `KMP_DUPLICATE_LIB_OK=TRUE` is set first. Every entry script sets
  `os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")` before importing torch.

## The 4-channel changes (vs. the 6-channel repo)

- **`architecture/unet.py`** — verbatim architecture (ConvBlock = ×2 conv-BN-ReLU;
  5-level encoder 64→1024; transpose-conv decoder with skip concats; 1×1 head). **Only
  change: `in_channels=4`.** Input H,W must be divisible by 16 (512 and 1024 both fine).
- **`src/dataset.py`** — mirror `MultimodalDamageAssessmentDatset`, but keep SAR as a
  single channel: **drop `np.stack((post_img,)*3)`**, expand to `(H,W,1)`. Return
  `optical (3,H,W)`, `sar (1,H,W)`, `loc_label`, `clf_label`, `name`; the model input is
  `torch.cat([optical, sar], dim=1)` → 4 channels. `loc_label` maps classes 2,3 → 1.
- **`src/transforms.py`** — `normalize_img` keeps ImageNet mean/std for the 3 optical
  channels and adds a **separate SAR normalization** (SAR mean/std from `preprocess.py`);
  `random_crop` padding is made channel-aware (per-image channel count instead of a
  hardcoded 3); flips/rotations are channel-agnostic, ported as-is.
- **`src/losses.py`** — `loss = CE(ignore_index=255) + 0.75·lovasz_softmax(softmax(logits), label, ignore=255)`.
  (We add `ignore_index=255` to CE, which the repo's U-Net path omitted — safe and
  correct — and fix the `classes is 'present'` identity check that warns on Python 3.13.)
- **`src/metrics.py`** — `Evaluator` ported verbatim; three-evaluator pattern
  (`loc` 2-class, `clf` 4-class damage-region, `total` 4-class).

## Cropping

Training crops 1024 tiles to **640** patches (official recipe; `local` profile uses 512) **on the fly** (random crop per sample each
epoch), matching the repo recipe — this keeps the informative-region oversampling
(`cat_max_ratio`) and full augmentation variety. `scripts/preprocess.py --precrop` can
instead cache fixed 512 patches to disk as an opt-in speed lever (config flag selects the
source); default is on-the-fly.

## EDA phase (`scripts/eda.py` → `results/eda/`)

A written deliverable (dataset statistics and characteristics analysis). Outputs PNG
plots + `stats.json` (machine-readable, including the normalization constants) +
`summary.md` (tables for the paper). Four analysis bundles:

1. **Integrity + class balance** — split counts (2918/450/878); every name has
   pre+post+target; splits disjoint; labels ⊆ `{0,1,2,3,255}`; all tiles 1024². Pixel
   class distribution reproducing the reported **82.8% intact / 10.7% damaged / 6.5%
   destroyed** building split and **~7:1** background:building. Tile-level composition
   (% of tiles containing each class, % with any damage, damage-ratio histogram).
2. **Event / disaster breakdown** — parse event prefixes → tiles per event × split;
   confirm 14 events / 23 regions; highlight the size imbalance (e.g. Turkey earthquake
   ~1114 tiles vs Hawaii wildfire ~65) that motivates the **event-level mIoU** metric;
   per-event class breakdown (which events lack damaged/destroyed).
3. **Image + normalization stats** — optical per-channel mean/std (vs ImageNet); **SAR
   mean/std** (feeds `config/baseline.toml`); intensity histograms; nodata / all-black
   tile check; inverse- and median-frequency class weights as candidates for the E4
   targeted-loss experiment.
4. **Qualitative overlays + SAR signal** — `pre-optical | post-SAR | target` panels for a
   few tiles per disaster type (co-registration & modality sanity); SAR-intensity
   distribution by damage class (motivates multimodal fusion B/C).

## Evaluation

`scripts/evaluate.py --split {val,test} --run <name>` loads a checkpoint and reports the
full metric suite: **set-level mIoU** (main metric), **event-level mIoU** (averaged over
the 14 events), **F1_loc** (building vs background), **F1_clf** (damage classification),
**OA** (sanity only), and **per-class IoU**. Training (`train.py`) validates in-loop to
select `best.pth`; `evaluate.py` produces the final numbers and error analysis
(per-class, per-disaster-type, confusion matrices, predicted vs reference maps).

## Build order

1. Scaffold dirs + `requirements.txt` (incl. matplotlib); KMP env guard in entry scripts.
2. Port `architecture/unet.py`, `src/{losses,metrics,transforms,dataset,utils,engine}.py`.
3. `scripts/preprocess.py` → compute and save optical/SAR normalization stats into config.
4. `scripts/eda.py` → the four bundles → `results/eda/`.
5. `config/baseline.toml` → reduced schedule, batch/crop, seed, flags.
6. `scripts/train.py`, `scripts/evaluate.py`.

## Verification

1. **EDA** runs end-to-end, reproduces the published class percentages, writes stats+plots.
2. **Smoke.** One train batch → `optical (B,3,512,512)`, `sar (B,1,512,512)`, concat
   `(B,4,512,512)`; one forward+backward on the GPU fits memory at the chosen batch (drop
   to 4 if OOM).
3. **Short run** (~a few hundred iters): loss decreases, val loop runs, `best.pth` is
   written, metrics print.
4. **Full reduced-schedule run → baseline numbers.** Report set-level mIoU, per-class IoU,
   F1_loc, F1_clf, OA on test. Expect **below 64.94** (reduced schedule + 4-ch) with
   **"Damaged" the lowest-IoU class**, and event-level mIoU well below set-level —
   replicating the documented failures the later experiments target.
5. **Reproducibility.** Fixed seed → stable numbers across reruns; config + seed recorded
   with each run so B–E run under an identical harness.

## Carried forward

The same harness (`src/` + `config/` + `scripts/`) is the foundation for variants **B–E**
— only `architecture/` and the fusion/input wiring change later.
