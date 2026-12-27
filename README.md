# FaceRecognition

Facial expression recognition re-implementing **NKF** (So & Han, *Sensors* 2025) on the
**FERPlus** dataset. The model fuses features from a pretrained ResNet-50 backbone (BBN) and a
frozen MobileFaceNet face-alignment network (FAN) into a global feature map `F_G`, then reads
out per-landmark keypoint features refined by RKFA before classification. An optional
**ReliabilityGate** learns per-landmark reliability weights (your addition).

Labels come from the FERPlus **vote CSV** (`fer2013new.csv`), not folder names: training can
use the soft vote distribution per image, while validation/test use majority-vote labels.

## Project layout

```
app/
  nkf.py                      # NKF model: GlobalFeatureNetwork + KeypointFeatureNetwork
  global_feature_network.py   # BBN + FAN + fusion (Eq. 1)
  keypoint_feature_network.py # landmark sampling + RKFA + optional gate + classifier
  keypoint_classifier.py      # classifier head
  rkfa.py                     # RKFA attention module
  reliability_gate.py         # per-landmark precision gate + its loss
  vote_dataset.py             # FERPlusVoteDataset: images + CSV vote labels
  augmentations.py            # train/eval transforms (112x112, ImageNet norm)
  preprocess.py               # face detection, square crop, CLAHE lighting normalization
  image_input.py              # camera capture / file dialog for inference
  training.py                 # training loop (Adam -> SAM, mixed precision, early stop)
  main.py                     # inference: compares NKF vs gated model side by side
  datasets.py                 # ImageFolder-based dataset helper (legacy)
app_test/
  smoke_test.py               # sanity checks: shapes, freezing, gradients, overfit, speed
  test_plots.py               # FAN landmark sanity plots
  visualize.py                # diagnostic figures into figures/
  evaluate_test.py            # test-set metrics for the plain NKF checkpoint
  paired_test.py              # gated vs ungated comparison (predictions + significance)
  feature_net_test.py         # FAN/global-feature network experiments
lib/
  models/ir50.py              # BBN backbone (from POSTER_V2)
  models/mobilefacenet.py     # FAN alignment net (from POSTER_V2)
weights/                      # pretrained checkpoints (see below)
data/FERPlus/                 # images/ + fer2013new.csv (see below)
checkpoints/                  # best_model_nkf_only.pth / best_model_with_gate.pth
history/                      # training_history_*.json
figures/                      # plots produced by app_test/visualize.py
```

## 1. Environment setup

```bash
python -m venv .venv
.venv\Scripts\activate          # Windows
pip install -r requirements.txt
```

> The pinned `torch`/`torchvision` are CUDA builds (`+cu132`). If you are installing on a
> machine without CUDA, install CPU wheels from PyPI instead:
> `pip install torch torchvision` then `pip install -r requirements.txt` (edit the two
> torch lines first, or install everything except torch/torchvision from the file).

## 2. Dataset (FERPlus)

Download FERPlus from Kaggle:
<https://www.kaggle.com/datasets/arnabkumarroy02/ferplus>

Place it under `data/FERPlus/`:

```
data/FERPlus/
  fer2013new.csv          # vote counts per image (the label source)
  images/
    train/**/*.png        # FERPlus class folders under each split
    validation/**/*.png
    test/**/*.png
```

`FERPlusVoteDataset` (`app/vote_dataset.py`) reads `fer2013new.csv`, matches rows to images
by filename, drops images whose majority is `unknown` or `non-face`, and yields:

- **soft labels** `(8,)` vote distribution — used for training when `use_soft_labels=True`
- **hard labels** majority class index — used for validation/test

Class order is fixed as `FERPLUS_CLASSES` in `vote_dataset.py`
(`neutral, happiness, suprise, sadness, anger, disgust, fear, contempt` — note the
`suprise` spelling matches the CSV/folder names). It does **not** follow alphabetical
`ImageFolder` order.

## 3. Pretrained weights

Both weights come from the [POSTER_V2 repository](https://github.com/Talented-Q/POSTER_V2/tree/main)
(pre-trained checkpoints listed in its README):

| File needed                | Source (Google Drive)                                                              | Action |
|----------------------------|------------------------------------------------------------------------------------|--------|
| `weights/backbone.pth`     | <https://drive.google.com/file/d/17QAIPlpZUwkQzOTNiu-gUFLTqAxS-qHt/view?usp=sharing> | iResNet-50 backbone — download and **rename** the file to `backbone.pth` |
| `weights/mobilefacenet_model_best.pth` | <https://drive.google.com/file/d/1SMYP5NDkmDE3eLlciN7Z4px-bvFEuHEX/view> | MobileFaceNet alignment net — download the **`.tar`**, extract it, and rename the checkpoint inside to `mobilefacenet_model_best.pth` |

Place both files in `weights/`. `BBN` loads `weights/backbone.pth` and `FAN` loads
`weights/mobilefacenet_model_best.pth` automatically when the model is constructed.

## 4. Sanity checks (run these first)

```bash
python -m app_test.smoke_test
python -m app_test.test_plots
```

`smoke_test` checks output shapes, that the FAN stays frozen, that gradients reach the right
layers, that landmark noise behaves correctly, estimates epoch time / GPU memory, and
finishes with an overfit test on 16 images. Everything should print `[PASS]`.

`test_plots` plots predicted 68 landmarks on random test images and compares four
interpretations of the raw FAN output.

## 5. Training

```bash
python -m app.training
```

- Set `TRIAL_RUN = True` at the top of `app/training.py` for a 3-epoch trial run to verify
  the loss goes down before committing to the full run.
- The full run is 200 epochs (`TrainingConfig.epochs`), batch size 64, `ExponentialLR`
  decay, with cudnn benchmark and TF32 matmuls enabled for speed.
- Optimization starts with plain **Adam** and switches to **SAM**
  (sharpness-aware minimization, `sam_rho` neighborhood) at epoch `sam_start_epoch`;
  set `sam_start_epoch = 10**9` for Adam-only.
- **Mixed precision**: forward passes run under `torch.autocast` with `bfloat16` when
  `use_mixed_precision = True` (default) and a CUDA device is available — needs an
  RTX 30-series GPU or newer. Loss is computed in float32. Set it to `False` to disable.
- **Early stopping**: training halts after `patience` epochs without validation
  improvement.
- Two parameter groups: the pretrained BBN backbone at `initial_learning_rate`, and all
  new layers at `initial_learning_rate * new_layer_lr_multiplier` (raise the multiplier
  to 10–20 if the loss barely moves).
- The FAN (face alignment network) is frozen automatically.
- Validation runs every `evaluate_every_epochs` epochs; the best checkpoint (by
  validation accuracy) is saved, metrics go to `history/training_history_*.json`, and
  test accuracy plus per-class precision/recall/F1 print at the end (the confusion
  matrix is printed during evaluation).

### Voting labels and the reliability gate

- `use_soft_labels` (default `True`): train on the FERPlus vote distribution with
  `SoftTargetCrossEntropy`; set `False` for majority-vote hard labels.
- `use_reliability_gate` (default `False`): inserts `ReliabilityGate` between landmark
  sampling and RKFA. It predicts a per-landmark log-variance, converts it to normalized
  precision weights (mean 1 over the 68 landmarks), scales `F_K`, and is trained with a
  weighted per-landmark soft cross-entropy + log-variance regularizer
  (`gate_loss_weight`, default 0.1). Gate features are detached, so the gate loss only
  trains the gate's own heads.
- Checkpoints/history are separate per configuration:
  `checkpoints/best_model_nkf_only.pth` + `history/training_history_nkf_only.json` when
  the gate is off, `checkpoints/best_model_with_gate.pth` +
  `history/training_history_with_gate.json` when on.

Key knobs in `TrainingConfig` (`app/training.py`):

| Setting | Default | Notes |
|---|---|---|
| `use_soft_labels` | True | soft vote targets vs majority-vote hard labels |
| `use_reliability_gate` | False | enable the per-landmark reliability gate |
| `gate_loss_weight` | 0.1 | weight of the gate loss added to the main loss |
| `csv_path` | `data/FERPlus/fer2013new.csv` | FERPlus vote CSV |
| `landmark_noise_ratio` | 0.1 | landmark jitter during training (paper: 0.5 for FERPlus) |
| `random_erasing_scale` | (0.05, 0.05) | RandomErasing scale |
| `sam_rho` | 0.05 | SAM neighborhood radius |
| `sam_start_epoch` | 0 | epoch to switch from Adam to SAM (`10**9` = Adam-only) |
| `patience` | 15 | early-stop after this many epochs without improvement |
| `use_mixed_precision` | True | bfloat16 autocast on CUDA (RTX 30-series+); loss stays float32 |
| `evaluate_every_epochs` | 1 | validate every N epochs |
| `new_layer_lr_multiplier` | 1.0 | LR multiplier for non-backbone params |
| `use_balanced_sampling` | False | weighted sampler for class imbalance |
| `num_workers` | 6 | DataLoader workers (with `pin_memory` + `prefetch_factor`) |
| `epochs` / `batch_size` | 200 / 64 | |

## 6. Evaluation and analysis (`app_test/`)

```bash
python -m app_test.evaluate_test    # test-set accuracy/precision/recall/F1 for the plain NKF checkpoint
python -m app_test.paired_test      # gated vs ungated predictions + statistical comparison
python -m app_test.visualize        # diagnostic figures into figures/
python -m app_test.feature_net_test # FAN / global-feature network experiments
```

`evaluate_test` loads `checkpoints/best_model_nkf_only.pth` and prints overall and
per-class metrics on the FERPlus test split (majority-vote labels).

`paired_test` runs both checkpoints on the same test images and compares their
predictions (per-image agreement plus a significance test via `scipy.stats.binomtest`).

`visualize` generates PNGs into `figures/` (and pops them up interactively): augmentation
gallery, landmark noise, feature-map heatmaps, the `F_G` sampling grid, RKFA/gate
attention, keypoint t-SNE before/after refinement, training curves, confusion matrix, and
a prediction gallery. Set `checkpoint_path = None` in the script to inspect an untrained
model.

## 7. Inference

```bash
python -m app.main
```

`main.py` asks for input via `app/image_input.py`: if a camera is found it opens a live
preview (SPACE captures a frame, ESC cancels); otherwise a file dialog opens. The chosen
image goes through `app/preprocess.py` — Haar-cascade face detection, square crop with
margin, resize to 112×112, and CLAHE lighting normalization — then both the plain NKF and
the gated checkpoints predict on it. It prints per-class probabilities for each model and
shows side-by-side plots: detected landmarks, gate weights per landmark (gated model), and
the predicted class probabilities.

## 8. Citation

The backbone and alignment network implementations are taken from
[POSTER_V2](https://github.com/Talented-Q/POSTER_V2/tree/main) (pre-trained weights per its
README). If you use them, cite:

```
[1] J. Mao, R. Xu, X. Yin, Y. Chang, B. Nie, and A. Huang, "POSTER V2: A simpler and
    stronger facial expression recognition network," arXiv preprint arXiv:2301.12149, 2023.
```
