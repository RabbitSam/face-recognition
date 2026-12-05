# FaceRecognition

Facial expression recognition re-implementing **NKF** (So & Han, *Sensors* 2025) on the
**FERPlus** dataset. The model fuses features from a pretrained ResNet-50 backbone (BBN) and a
frozen MobileFaceNet face-alignment network (FAN) into a global feature map `F_G`, then reads
out per-landmark keypoint features refined by RKFA (Reliability-Knowledge Fusion Attention)
before classification.

## Project layout

```
app/
  nkf.py                      # NKF model: GlobalFeatureNetwork + KeypointFeatureNetwork
  global_feature_network.py   # BBN + FAN + fusion (Eq. 1)
  keypoint_feature_network.py # landmark sampling + RKFA + classifier
  keypoint_classifier.py      # classifier head
  rkfa.py                     # RKFA attention module
  augmentations.py            # train/eval transforms (112x112, ImageNet norm)
  training.py                 # training loop (SAM optimizer)
  visualize.py                # generates diagnostic figures into figures/
  smoke_test.py               # sanity checks for shapes, freezing, gradients, speed
  test_plots.py               # FAN landmark sanity plots
  main.py                     # inference on a single image
  datasets.py                 # dataset builder helper
lib/
  models/ir50.py              # BBN backbone (from POSTER_V2)
  models/mobilefacenet.py     # FAN alignment net (from POSTER_V2)
  iresnet/                    # iResNet implementation + weight downloader
weights/                      # pretrained checkpoints (see below)
data/FERPlus/images/          # dataset (see below)
checkpoints/                  # saved best model: best_model.pth
history/                      # training_history.json
figures/                      # plots produced by visualize.py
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

Extract it so the images live under `data\FERPlus\images` with this layout
(`ImageFolder` expects one folder per class):

```
data/FERPlus/images/
  train/<class_name>/*.jpg
  validation/<class_name>/*.jpg
  test/<class_name>/*.jpg
```

The class folder names become the label names, so keep the same folder names across all
three splits.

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
python -m app.smoke_test
```

Checks output shapes, that the FAN stays frozen, that gradients reach the right layers,
that landmark noise behaves correctly, estimates epoch time / GPU memory, and finishes with
an overfit test on 16 images. Everything should print `[PASS]`.

```bash
python -m app.test_plots
```

Visual sanity check of the FAN: plots predicted 68 landmarks on random test images and
compares four interpretations of the raw landmark output.

## 5. Training

```bash
python -m app.training
```

- Set `TRIAL_RUN = True` at the top of `app/training.py` for a 3-epoch trial run to verify
  the loss goes down before committing to the full run.
- The full run is 200 epochs (`TrainingConfig.epochs`), batch size 64, `ExponentialLR`
  decay, with cudnn benchmark and TF32 matmuls enabled for speed.
- Optimization starts with plain **Adam** and switches to **SAM**
  (sharpness-aware minimization, `sam_rho` neighborhood) at epoch
  `sam_start_epoch` (default 150); set `sam_start_epoch = 10**9` for Adam-only.
- **Mixed precision**: forward passes run under `torch.autocast` with `bfloat16` when
  `use_mixed_precision = True` (default) and a CUDA device is available — needs an
  RTX 30-series GPU or newer. Loss is computed in float32. Set it to `False` to disable.
- Two parameter groups: the pretrained BBN backbone at `initial_learning_rate`, and all
  new layers at `initial_learning_rate * new_layer_lr_multiplier` (raise the multiplier
  to 10–20 if the loss barely moves).
- The FAN (face alignment network) is frozen automatically.
- Validation runs every `evaluate_every_epochs` epochs (raise to 2–3 to validate less
  often); the best checkpoint (by validation accuracy) is saved to
  `checkpoints/best_model.pth`. Per-epoch metrics are appended to
  `history/training_history.json`; test accuracy and per-class accuracy print at the end.

Key knobs in `TrainingConfig` (`app/training.py`):

| Setting | Default | Notes |
|---|---|---|
| `landmark_noise_ratio` | 0.1 | landmark jitter during training (paper: 0.5 for FERPlus) |
| `random_erasing_scale` | (0.05, 0.05) | RandomErasing scale |
| `sam_rho` | 0.05 | SAM neighborhood radius |
| `sam_start_epoch` | 150 | epoch to switch from Adam to SAM (`10**9` = Adam only) |
| `use_mixed_precision` | True | bfloat16 autocast on CUDA (RTX 30-series+); loss stays float32 |
| `evaluate_every_epochs` | 1 | validate every N epochs |
| `new_layer_lr_multiplier` | 1.0 | LR multiplier for non-backbone params |
| `use_balanced_sampling` | False | weighted sampler for class imbalance |
| `num_workers` | 6 | DataLoader workers (with `pin_memory` + `prefetch_factor`) |
| `epochs` / `batch_size` | 200 / 64 | |

## 6. Visualizing training

```bash
python -m app.visualize
```

Generates PNGs into `figures/` (and pops them up interactively):

- `01_augmentations.png` — random train augmentations of one image
- `02_landmarks_and_noise.png` — FAN landmarks under different noise levels
- `03_feature_maps.png` — feature-map heatmaps through the global network
- `04_sampling_grid.png` — where keypoints are sampled from `F_G`
- `05_rkfa_attention.png` — RKFA attention weights per landmark
- `06_keypoint_tsne.png` — t-SNE of keypoint features before/after RKFA
- `07_training_curves.png` — train/val curves from `history/training_history.json`
- `08_confusion_matrix.png` — row-normalized confusion matrix + per-class accuracy
- `09_prediction_gallery.png` — sample correct/incorrect predictions with landmarks

Requires `checkpoints/best_model.pth` for meaningful dataset-level plots; set
`checkpoint_path = None` in `visualize.py` to inspect an untrained model.

## 7. Inference on a single image

```bash
python -m app.main
```

Point `image_path` in `app/main.py` at an image (a `test.jpg` is included). Prints the
softmax probabilities per class and shows the prediction plus detected landmarks.
