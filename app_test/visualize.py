import json
import random
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.colors import TwoSlopeNorm
import numpy as np
import torch
import torch.nn.functional as F
from matplotlib.figure import Figure
from sklearn.manifold import TSNE
from sklearn.metrics import confusion_matrix
from torch import Tensor
from torch.utils.data import DataLoader
from torchvision import datasets

# Adjust these imports to wherever your code lives
from app.keypoint_feature_network import perturb_landmarks
from app.nkf import NKF
from app.globals import NASAL_BASE_INDEX
from app.augmentations import build_train_transforms, build_eval_transforms, IMAGENET_MEAN, IMAGENET_STD, IMAGE_SIZE
from app.main import load_trained_model, load_trained_gated_model
from app.vote_dataset import FERPLUS_CLASSES, FERPlusVoteDataset


OUTPUT_DIRECTORY: Path = Path("figures")
SHOW_FIGURES: bool = True

# Standard 68-point layout, 0-based
LANDMARK_REGIONS: dict[str, tuple[range, str]] = {
    "jaw": (range(0, 17), "tab:blue"),
    "brows": (range(17, 27), "tab:orange"),
    "nose": (range(27, 36), "tab:red"),
    "eyes": (range(36, 48), "tab:green"),
    "mouth": (range(48, 68), "tab:purple"),
}


# ---------------- Helpers ----------------
def save_figure(figure: Figure, file_name: str) -> None:
    OUTPUT_DIRECTORY.mkdir(parents=True, exist_ok=True)
    figure.savefig(OUTPUT_DIRECTORY / file_name, dpi=150, bbox_inches="tight")
    if SHOW_FIGURES:
        plt.show()
    plt.close(figure)


def denormalize(image_tensor: Tensor) -> np.ndarray:
    # (3, H, W) normalized -> (H, W, 3) in [0, 1]
    mean: Tensor = torch.tensor(IMAGENET_MEAN).view(3, 1, 1)
    std: Tensor = torch.tensor(IMAGENET_STD).view(3, 1, 1)
    return (image_tensor.cpu() * std + mean).clamp(0, 1).permute(1, 2, 0).numpy()


def draw_landmarks(
    axis: plt.Axes, image_tensor: Tensor, landmark_coordinates: Tensor,
    title: str, point_colors: np.ndarray | None = None, point_sizes: np.ndarray | None = None,
) -> None:
    axis.imshow(denormalize(image_tensor))
    coordinates: np.ndarray = landmark_coordinates.cpu().numpy()
    axis.scatter(
        coordinates[:, 0], coordinates[:, 1],
        s=8 if point_sizes is None else point_sizes,
        c="lime" if point_colors is None else point_colors,
        cmap=None if point_colors is None else "viridis",
    )
    axis.scatter(*coordinates[NASAL_BASE_INDEX], s=60, c="red", marker="x")
    axis.set_title(title, fontsize=8)
    axis.axis("off")


def feature_heatmap(feature_map: Tensor) -> np.ndarray:
    # (C, h, w) -> (112, 112) in [0, 1]; brightness = how strongly the channels respond at each spot
    strength: Tensor = feature_map.norm(dim=0, keepdim=True).unsqueeze(0)      # (1, 1, h, w)
    upsampled: Tensor = F.interpolate(
        strength, size=(IMAGE_SIZE, IMAGE_SIZE), mode="bilinear", align_corners=False
    )[0, 0]
    return ((upsampled - upsampled.min()) / (upsampled.max() - upsampled.min() + 1e-8)).numpy()


def to_cpu(value):
    if isinstance(value, tuple):
        return tuple(to_cpu(item) for item in value)
    return value.detach().cpu()


# ---------------- Forward hooks: read the model's insides without editing it ----------------
class IntermediateCollector:
    def __init__(self, model: NKF) -> None:
        self.outputs: dict[str, object] = {}
        self.handles: list = []
        global_network = model.global_network
        keypoint_network = model.keypoint_network
        self._watch_output("bbn", global_network.bbn)                  # (early, late)
        self._watch_output("fan", global_network.fan)                # (early, late, landmarks)
        self._watch_output("alignment_early_conv", global_network.alignment_early_conv)
        self._watch_output("alignment_late_conv", global_network.alignment_late_conv)
        self._watch_input("fused", global_network.fusion_conv)                   # the stacked 768 channels
        self._watch_output("global_features", global_network.fusion_conv)
        self._watch_input("keypoint_features", keypoint_network.rkfa)            # F_K, before RKFA
        self._watch_output("refined_features", keypoint_network.rkfa)            # F_R, after RKFA
        self._watch_output("attention_scores", keypoint_network.rkfa.attention_linear)
        self._watch_output("logits", keypoint_network.classifier)

    def _watch_output(self, name: str, module: torch.nn.Module) -> None:
        self.handles.append(module.register_forward_hook(
            lambda _module, _inputs, output: self.outputs.__setitem__(name, to_cpu(output))
        ))

    def _watch_input(self, name: str, module: torch.nn.Module) -> None:
        self.handles.append(module.register_forward_hook(
            lambda _module, inputs, _output: self.outputs.__setitem__(name, to_cpu(inputs[0]))
        ))

    def remove(self) -> None:
        for handle in self.handles:
            handle.remove()


@torch.no_grad()
def run_with_collector(model: NKF, image_batch: Tensor, device: torch.device) -> dict[str, object]:
    model.eval()
    collector = IntermediateCollector(model)
    model(image_batch.to(device))
    collector.remove()
    return collector.outputs


def load_model(
    num_classes: int, checkpoint_path: str | None, device: torch.device,
) -> NKF:
    model = NKF(num_classes).to(device)
    if checkpoint_path is not None:
        model.load_state_dict(torch.load(checkpoint_path, map_location=device))
    return model.eval()


# ---------------- 1. Augmentations ----------------
def plot_augmentations(train_directory: str, random_erasing_scale: tuple[float, float], variants: int = 10) -> None:
    raw_dataset = datasets.ImageFolder(train_directory)           # no transform: PIL images
    pil_image, label = raw_dataset[random.randrange(len(raw_dataset))]
    train_transforms = build_train_transforms(random_erasing_scale)

    figure, axes = plt.subplots(2, 5, figsize=(14, 6))
    for axis, variant in zip(axes.flat, range(variants)):
        axis.imshow(denormalize(train_transforms(pil_image)))
        axis.axis("off")
    figure.suptitle(f"{variants} random augmentations of one '{raw_dataset.classes[label]}' image")
    save_figure(figure, "01_augmentations.png")


# ---------------- 2. Landmarks and the training-time noise ----------------
@torch.no_grad()
def plot_landmarks_and_noise(
    model: NKF, dataset: datasets.ImageFolder | FERPlusVoteDataset, device: torch.device,
    noise_ratios: tuple[float, ...] = (0.0, 0.05, 0.1, 0.5),
) -> None:
    image_tensor: Tensor = dataset[random.randrange(len(dataset))][0]
    _, _, landmark_coords = model.global_network.fan(image_tensor.unsqueeze(0).to(device))

    figure, axes = plt.subplots(1, len(noise_ratios), figsize=(4 * len(noise_ratios), 4))
    for axis, ratio in zip(axes, noise_ratios):
        points: Tensor = perturb_landmarks(landmark_coords, ratio * IMAGE_SIZE)[0] if ratio > 0 else landmark_coords[0]
        title: str = "predicted (no noise)" if ratio == 0 else f"c = {ratio} (up to ±{ratio * IMAGE_SIZE:.0f}px)"
        draw_landmarks(axis, image_tensor, points, title)
    save_figure(figure, "02_landmarks_and_noise.png")


# ---------------- 3. Feature maps through the Global Feature Network ----------------
def plot_feature_maps(outputs: dict[str, object], image_tensor: Tensor) -> None:
    backbone_early, backbone_late = outputs["bbn"]
    alignment_early, alignment_late, _ = outputs["fan"]
    stages: list[tuple[str, Tensor]] = [
        ("backbone early\n128x28x28", backbone_early[0]),
        ("backbone late\n256x14x14", backbone_late[0]),
        ("alignment early\n128x14x14", alignment_early[0]),
        ("alignment late\n512x7x7", alignment_late[0]),
        ("fused (stacked)\n768x14x14", outputs["fused"][0]),
        ("global features F_G\n768x14x14", outputs["global_features"][0]),
    ]
    figure, axes = plt.subplots(1, len(stages) + 1, figsize=(3 * (len(stages) + 1), 3.6))
    axes[0].imshow(denormalize(image_tensor))
    axes[0].set_title("input", fontsize=8)
    for axis, (name, feature_map) in zip(axes[1:], stages):
        axis.imshow(denormalize(image_tensor))
        axis.imshow(feature_heatmap(feature_map), cmap="jet", alpha=0.5)
        axis.set_title(name, fontsize=8)
    for axis in axes:
        axis.axis("off")
    figure.suptitle("Where each stage responds (channel strength, brighter = stronger)")
    save_figure(figure, "03_feature_maps.png")


# ---------------- 4. Where the keypoints are read from F_G ----------------
def plot_sampling_grid(outputs: dict[str, object], image_tensor: Tensor) -> None:
    landmark_coordinates: Tensor = torch.as_tensor(outputs["fan"][2][0])
    figure, axis = plt.subplots(figsize=(6, 6))
    axis.imshow(denormalize(image_tensor))
    axis.imshow(feature_heatmap(outputs["global_features"][0]), cmap="jet", alpha=0.35)
    for line in range(0, IMAGE_SIZE + 1, IMAGE_SIZE // 14):    # the 14x14 grid, 8 pixels per cell
        axis.axhline(line - 0.5, color="white", linewidth=0.3)
        axis.axvline(line - 0.5, color="white", linewidth=0.3)
    coordinates: np.ndarray = landmark_coordinates.numpy()
    axis.scatter(coordinates[:, 0], coordinates[:, 1], s=14, c="lime")
    axis.scatter(*coordinates[NASAL_BASE_INDEX], s=80, c="red", marker="x")
    axis.set_title("Keypoints sampled from F_G (white grid = its 14x14 cells)")
    axis.axis("off")
    save_figure(figure, "04_sampling_grid.png")


# ---------------- 5. RKFA attention ----------------
def plot_rkfa_attention(outputs: dict[str, object], image_tensor: Tensor, average_weights: np.ndarray) -> None:
    # outputs: a single-image run; average_weights: (68,) mean attention over many images
    attention_weights: Tensor = torch.softmax(outputs["attention_scores"], dim=1)    # (B, 68, 768)
    per_landmark_weight: np.ndarray = attention_weights[0].mean(dim=1).numpy()       # (68,)
    landmark_coords: Tensor = torch.as_tensor(outputs["fan"][2][0])

    figure, (face_axis, bar_axis) = plt.subplots(1, 2, figsize=(13, 4.5), gridspec_kw={"width_ratios": [1, 2]})
    scaled_sizes: np.ndarray = 10 + 300 * (per_landmark_weight - per_landmark_weight.min()) / (np.ptp(per_landmark_weight) + 1e-12)
    draw_landmarks(face_axis, image_tensor, landmark_coords, "attention on this face\n(bigger/brighter = more weight)",
                   point_colors=per_landmark_weight, point_sizes=scaled_sizes)

    bar_colors: list[str] = ["gray"] * 68
    for _, (indices, color) in LANDMARK_REGIONS.items():
        for index in indices:
            bar_colors[index] = color
    bar_axis.bar(range(68), average_weights, color=bar_colors)
    bar_axis.set_xlabel("landmark index")
    bar_axis.set_ylabel("mean attention weight")
    bar_axis.set_title("Average RKFA attention per landmark over many test images")
    bar_axis.legend(handles=[plt.Rectangle((0, 0), 1, 1, color=color) for _, (_, color) in LANDMARK_REGIONS.items()],
                    labels=list(LANDMARK_REGIONS.keys()), fontsize=8, ncol=5)
    save_figure(figure, "05_rkfa_attention.png")


# ---------------- Collect data over many test images (used by plots 5, 6, 7, 8) ----------------
@torch.no_grad()
def collect_over_dataset(
    model: NKF, loader: DataLoader, device: torch.device, max_samples: int,
    landmark_indices: list[int],
) -> dict[str, np.ndarray]:
    model.eval()
    before_list, after_list, label_list, prediction_list, weight_list = [], [], [], [], []
    for image_batch, label_batch in loader:
        outputs = run_with_collector(model, image_batch, device)
        before_list.append(outputs["keypoint_features"][:, landmark_indices, :].numpy())
        after_list.append(outputs["refined_features"][:, landmark_indices, :].numpy())
        prediction_list.append(outputs["logits"].argmax(dim=1).numpy())
        label_list.append(label_batch.numpy())
        weight_list.append(torch.softmax(outputs["attention_scores"], dim=1).mean(dim=2).numpy())   # (B, 68)
        if sum(len(labels) for labels in label_list) >= max_samples:
            break
    return {
        "before": np.concatenate(before_list)[:max_samples],
        "after": np.concatenate(after_list)[:max_samples],
        "labels": np.concatenate(label_list)[:max_samples],
        "predictions": np.concatenate(prediction_list)[:max_samples],
        "attention": np.concatenate(weight_list)[:max_samples],
    }


# ---------------- 6. t-SNE of keypoint features, before vs after RKFA ----------------
def plot_keypoint_tsne(collected: dict[str, np.ndarray], landmark_names: list[str], class_names: list[str]) -> None:
    color_map = plt.get_cmap("tab10")
    point_colors: np.ndarray = color_map(collected["labels"])      # integer labels index the colors directly

    figure, axes = plt.subplots(2, len(landmark_names), figsize=(5 * len(landmark_names), 9))
    for column, name in enumerate(landmark_names):
        for row, (stage, title) in enumerate([("before", "before RKFA"), ("after", "after RKFA")]):
            embedding: np.ndarray = TSNE(n_components=2, perplexity=30, init="pca", random_state=0).fit_transform(
                collected[stage][:, column, :]
            )
            axis = axes[row, column]
            axis.scatter(embedding[:, 0], embedding[:, 1], c=point_colors, s=8)
            axis.set_title(f"{name}: {title}")
            axis.set_xticks([])
            axis.set_yticks([])

    legend_handles = [
        Line2D([0], [0], marker="o", linestyle="", markerfacecolor=color_map(index),
               markeredgecolor="none", markersize=7, label=class_name)
        for index, class_name in enumerate(class_names)
    ]
    figure.legend(handles=legend_handles, loc="lower center", ncol=len(class_names), fontsize=8)
    save_figure(figure, "06_keypoint_tsne.png")


# ---------------- 7. Training curves ----------------
def plot_training_curves(history_path: str) -> None:
    history: dict[str, list[float]] = json.loads(Path(history_path).read_text())
    figure, (loss_axis, accuracy_axis) = plt.subplots(1, 2, figsize=(12, 4))
    loss_axis.plot(history["train_loss"], label="train loss")
    loss_axis.set_xlabel("epoch")
    loss_axis.legend()
    accuracy_axis.plot(history["train_accuracy"], label="train")
    accuracy_axis.plot(history["validation_accuracy"], label="validation")
    best_epoch: int = int(np.argmax(history["validation_accuracy"]))
    accuracy_axis.axvline(best_epoch, color="gray", linestyle="--", label=f"best epoch {best_epoch + 1}")
    accuracy_axis.set_xlabel("epoch")
    accuracy_axis.legend()
    save_figure(figure, "07_training_curves.png")


# ---------------- 8. Confusion matrix and per-class accuracy ----------------
def plot_confusion_and_per_class(collected: dict[str, np.ndarray], class_names: list[str]) -> None:
    matrix: np.ndarray = confusion_matrix(collected["labels"], collected["predictions"], labels=range(len(class_names)))
    row_normalized: np.ndarray = matrix / np.clip(matrix.sum(axis=1, keepdims=True), 1, None)

    figure, (matrix_axis, bar_axis) = plt.subplots(1, 2, figsize=(14, 5.5), gridspec_kw={"width_ratios": [1.3, 1]})
    matrix_axis.imshow(row_normalized, cmap="Blues", vmin=0, vmax=1)
    for row in range(len(class_names)):
        for column in range(len(class_names)):
            matrix_axis.text(column, row, f"{row_normalized[row, column]:.2f}", ha="center", va="center",
                             color="white" if row_normalized[row, column] > 0.5 else "black", fontsize=8)
    matrix_axis.set_xticks(range(len(class_names)), class_names, rotation=45, ha="right")
    matrix_axis.set_yticks(range(len(class_names)), class_names)
    matrix_axis.set_xlabel("predicted")
    matrix_axis.set_ylabel("true")
    matrix_axis.set_title("Confusion matrix (each row sums to 1)")

    per_class_accuracy: np.ndarray = np.diag(row_normalized)
    bar_axis.barh(class_names, per_class_accuracy, color="tab:blue")
    bar_axis.set_xlim(0, 1)
    bar_axis.set_title(f"Per-class accuracy (overall {np.mean(collected['labels'] == collected['predictions']):.3f})")
    for position, (value, count) in enumerate(zip(per_class_accuracy, matrix.sum(axis=1))):
        bar_axis.text(value + 0.01, position, f"{value:.2f}  (n={count})", va="center", fontsize=8)
    save_figure(figure, "08_confusion_matrix.png")


# ---------------- 9. Prediction gallery (correct and wrong) ----------------
@torch.no_grad()
def plot_prediction_gallery(
    model: NKF, dataset: datasets.ImageFolder | FERPlusVoteDataset, device: torch.device, num_images: int = 10,
) -> None:
    model.eval()
    indices: list[int] = random.sample(range(len(dataset)), min(400, len(dataset)))
    image_batch: Tensor = torch.stack([dataset[index][0] for index in indices])
    logits, _, landmark_coordinates = model(image_batch.to(device))
    probabilities: Tensor = torch.softmax(logits, dim=1).cpu()
    predictions: Tensor = probabilities.argmax(dim=1)
    labels: Tensor = torch.tensor([dataset[index][1] for index in indices])

    wrong: list[int] = (predictions != labels).nonzero().flatten().tolist()[: num_images // 2]
    right: list[int] = (predictions == labels).nonzero().flatten().tolist()[: num_images - len(wrong)]
    chosen: list[int] = right + wrong

    figure, axes = plt.subplots(2, (len(chosen) + 1) // 2, figsize=(3 * ((len(chosen) + 1) // 2), 7))
    for axis, position in zip(axes.flat, chosen):
        # true_name: str = dataset.classes[labels[position]]
        # predicted_name: str = dataset.classes[predictions[position]]
        true_name = FERPLUS_CLASSES[labels[position]]
        predicted_name = FERPLUS_CLASSES[predictions[position]]
        confidence: float = probabilities[position, predictions[position]].item()
        title_color: str = "green" if position in right else "red"
        draw_landmarks(axis, image_batch[position], landmark_coordinates[position].cpu(), "")
        axis.set_title(f"true: {true_name}\npred: {predicted_name} ({confidence:.2f})", fontsize=8, color=title_color)
    save_figure(figure, "09_prediction_gallery.png")

@torch.no_grad()
def collect_gate_weights(
    model: NKF, loader: DataLoader, device: torch.device, max_samples: int = 2000,
) -> dict[str, Tensor]:
    gate = model.keypoint_network.gate
    if gate is None:
        raise ValueError("This model was built with use_reliability_gate=False, so it has no gate weights.")
    model.eval()
    weight_list, landmark_list, label_list = [], [], []
    image_sum: Tensor | None = None
    samples_seen: int = 0

    for image_batch, label_batch in loader:
        _, _, landmark_coordinates = model(image_batch.to(device))
        weight_list.append(gate.last_weights.float().cpu())                  # (B, 68)
        landmark_list.append(landmark_coordinates.float().cpu())             # (B, 68, 2)
        label_list.append(label_batch)
        image_sum = image_batch.sum(dim=0) if image_sum is None else image_sum + image_batch.sum(dim=0)
        samples_seen += len(label_batch)
        if samples_seen >= max_samples:
            break

    return {
        "weights": torch.cat(weight_list),
        "landmarks": torch.cat(landmark_list),
        "labels": torch.cat(label_list),
        "mean_image": image_sum / samples_seen,
    }


def plot_gate_weights(collected: dict[str, Tensor], class_names: list[str]) -> None:
    weights: np.ndarray = collected["weights"].numpy()                       # (N, 68)
    labels: np.ndarray = collected["labels"].numpy()
    mean_landmarks: np.ndarray = collected["landmarks"].mean(dim=0).numpy()  # (68, 2)
    mean_weights: np.ndarray = weights.mean(axis=0)
    std_weights: np.ndarray = weights.std(axis=0)

    # ---- numbers to read before looking at the figure ----
    print(f"weights over {len(weights)} images | min {weights.min():.3f} | max {weights.max():.3f} | std {weights.std():.3f}")
    print(f"nasal base (index {NASAL_BASE_INDEX}) mean weight: {mean_weights[NASAL_BASE_INDEX]:.3f}")
    for region_name, (indices, _) in LANDMARK_REGIONS.items():
        print(f"  {region_name:6s} mean weight: {mean_weights[list(indices)].mean():.3f}")

    figure = plt.figure(figsize=(15, 9))
    grid = figure.add_gridspec(2, 2, height_ratios=[1, 1.15], hspace=0.35, wspace=0.25)

    # ---- (a) mean weight per landmark ----
    bar_axis = figure.add_subplot(grid[0, :])
    bar_colors: list[str] = ["gray"] * 68
    for _, (indices, color) in LANDMARK_REGIONS.items():
        for index in indices:
            bar_colors[index] = color
    bar_axis.bar(range(68), mean_weights, yerr=std_weights, color=bar_colors, error_kw={"alpha": 0.35, "lw": 0.8})
    bar_axis.axhline(1.0, color="black", linestyle="--", linewidth=0.8)
    bar_axis.axvline(NASAL_BASE_INDEX, color="red", linestyle=":", linewidth=1.2)
    bar_axis.text(NASAL_BASE_INDEX + 0.5, bar_axis.get_ylim()[1] * 0.97, "nasal base", color="red", fontsize=8, va="top")
    bar_axis.set_xlabel("landmark index")
    bar_axis.set_ylabel("gate weight (1.0 = neutral)")
    bar_axis.set_title("Average gate weight per landmark (error bars = std across images)")
    bar_axis.legend(
        handles=[plt.Rectangle((0, 0), 1, 1, color=color) for _, (_, color) in LANDMARK_REGIONS.items()],
        labels=list(LANDMARK_REGIONS.keys()), fontsize=8, ncol=5, loc="upper left",
    )

    # ---- (b) the same weights drawn on an average face ----
    face_axis = figure.add_subplot(grid[1, 0])
    face_axis.imshow(denormalize(collected["mean_image"]), alpha=0.6)
    norm = TwoSlopeNorm(vcenter=1.0, vmin=min(mean_weights.min(), 0.99), vmax=max(mean_weights.max(), 1.01))
    scatter = face_axis.scatter(mean_landmarks[:, 0], mean_landmarks[:, 1], c=mean_weights,
                                cmap="coolwarm", norm=norm, s=70, edgecolors="black", linewidths=0.4)
    face_axis.scatter(*mean_landmarks[NASAL_BASE_INDEX], s=130, facecolors="none", edgecolors="lime", linewidths=1.5)
    figure.colorbar(scatter, ax=face_axis, fraction=0.046, label="mean gate weight")
    face_axis.set_title("Gate weights on the average face (green ring = nasal base)")
    face_axis.axis("off")

    # ---- (c) region weight per expression class ----
    heat_axis = figure.add_subplot(grid[1, 1])
    region_names: list[str] = list(LANDMARK_REGIONS.keys())
    table: np.ndarray = np.full((len(class_names), len(region_names)), np.nan)
    for class_index in range(len(class_names)):
        class_weights = weights[labels == class_index]
        if len(class_weights) == 0:
            continue
        for column, (_, (indices, _)) in enumerate(LANDMARK_REGIONS.items()):
            table[class_index, column] = class_weights[:, list(indices)].mean()
    spread: float = max(np.nanmax(np.abs(table - 1.0)), 0.02)
    image = heat_axis.imshow(table, cmap="coolwarm", vmin=1.0 - spread, vmax=1.0 + spread, aspect="auto")
    for row in range(table.shape[0]):
        for column in range(table.shape[1]):
            if not np.isnan(table[row, column]):
                heat_axis.text(column, row, f"{table[row, column]:.2f}", ha="center", va="center", fontsize=8)
    heat_axis.set_xticks(range(len(region_names)), region_names)
    heat_axis.set_yticks(range(len(class_names)), class_names)
    heat_axis.set_title("Mean gate weight by region and expression")
    figure.colorbar(image, ax=heat_axis, fraction=0.046)

    save_figure(figure, "10_gate_weights.png")


# ---------------- Run everything ----------------
if __name__ == "__main__":
    dataset_root: str = r"data/FERPlus/images"
    device: torch.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # test_dataset = datasets.ImageFolder(f"{dataset_root}/test", transform=build_eval_transforms())
    # class_names: list[str] = test_dataset.classes

    test_dataset = FERPlusVoteDataset(dataset_root, r"data/FERPlus/fer2013new.csv", "test",
                                    build_eval_transforms(), soft_labels=False)
    class_names = FERPLUS_CLASSES
    model: NKF = load_trained_model(len(class_names), device)
    gated_model: NKF = load_trained_gated_model(len(class_names), device)

    # Single-image views
    plot_augmentations(f"{dataset_root}/train", random_erasing_scale=(0.05, 0.05))
    plot_landmarks_and_noise(model, test_dataset, device)

    sample_tensor: Tensor = test_dataset[random.randrange(len(test_dataset))][0]
    sample_outputs = run_with_collector(model, sample_tensor.unsqueeze(0), device)
    plot_feature_maps(sample_outputs, sample_tensor)
    plot_sampling_grid(sample_outputs, sample_tensor)

    # Whole-dataset views (need a trained checkpoint to be meaningful)
    test_loader = DataLoader(test_dataset, batch_size=32, shuffle=True, num_workers=0)
    focus_landmarks: dict[str, int] = {"nasal base": NASAL_BASE_INDEX, "upper lip": 51, "chin": 8}
    collected = collect_over_dataset(model, test_loader, device, max_samples=600, landmark_indices=list(focus_landmarks.values()))

    plot_rkfa_attention(sample_outputs, sample_tensor, collected["attention"].mean(axis=0))
    plot_keypoint_tsne(collected, list(focus_landmarks.keys()), class_names)
    plot_confusion_and_per_class(collected, class_names)
    plot_prediction_gallery(model, test_dataset, device)
    gate_weights = collect_gate_weights(gated_model, test_loader, device)
    plot_gate_weights(gate_weights, class_names)

    history_path = "history/training_history_nkf_only.json"
    gated_history_path = "history/training_history_with_gate.json"
    if Path(history_path).exists():
        plot_training_curves(history_path)
    
    if Path(gated_history_path).exists():
        plot_training_curves(gated_history_path)
    

    