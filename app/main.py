import matplotlib.pyplot as plt
from matplotlib.colors import TwoSlopeNorm
import torch
from PIL import Image
from torch import Tensor
from torchvision import datasets
import numpy as np

from app.nkf import NKF
from app.augmentations import build_eval_transforms
from app.globals import NASAL_BASE_INDEX, IMAGENET_MEAN, IMAGENET_STD
from app.vote_dataset import FERPLUS_CLASSES

from app.preprocess import PreprocessResult, preprocess_image, show_preprocessing
from app.image_input import get_input_image

DATASET_ROOT: str = r"data/FERPlus/images"
NKF_CHECKPOINT: str = r"checkpoints/best_model_nkf_only.pth"
GATED_CHECKPOINT: str = r"checkpoints/best_model_with_gate.pth"


def load_trained_model(num_classes: int, device: torch.device) -> NKF:
    model = NKF(num_classes).to(device)
    model.load_state_dict(torch.load(NKF_CHECKPOINT, map_location=device))
    return model.eval()          # eval mode: no landmark noise, batch norm uses saved statistics


def load_trained_gated_model(num_classes: int, device: torch.device) -> NKF:
    model = NKF(num_classes, use_reliability_gate=True).to(device)
    model.load_state_dict(torch.load(GATED_CHECKPOINT, map_location=device))
    return model.eval()          # eval mode: no landmark noise, batch norm uses saved statistics


@torch.no_grad()
def predict_image(
    model: NKF, image_path: str | Image.Image, class_names: list[str], device: torch.device, first_time: bool=False
) -> tuple[Tensor, Tensor, Tensor, Tensor | None]:
    result: PreprocessResult = preprocess_image(image_path)
    if first_time:
        show_preprocessing(result)

    image_tensor: Tensor = result.tensor                                             # (3, 112, 112)
    logits, _, landmark_coordinates = model(image_tensor.unsqueeze(0).to(device))
    probabilities: Tensor = torch.softmax(logits, dim=1)[0].cpu()

    gate = model.keypoint_network.gate
    gate_weights: Tensor | None = gate.last_weights[0].float().cpu() if gate is not None else None   # (68,)
    return image_tensor, probabilities, landmark_coordinates[0].cpu(), gate_weights


def show_prediction(
    image_tensor: Tensor, probabilities: Tensor, landmark_coordinates: Tensor,
    class_names: list[str], gate_weights: Tensor | None = None, title_prefix: str = "",
) -> None:
    mean: Tensor = torch.tensor(IMAGENET_MEAN).view(3, 1, 1)
    std: Tensor = torch.tensor(IMAGENET_STD).view(3, 1, 1)
    displayed_image = (image_tensor * std + mean).clamp(0, 1).permute(1, 2, 0).numpy()
    predicted_index: int = int(probabilities.argmax())

    figure, (image_axis, bar_axis) = plt.subplots(1, 2, figsize=(11, 4.5), gridspec_kw={"width_ratios": [1, 1.2]})
    image_axis.imshow(displayed_image)
    coordinates = landmark_coordinates.numpy()

    if gate_weights is None:
        # Ungated model: the anchor is the nasal base landmark itself
        image_axis.scatter(coordinates[:, 0], coordinates[:, 1], s=10, c="lime")
        image_axis.scatter(*coordinates[NASAL_BASE_INDEX], s=90, c="red", marker="x", label="anchor (nasal base)")
    else:
        # Gated model: the anchor is the mean of the gated features, so show who contributes to it
        weights = gate_weights.numpy()
        norm = TwoSlopeNorm(vcenter=1.0, vmin=min(weights.min(), 0.99), vmax=max(weights.max(), 1.01))
        sizes = 15 + 120 * (weights - weights.min()) / (np.ptp(weights) + 1e-9)
        scatter = image_axis.scatter(coordinates[:, 0], coordinates[:, 1], c=weights, cmap="coolwarm",
                                     norm=norm, s=sizes, edgecolors="black", linewidths=0.3)
        figure.colorbar(scatter, ax=image_axis, fraction=0.046, label="gate weight")
        center = (weights[:, None] * coordinates).sum(axis=0) / weights.sum()
        image_axis.scatter(*center, s=220, c="gold", marker="*", edgecolors="black", linewidths=1,
                           label="anchor: gate-weighted center")
        image_axis.scatter(*coordinates[NASAL_BASE_INDEX], s=110, facecolors="none", edgecolors="lime",
                           linewidths=1.5, label="paper's anchor (nasal base)")
        
        plain_center = coordinates.mean(axis=0)
        image_axis.scatter(*plain_center, s=120, c="white", marker="D", edgecolors="black", label="unweighted centroid")

    image_axis.legend(loc="lower center", fontsize=7, framealpha=0.8)
    image_axis.set_title(f"{title_prefix}prediction: {class_names[predicted_index]} ({probabilities[predicted_index]:.2f})")
    image_axis.axis("off")

    bar_colors: list[str] = ["tab:green" if index == predicted_index else "tab:blue" for index in range(len(class_names))]
    bar_axis.barh(class_names, probabilities.numpy(), color=bar_colors)
    bar_axis.set_xlim(0, 1)
    bar_axis.set_xlabel("probability")
    bar_axis.invert_yaxis()
    plt.tight_layout()


if __name__ == "__main__":
    device: torch.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    # Class names come from the folder names, in the same order the model was trained with
    # class_names: list[str] = datasets.ImageFolder(f"{DATASET_ROOT}/train").classes
    class_names = FERPLUS_CLASSES
    image_path: str | None | Image.Image = get_input_image()
    if image_path is None:
        raise SystemExit("no image selected")

    model: NKF = load_trained_model(len(class_names), device)

    image_tensor, probabilities, landmark_coordinates, gate_weights = predict_image(model, image_path, class_names, device, True)

    for class_name, probability in sorted(zip(class_names, probabilities.tolist()), key=lambda pair: -pair[1]):
        print(f"{class_name:10s} {probability:.3f}")
    show_prediction(image_tensor, probabilities, landmark_coordinates, class_names, gate_weights, title_prefix="Original NKF: ")

    model: NKF = load_trained_gated_model(len(class_names), device)

    image_tensor, probabilities, landmark_coordinates, gate_weights = predict_image(model, image_path, class_names, device)

    for class_name, probability in sorted(zip(class_names, probabilities.tolist()), key=lambda pair: -pair[1]):
        print(f"{class_name:10s} {probability:.3f}")
    show_prediction(image_tensor, probabilities, landmark_coordinates, class_names, gate_weights, title_prefix="Gated: ")

    plt.show()