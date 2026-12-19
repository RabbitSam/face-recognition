from pathlib import Path

import matplotlib.pyplot as plt
import torch
from PIL import Image
from torch import Tensor
from torchvision import datasets

from app.nkf import NKF
from app.augmentations import build_eval_transforms, IMAGENET_MEAN, IMAGENET_STD
from app.globals import NASAL_BASE_INDEX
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
    model: NKF, image_path: str | Image.Image, class_names: list[str], device: torch.device
) -> tuple[Tensor, Tensor, Tensor]:
    result: PreprocessResult = preprocess_image(image_path)          # detect, square crop, resize, lighting normalization
    show_preprocessing(result)

    image_tensor: Tensor = result.tensor          # (3, 112, 112)
    logits, _, landmark_coordinates = model(image_tensor.unsqueeze(0).to(device))   # add the batch dimension
    probabilities: Tensor = torch.softmax(logits, dim=1)[0].cpu()     # (num_classes,)
    return image_tensor, probabilities, landmark_coordinates[0].cpu()


def show_prediction(
    image_tensor: Tensor, probabilities: Tensor, landmark_coordinates: Tensor, class_names: list[str]
) -> None:
    mean: Tensor = torch.tensor(IMAGENET_MEAN).view(3, 1, 1)
    std: Tensor = torch.tensor(IMAGENET_STD).view(3, 1, 1)
    displayed_image = (image_tensor * std + mean).clamp(0, 1).permute(1, 2, 0).numpy()

    predicted_index: int = int(probabilities.argmax())
    figure, (image_axis, bar_axis) = plt.subplots(1, 2, figsize=(11, 4.5), gridspec_kw={"width_ratios": [1, 1.2]})

    image_axis.imshow(displayed_image)
    image_axis.scatter(landmark_coordinates[:, 0], landmark_coordinates[:, 1], s=10, c="lime")
    image_axis.scatter(*landmark_coordinates[NASAL_BASE_INDEX], s=70, c="red", marker="x")
    image_axis.set_title(f"prediction: {class_names[predicted_index]} ({probabilities[predicted_index]:.2f})")
    image_axis.axis("off")

    bar_colors: list[str] = ["tab:blue" if index != predicted_index else "tab:green" for index in range(len(class_names))]
    bar_axis.barh(class_names, probabilities.numpy(), color=bar_colors)
    bar_axis.set_xlim(0, 1)
    bar_axis.set_xlabel("probability")
    bar_axis.invert_yaxis()
    plt.tight_layout()
    plt.show()


if __name__ == "__main__":
    device: torch.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    # Class names come from the folder names, in the same order the model was trained with
    # class_names: list[str] = datasets.ImageFolder(f"{DATASET_ROOT}/train").classes
    class_names = FERPLUS_CLASSES
    image_path: str | None | Image.Image = get_input_image()
    if image_path is None:
        raise SystemExit("no image selected")

    model: NKF = load_trained_model(len(class_names), device)

    image_tensor, probabilities, landmark_coordinates = predict_image(model, image_path, class_names, device)

    for class_name, probability in sorted(zip(class_names, probabilities.tolist()), key=lambda pair: -pair[1]):
        print(f"{class_name:10s} {probability:.3f}")
    show_prediction(image_tensor, probabilities, landmark_coordinates, class_names)

    model: NKF = load_trained_gated_model(len(class_names), device)

    image_tensor, probabilities, landmark_coordinates = predict_image(model, image_path, class_names, device)

    for class_name, probability in sorted(zip(class_names, probabilities.tolist()), key=lambda pair: -pair[1]):
        print(f"{class_name:10s} {probability:.3f}")
    show_prediction(image_tensor, probabilities, landmark_coordinates, class_names)