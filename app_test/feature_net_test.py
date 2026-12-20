import cv2
import matplotlib.pyplot as plt
import numpy as np
import torch
from PIL import Image
from torch import Tensor, device

from app.globals import NASAL_BASE_INDEX, IMAGENET_MEAN, IMAGENET_STD, IMAGE_SIZE
from app.image_input import get_input_image
from app.main import load_trained_model
from app.preprocess import detect_largest_face, normalize_lighting
from app.vote_dataset import FERPLUS_CLASSES

MEAN: Tensor = torch.tensor(IMAGENET_MEAN).view(3, 1, 1)
STD: Tensor = torch.tensor(IMAGENET_STD).view(3, 1, 1)


def to_model_tensor(image_112: np.ndarray) -> Tensor:
    if image_112.ndim == 2:
        image_112 = np.stack([image_112] * 3, axis=-1)           # gray -> 3 channels
    tensor: Tensor = torch.from_numpy(image_112).permute(2, 0, 1).float() / 255.0
    return (tensor - MEAN) / STD


def crop_at(image: np.ndarray, center_x: float, center_y: float, side: float):
    side = int(side)
    padded = cv2.copyMakeBorder(image, side, side, side, side, cv2.BORDER_REPLICATE)
    left, top = int(round(center_x - side / 2)), int(round(center_y - side / 2))
    crop = padded[top + side: top + 2 * side, left + side: left + 2 * side]
    interpolation = cv2.INTER_AREA if side > IMAGE_SIZE else cv2.INTER_LINEAR
    return cv2.resize(crop, (IMAGE_SIZE, IMAGE_SIZE), interpolation=interpolation), (left, top, side)


@torch.no_grad()
def landmarks_for(alignment, crop_112: np.ndarray, device: torch.device) -> np.ndarray:
    alignment.eval()
    return alignment(to_model_tensor(crop_112).unsqueeze(0).to(device))[2][0].cpu().numpy()   # (68, 2) in crop pixels


def compare_variants(alignment, image_path: str | Image.Image, device: torch.device) -> None:
    if isinstance(image_path, Image.Image):
        rgb = np.array(image_path.convert("RGB"))
    else:
        rgb = np.array(Image.open(image_path).convert("RGB"))
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    box = detect_largest_face(gray)
    if box is None:
        raise SystemExit("no face detected")
    x, y, width, height = box
    center_x, center_y, base = x + width / 2, y + height / 2, max(width, height)

    variants: list[tuple[str, np.ndarray]] = []
    for margin in (0.0, 0.1, 0.25):
        side = base * (1 + 2 * margin)
        color_crop, _ = crop_at(rgb, center_x, center_y, side)
        gray_crop, _ = crop_at(gray, center_x, center_y, side)
        variants += [(f"color, margin {margin}", color_crop), (f"gray, margin {margin}", gray_crop)]
        if margin == 0.0:
            variants.append(("gray + CLAHE", normalize_lighting(gray_crop)))
            variants.append(("gray + blur", cv2.GaussianBlur(gray_crop, (3, 3), 1.2)))
            variants.append(("gray + blur + CLAHE", normalize_lighting(cv2.GaussianBlur(gray_crop, (0, 0), 1.0))))

    figure, axes = plt.subplots(2, 5, figsize=(16, 8.5))
    for axis, (name, crop) in zip(axes.flat, variants):
        points = landmarks_for(alignment, crop, device)
        axis.imshow(crop, cmap="gray" if crop.ndim == 2 else None)
        axis.scatter(points[:, 0], points[:, 1], s=8, c="lime")
        axis.scatter(*points[NASAL_BASE_INDEX], s=60, c="red", marker="x")
        axis.set_title(name, fontsize=9)
        axis.axis("off")
    plt.tight_layout()
    plt.show()


if __name__ == "__main__":
    image_path: str | None | Image.Image = get_input_image()
    if image_path is None:
        raise SystemExit("no image selected")

    class_names = FERPLUS_CLASSES
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = load_trained_model(len(class_names), torch.device(device))
    compare_variants(model.global_network.fan, image_path, torch.device(device))