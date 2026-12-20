from dataclasses import dataclass

import cv2
import numpy as np
import torch
from PIL import Image
from torch import Tensor
import matplotlib.pyplot as plt

from app.globals import IMAGENET_MEAN, IMAGENET_STD, IMAGE_SIZE

FaceBox = tuple[int, int, int, int]      # x, y, width, height

_face_detector = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")


@dataclass
class PreprocessResult:
    tensor: Tensor                       # (3, 112, 112), ready for the model
    face_found: bool
    face_box: FaceBox | None
    original_rgb: np.ndarray             # the input image
    cropped_gray: np.ndarray             # 112x112 square face crop, before lighting normalization
    normalized_gray: np.ndarray          # 112x112 after lighting normalization
    smoothed_gray: np.ndarray            # 112x112 after Gaussian blur


def detect_largest_face(gray_image: np.ndarray) -> FaceBox | None:
    equalized: np.ndarray = cv2.equalizeHist(gray_image)       # used for detection only, never for the model input
    min_side: int = max(24, min(gray_image.shape) // 8)
    faces = _face_detector.detectMultiScale(
        equalized, scaleFactor=1.1, minNeighbors=5, minSize=(min_side, min_side)
    )
    if len(faces) == 0:
        return None
    x, y, width, height = max(faces, key=lambda box: box[2] * box[3])      # largest face wins
    return int(x), int(y), int(width), int(height)


def crop_square(gray_image: np.ndarray, face_box: FaceBox, margin_ratio: float) -> np.ndarray:
    x, y, width, height = face_box
    side: int = int(max(width, height) * (1 + 2 * margin_ratio))
    center_x, center_y = x + width // 2, y + height // 2
    padded: np.ndarray = cv2.copyMakeBorder(gray_image, side, side, side, side, cv2.BORDER_REPLICATE)
    left: int = center_x - side // 2 + side          # shift by the padding amount
    top: int = center_y - side // 2 + side
    return padded[top:top + side, left:left + side]  # square, so the resize below never stretches the face


def center_square(gray_image: np.ndarray) -> np.ndarray:
    side: int = min(gray_image.shape)
    top: int = (gray_image.shape[0] - side) // 2
    left: int = (gray_image.shape[1] - side) // 2
    return gray_image[top:top + side, left:left + side]


def normalize_lighting(face_gray: np.ndarray, clip_limit: float = 2.0, tile_grid: int = 4) -> np.ndarray:
    # CLAHE: histogram equalization in small tiles with a contrast cap, so uneven lighting is flattened
    # without blowing up noise. Alternatives: cv2.equalizeHist (global) or gamma correction.
    clahe = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=(tile_grid, tile_grid))
    return clahe.apply(face_gray)


def preprocess_image(
    source: str | Image.Image,
    use_lighting_normalization: bool = False,
    margin_ratio: float = 0.0,
    skip_detection: bool = False,        # True for images that are already tight face crops (FERPlus)
    smoothing_sigma: float = 0.0,
    additional_steps: bool = False
) -> PreprocessResult:
    pil_image: Image.Image = Image.open(source) if isinstance(source, str) else source
    original_rgb: np.ndarray = np.array(pil_image.convert("RGB"))
    gray: np.ndarray = cv2.cvtColor(original_rgb, cv2.COLOR_RGB2GRAY)

    face_box: FaceBox | None = None if skip_detection else detect_largest_face(gray)
    if face_box is not None:
        square: np.ndarray = crop_square(gray, face_box, margin_ratio)
    else:
        if not skip_detection:
            print("warning: no face detected, using the center square of the image")
        square = center_square(gray)

    interpolation: int = cv2.INTER_AREA if square.shape[0] > IMAGE_SIZE else cv2.INTER_LINEAR
    cropped_gray: np.ndarray = cv2.resize(square, (IMAGE_SIZE, IMAGE_SIZE), interpolation=interpolation)

    normalized_gray = cropped_gray
    smoothed_gray = cropped_gray 
    if additional_steps:
        normalized_gray: np.ndarray = normalize_lighting(cropped_gray) if use_lighting_normalization else cropped_gray
        smoothed_gray: np.ndarray = cv2.GaussianBlur(normalized_gray, (3, 3), smoothing_sigma)

    face_rgb: np.ndarray = np.stack([smoothed_gray] * 3, axis=-1)            # gray -> 3 channels, as in training
    tensor: Tensor = torch.from_numpy(face_rgb).permute(2, 0, 1).float() / 255.0
    mean: Tensor = torch.tensor(IMAGENET_MEAN).view(3, 1, 1)
    std: Tensor = torch.tensor(IMAGENET_STD).view(3, 1, 1)
    return PreprocessResult(
        tensor=(tensor - mean) / std,
        face_found=face_box is not None,
        face_box=face_box,
        original_rgb=original_rgb,
        cropped_gray=cropped_gray,
        normalized_gray=normalized_gray,
        smoothed_gray=smoothed_gray,
    )


def show_preprocessing(result: PreprocessResult) -> None:
    figure, axes = plt.subplots(2, 2, figsize=(15, 8))
    axes[0, 0].imshow(result.original_rgb)
    if result.face_box is not None:
        x, y, width, height = result.face_box
        axes[0, 0].add_patch(plt.Rectangle((x, y), width, height, fill=False, edgecolor="lime", linewidth=2))
    axes[0, 0].set_title("input + detected face" if result.face_found else "input (no face found)")
    axes[0, 1].imshow(result.cropped_gray, cmap="gray", vmin=0, vmax=255)
    axes[0, 1].set_title("square crop, 112x112")
    axes[1, 0].imshow(result.normalized_gray, cmap="gray", vmin=0, vmax=255)
    axes[1, 0].set_title("after lighting normalization")
    axes[1, 1].imshow(result.smoothed_gray, cmap="gray", vmin=0, vmax=255)
    axes[1, 1].set_title("after Gaussian blur")
    for axis in axes.flat:
        axis.axis("off")
    plt.tight_layout()
    plt.show()