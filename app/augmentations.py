import io
import random

import numpy as np
from PIL import Image
from torchvision import transforms

IMAGE_SIZE: int = 112
IMAGENET_MEAN: list[float] = [0.485, 0.456, 0.406]   # check against POSTER's transforms
IMAGENET_STD: list[float] = [0.229, 0.224, 0.225]


# Module-level classes (not lambdas) so DataLoader workers on Windows can pickle them
class IdentityTransform:
    def __call__(self, image: Image.Image) -> Image.Image:
        return image


class AddGaussianNoise:
    def __init__(self, standard_deviation: float = 10.0) -> None:
        self.standard_deviation: float = standard_deviation

    def __call__(self, image: Image.Image) -> Image.Image:
        pixels: np.ndarray = np.asarray(image).astype(np.float32)
        noisy: np.ndarray = pixels + np.random.normal(0, self.standard_deviation, pixels.shape)
        return Image.fromarray(np.clip(noisy, 0, 255).astype(np.uint8))


class PowerLawTransform:
    def __init__(self, gamma_range: tuple[float, float] = (0.6, 1.6)) -> None:
        self.gamma_range: tuple[float, float] = gamma_range

    def __call__(self, image: Image.Image) -> Image.Image:
        gamma: float = random.uniform(*self.gamma_range)
        pixels: np.ndarray = (np.asarray(image).astype(np.float32) / 255.0) ** gamma
        return Image.fromarray((pixels * 255).astype(np.uint8))


class JPEGCompression:
    def __init__(self, quality_range: tuple[int, int] = (30, 90)) -> None:
        self.quality_range: tuple[int, int] = quality_range

    def __call__(self, image: Image.Image) -> Image.Image:
        buffer: io.BytesIO = io.BytesIO()
        image.save(buffer, format="JPEG", quality=random.randint(*self.quality_range))
        buffer.seek(0)
        return Image.open(buffer).convert("RGB")


def build_train_transforms(random_erasing_scale: tuple[float, float]) -> transforms.Compose:
    # Stage 1: scale, rotation, translation, flip (paper: ±15%, ±30°, ±15px, 50% flip)
    geometric_stage = [
        transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),    # bilinear by default
        transforms.RandomAffine(
            degrees=30,
            translate=(15 / IMAGE_SIZE, 15 / IMAGE_SIZE),
            scale=(0.85, 1.15),
        ),
        transforms.RandomHorizontalFlip(0.5),
    ]
    # Stage 2: pick one of ten effects at random
    one_of_stage = transforms.RandomChoice([
        AddGaussianNoise(),
        transforms.GaussianBlur(kernel_size=5, sigma=(0.1, 2.0)),
        transforms.Grayscale(num_output_channels=3),
        transforms.ColorJitter(contrast=0.5),                      # contrast adjustment
        transforms.ColorJitter(0.4, 0.4, 0.4, 0.05),               # color jittering
        PowerLawTransform(),
        transforms.RandomEqualize(p=1.0),                          # histogram equalization
        JPEGCompression(),
        transforms.ColorJitter(brightness=0.5),                    # lighting adjustment
        IdentityTransform(),
    ])
    # Stage 3: to tensor, normalize, random erasing
    tensor_stage = [
        transforms.ToTensor(),
        transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
        transforms.RandomErasing(p=0.5, scale=random_erasing_scale, value=0),
    ]
    return transforms.Compose([*geometric_stage, one_of_stage, *tensor_stage])


def build_eval_transforms() -> transforms.Compose:
    return transforms.Compose([
        transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
        transforms.ToTensor(),
        transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
    ])