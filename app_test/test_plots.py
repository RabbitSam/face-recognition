import matplotlib.pyplot as plt
import torch
from torch import Tensor
from app.augmentations import IMAGENET_MEAN, IMAGENET_STD
from app.global_feature_network import FAN
from app.rkfa import NASAL_BASE_INDEX
from torchvision import transforms, datasets
import random

from app.vote_dataset import FERPLUS_CLASSES, FERPlusVoteDataset


IMAGE_SIZE = 112


# ---------------- Data (no random augmentation, so what you see is what the model sees) ----------------
def build_eval_transforms() -> transforms.Compose:
    return transforms.Compose([
        transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
        transforms.ToTensor(),
        transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
    ])


# ---------------- Drawing helpers ----------------
def denormalize(image_tensor: Tensor) -> Tensor:
    # (3, H, W) normalized -> (H, W, 3) in [0, 1] for matplotlib
    mean: Tensor = torch.tensor(IMAGENET_MEAN).view(3, 1, 1)
    std: Tensor = torch.tensor(IMAGENET_STD).view(3, 1, 1)
    return (image_tensor * std + mean).clamp(0, 1).permute(1, 2, 0)


def draw_landmarks(
    axis: plt.Axes, image_tensor: Tensor, landmark_coordinates: Tensor, title: str
) -> None:
    # landmark_coordinates: (68, 2), (x, y) in pixels of the 112x112 image
    axis.imshow(denormalize(image_tensor))
    axis.scatter(landmark_coordinates[:, 0], landmark_coordinates[:, 1], s=8, c="lime")
    nasal_base: Tensor = landmark_coordinates[NASAL_BASE_INDEX]
    axis.scatter(nasal_base[0], nasal_base[1], s=60, c="red", marker="x")   # should sit under the nose
    axis.set_title(title, fontsize=8)
    axis.axis("off")


# ---------------- Plot 1: predicted landmarks on random images ----------------
def plot_predicted_landmarks(
    face_alignment_network: FAN,
    dataset: datasets.ImageFolder | FERPlusVoteDataset,
    num_images: int = 6,
    save_path: str | None = None,
) -> None:
    face_alignment_network.eval()
    chosen_indices: list[int] = random.sample(range(len(dataset)), num_images)
    image_batch: Tensor = torch.stack([dataset[index][0] for index in chosen_indices])  # (N,3,112,112)

    with torch.no_grad():
        _, _, landmark_coordinates = face_alignment_network(image_batch)               # (N,68,2)

    figure, axes = plt.subplots(1, num_images, figsize=(3 * num_images, 3.6))
    for column, axis in enumerate(axes):
        label_name: str = dataset.classes[dataset[chosen_indices[column]][1]]
        draw_landmarks(axis, image_batch[column], landmark_coordinates[column], label_name)
    figure.suptitle("Green = 68 landmarks, red X = nasal base (index 33)")
    plt.tight_layout()
    if save_path is not None:
        figure.savefig(save_path, dpi=150)
    plt.show()


# ---------------- Plot 2: four interpretations of the raw output ----------------
def compare_landmark_interpretations(
    face_alignment_network: FAN,
    dataset: datasets.ImageFolder | FERPlusVoteDataset,
    image_index: int = 0,
    save_path: str | None = None,
) -> None:
    face_alignment_network.eval()
    image_tensor: Tensor = dataset[image_index][0]

    with torch.no_grad():
        _, _, landmark_coordinates = face_alignment_network(image_tensor.unsqueeze(0))

    # The FAN wrapper returns view(-1, 68, 2) * 112, so undo that to recover the raw 136 values
    raw_output: Tensor = (landmark_coordinates[0] / IMAGE_SIZE).reshape(-1)             # (136,)

    interpretations: dict[str, Tensor] = {
        "interleaved x,y\n* 112": raw_output.view(68, 2) * IMAGE_SIZE,
        "interleaved\n(v + 0.5) * 112": (raw_output.view(68, 2) + 0.5) * IMAGE_SIZE,
        "all x then all y\n* 112": raw_output.view(2, 68).T * IMAGE_SIZE,
        "all x then all y\n(v + 0.5) * 112": (raw_output.view(2, 68).T + 0.5) * IMAGE_SIZE,
    }

    figure, axes = plt.subplots(1, 4, figsize=(14, 4))
    for axis, (name, coordinates) in zip(axes, interpretations.items()):
        draw_landmarks(axis, image_tensor, coordinates, name)
    plt.tight_layout()
    if save_path is not None:
        figure.savefig(save_path, dpi=150)
    plt.show()


# ---------------- Run ----------------
if __name__ == "__main__":
    face_alignment_network: FAN = FAN()

    test_dataset = FERPlusVoteDataset(config.dataset_root, config.csv_path, "test",
                                    build_eval_transforms(), soft_labels=False)
    class_names = FERPLUS_CLASSES

    plot_predicted_landmarks(face_alignment_network, test_dataset, num_images=6)
    compare_landmark_interpretations(
        face_alignment_network, test_dataset, image_index=random.randrange(len(test_dataset))
    )