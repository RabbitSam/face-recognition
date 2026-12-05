from torch import Tensor
from torch.utils.data import DataLoader
from torchvision import datasets, transforms
from app.augmentations import build_train_transforms, build_eval_transforms


def build_datasets(root_directory: str, random_erasing_scale: tuple[float, float] = (0.05, 0.05)) -> dict[str, datasets.ImageFolder]:
    return {
        "train": datasets.ImageFolder(f"{root_directory}/train", transform=build_train_transforms(random_erasing_scale)),
        "validation": datasets.ImageFolder(f"{root_directory}/validation", transform=build_eval_transforms()),
        "test": datasets.ImageFolder(f"{root_directory}/test", transform=build_eval_transforms()),
    }


if __name__ == "__main__":
    split_datasets = build_datasets(r"D:\data\FERPlus\images")
    train_dataset = split_datasets["train"]
    print(train_dataset.classes)        # class names, in label order
    print(train_dataset.class_to_idx)   # name -> number
    print({name: len(data) for name, data in split_datasets.items()})

    train_loader = DataLoader(train_dataset, batch_size=32, shuffle=True, num_workers=2)
    image_batch, label_batch = next(iter(train_loader))
    print(image_batch.shape, label_batch[:8])   # [32, 3, 112, 112]