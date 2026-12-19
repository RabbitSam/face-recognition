import csv
from pathlib import Path

import torch
from PIL import Image
from torch import Tensor
from torch.utils.data import Dataset

# Column order of fer2013new.csv. This is the new label order, not the alphabetical ImageFolder order.
FERPLUS_CLASSES: list[str] = [
    "neutral", "happiness", "suprise", "sadness", "anger", "disgust", "fear", "contempt",
]


class FERPlusVoteDataset(Dataset):
    """Images come from images_root/<split>/**.png, labels come from the CSV votes.

    soft_labels=True  -> target is the vote distribution, a float tensor of shape (8,)   (use for training)
    soft_labels=False -> target is the majority class index, an int                      (use for validation/test)
    """

    def __init__(self, images_root: str, csv_path: str, split: str, transform, soft_labels: bool) -> None:
        self.transform = transform
        self.soft_labels: bool = soft_labels
        path_by_name: dict[str, Path] = {p.name: p for p in (Path(images_root) / split).rglob("*.png")}

        self.image_paths: list[Path] = []
        self.vote_distributions: list[Tensor] = []
        self.targets: list[int] = []                 # majority class per image, also used by the balanced sampler

        with open(csv_path, newline="") as csv_file:
            for row in csv.reader(csv_file):
                if len(row) < 12 or row[1] not in path_by_name or not row[2].strip().isdigit():
                    continue                         # skips a header row and images outside this split
                votes: list[int] = [int(value or 0) for value in row[2:10]]
                unknown_votes: int = int(row[10] or 0)
                not_face_votes: int = int(row[11] or 0)
                top_votes: int = max(votes)
                if top_votes <= unknown_votes or top_votes <= not_face_votes:
                    continue                         # the paper excludes 'unknown' and 'non-face'
                self.image_paths.append(path_by_name[row[1]])
                self.vote_distributions.append(torch.tensor(votes, dtype=torch.float32) / sum(votes))
                self.targets.append(votes.index(top_votes))

    def __len__(self) -> int:
        return len(self.targets)

    def __getitem__(self, index: int):
        image: Image.Image = Image.open(self.image_paths[index]).convert("RGB")
        target = self.vote_distributions[index] if self.soft_labels else self.targets[index]
        return self.transform(image), target