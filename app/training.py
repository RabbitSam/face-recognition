import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch import Tensor
from torch.optim.lr_scheduler import ExponentialLR
from torch.utils.data import DataLoader, WeightedRandomSampler
from torchvision import datasets

from app.augmentations import build_train_transforms, build_eval_transforms
from app.nkf import NKF

TRIAL_RUN: bool = False      # True: 3 epochs to check the loss goes down. False: the full run.


@dataclass
class TrainingConfig:
    dataset_root: str = r"data/FERPlus/images"
    checkpoint_path: str = r"checkpoints/best_model.pth"          # full paths, so visualize.py finds them
    history_path: str = r"history/training_history.json"
    initial_learning_rate: float = 5e-6
    epochs: int = 200
    batch_size: int = 64
    weight_decay: float = 1e-4
    learning_rate_decay: float = 0.98
    landmark_noise_ratio: float = 0.1                       # paper: 0.5 for FERPlus, 0.10 for RAF-DB
    random_erasing_scale: tuple[float, float] = (0.05, 0.05)    # RAF-DB: (0.02, 0.1)
    sam_rho: float = 0.05                                   # not given in the excerpt
    new_layer_lr_multiplier: float = 1.0                    # raise to 10-20 if the loss barely moves
    use_balanced_sampling: bool = False                     # the paper keeps the imbalance for FERPlus/RAF-DB
    num_workers: int = 4
    log_every_steps: int = 20


# ---------------- SAM optimizer (two-step wrapper around a base optimizer) ----------------
class SAM(torch.optim.Optimizer):
    def __init__(self, parameters, base_optimizer, rho: float = 0.05, **kwargs) -> None:
        super().__init__(parameters, dict(rho=rho, **kwargs))
        self.base_optimizer = base_optimizer(self.param_groups, **kwargs)
        self.param_groups = self.base_optimizer.param_groups

    @torch.no_grad()
    def first_step(self, zero_grad: bool = False) -> None:
        gradient_norm: Tensor = self._gradient_norm()
        for group in self.param_groups:
            scale: Tensor = group["rho"] / (gradient_norm + 1e-12)
            for parameter in group["params"]:
                if parameter.grad is None:
                    continue
                self.state[parameter]["original_parameter"] = parameter.data.clone()
                parameter.add_(parameter.grad * scale.to(parameter))     # climb to the "worst nearby" point
        if zero_grad:
            self.zero_grad()

    @torch.no_grad()
    def second_step(self, zero_grad: bool = False) -> None:
        for group in self.param_groups:
            for parameter in group["params"]:
                if parameter.grad is None:
                    continue
                parameter.data = self.state[parameter]["original_parameter"]   # go back
        self.base_optimizer.step()                                              # step with the new gradient
        if zero_grad:
            self.zero_grad()

    def _gradient_norm(self) -> Tensor:
        norms: list[Tensor] = [
            parameter.grad.norm(p=2)
            for group in self.param_groups for parameter in group["params"]
            if parameter.grad is not None
        ]
        return torch.norm(torch.stack(norms), p=2)


# ---------------- Data ----------------
def build_loaders(config: TrainingConfig) -> tuple[DataLoader, DataLoader, DataLoader, list[str]]:
    train_dataset = datasets.ImageFolder(
        f"{config.dataset_root}/train", transform=build_train_transforms(config.random_erasing_scale)
    )
    validation_dataset = datasets.ImageFolder(f"{config.dataset_root}/validation", transform=build_eval_transforms())
    test_dataset = datasets.ImageFolder(f"{config.dataset_root}/test", transform=build_eval_transforms())

    sampler = None
    if config.use_balanced_sampling:
        class_counts: np.ndarray = np.bincount(train_dataset.targets)
        sample_weights: list[float] = [1.0 / class_counts[label] for label in train_dataset.targets]
        sampler = WeightedRandomSampler(sample_weights, num_samples=len(train_dataset), replacement=True)

    train_loader = DataLoader(
        train_dataset, batch_size=config.batch_size, shuffle=sampler is None, sampler=sampler,
        num_workers=config.num_workers, drop_last=True, persistent_workers=config.num_workers > 0,
    )
    validation_loader = DataLoader(validation_dataset, batch_size=config.batch_size, num_workers=config.num_workers)
    test_loader = DataLoader(test_dataset, batch_size=config.batch_size, num_workers=config.num_workers)
    return train_loader, validation_loader, test_loader, train_dataset.classes


# ---------------- Train / evaluate ----------------
def train_one_epoch(
    model: NKF, loader: DataLoader, optimizer: SAM, criterion: nn.Module,
    device: torch.device, log_every_steps: int,
) -> tuple[float, float]:
    model.train()
    total_loss: float = 0.0
    correct_predictions: int = 0
    samples_seen: int = 0

    for step, (image_batch, label_batch) in enumerate(loader):
        image_batch, label_batch = image_batch.to(device), label_batch.to(device)

        # SAM pass 1: gradient at the current weights, then nudge the weights uphill
        logits, _, _ = model(image_batch)
        loss: Tensor = criterion(logits, label_batch)
        loss.backward()
        optimizer.first_step(zero_grad=True)

        # SAM pass 2: gradient at the nudged weights, then the real update
        second_logits, _, _ = model(image_batch)
        criterion(second_logits, label_batch).backward()
        optimizer.second_step(zero_grad=True)

        total_loss += loss.item() * image_batch.size(0)
        correct_predictions += (logits.argmax(dim=1) == label_batch).sum().item()
        samples_seen += image_batch.size(0)
        if step % log_every_steps == 0:
            print(f"    step {step:4d}/{len(loader)} | loss {loss.item():.4f}")

    return total_loss / samples_seen, correct_predictions / samples_seen


@torch.no_grad()
def evaluate(model: NKF, loader: DataLoader, device: torch.device, num_classes: int) -> tuple[float, list[float]]:
    model.eval()
    correct_per_class: Tensor = torch.zeros(num_classes)
    total_per_class: Tensor = torch.zeros(num_classes)
    for image_batch, label_batch in loader:
        predictions: Tensor = model(image_batch.to(device))[0].argmax(dim=1).cpu()
        for label, prediction in zip(label_batch, predictions):
            total_per_class[label] += 1
            correct_per_class[label] += int(label == prediction)
    overall_accuracy: float = (correct_per_class.sum() / total_per_class.sum()).item()
    return overall_accuracy, (correct_per_class / total_per_class.clamp(min=1)).tolist()


def main() -> None:
    config = TrainingConfig()
    epochs: int = 3 if TRIAL_RUN else config.epochs
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    train_loader, validation_loader, test_loader, class_names = build_loaders(config)
    num_classes: int = len(class_names)
    print("device:", device, "| classes:", class_names, "| trial run:", TRIAL_RUN)

    model = NKF(
        num_classes=num_classes,
        landmark_noise_ratio=config.landmark_noise_ratio,
    ).to(device)

    # The FAN is already frozen inside GlobalFeatureNet. Two parameter groups: pretrained backbone, new layers.
    bbn_params = list(model.global_network.bbn.parameters())
    bbn_ids = {id(parameter) for parameter in bbn_params}
    new_layer_parameters = [
        parameter for parameter in model.parameters()
        if parameter.requires_grad and id(parameter) not in bbn_ids
    ]
    optimizer = SAM(
        [
            {"params": bbn_params, "lr": config.initial_learning_rate},
            {"params": new_layer_parameters, "lr": config.initial_learning_rate * config.new_layer_lr_multiplier},
        ],
        torch.optim.Adam, rho=config.sam_rho, lr=config.initial_learning_rate, weight_decay=config.weight_decay,
    )
    scheduler = ExponentialLR(optimizer.base_optimizer, gamma=config.learning_rate_decay)
    criterion = nn.CrossEntropyLoss()

    history: dict[str, list[float]] = {"train_loss": [], "train_accuracy": [], "validation_accuracy": []}
    best_validation_accuracy: float = 0.0

    for epoch in range(epochs):
        train_loss, train_accuracy = train_one_epoch(
            model, train_loader, optimizer, criterion, device, config.log_every_steps
        )
        validation_accuracy, _ = evaluate(model, validation_loader, device, num_classes)
        scheduler.step()

        history["train_loss"].append(train_loss)
        history["train_accuracy"].append(train_accuracy)
        history["validation_accuracy"].append(validation_accuracy)
        Path(config.history_path).write_text(json.dumps(history))
        print(f"epoch {epoch + 1:3d}/{epochs} | loss {train_loss:.4f} | train {train_accuracy:.4f} | val {validation_accuracy:.4f}")

        if validation_accuracy > best_validation_accuracy:
            best_validation_accuracy = validation_accuracy
            torch.save(model.state_dict(), config.checkpoint_path)

    # Report the test score once, from the best validation epoch
    model.load_state_dict(torch.load(config.checkpoint_path, map_location=device))
    test_accuracy, per_class_accuracy = evaluate(model, test_loader, device, num_classes)
    print(f"test accuracy: {test_accuracy:.4f}")
    for class_name, accuracy in zip(class_names, per_class_accuracy):
        print(f"  {class_name:10s} {accuracy:.3f}")


if __name__ == "__main__":
    main()