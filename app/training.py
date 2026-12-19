import json
import time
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
from app.vote_dataset import FERPlusVoteDataset, FERPLUS_CLASSES


TRIAL_RUN: bool = False      # True: 3 epochs to check the loss goes down. False: the full run.


@dataclass
class TrainingConfig:
    dataset_root: str = r"data/FERPlus/images"
    checkpoint_path: str = r"checkpoints/best_model_nkf_only.pth"          # full paths, so visualize.py finds them
    history_path: str = r"history/training_history_nkf_only.json"

    gated_checkpoint_path: str = r"checkpoints/best_model_with_gate.pth"
    gated_history_path: str = r"history/training_history_with_gate.json"

    use_reliability_gate: bool = False
    gate_loss_weight: float = 0.1

    initial_learning_rate: float = 5e-6
    epochs: int = 200
    batch_size: int = 64
    weight_decay: float = 1e-4
    learning_rate_decay: float = 0.98
    landmark_noise_ratio: float = 0.1                           # paper: 0.5 for FERPlus, 0.10 for RAF-DB
    random_erasing_scale: tuple[float, float] = (0.05, 0.05)    # RAF-DB: (0.02, 0.1)
    sam_rho: float = 0.05                                       # not given in the excerpt
    sam_start_epoch: int = 0                                  # plain Adam before this epoch, SAM after. 10**9 = Adam only
    new_layer_lr_multiplier: float = 1.0                        # raise to 10-20 if the loss barely moves
    use_balanced_sampling: bool = False                         # the paper keeps the imbalance for FERPlus/RAF-DB
    use_mixed_precision: bool = True                            # bfloat16, needs an RTX 30-series GPU or newer
    evaluate_every_epochs: int = 1                              # raise to 2 or 3 to validate less often
    num_workers: int = 6
    log_every_steps: int = 20

    csv_path: str = r"data/FERPlus/fer2013new.csv"
    use_soft_labels: bool = True        # False = majority-vote labels, the same as your folders

    patience: int = 15 # Number of epochs it will go through before stopping if no improvement.


# --- For voted dataset
class SoftTargetCrossEntropy(nn.Module):
    def forward(self, logits: Tensor, soft_targets: Tensor) -> Tensor:
        return -(soft_targets * torch.log_softmax(logits.float(), dim=1)).sum(dim=1).mean()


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
    # train_dataset = datasets.ImageFolder(
    #     f"{config.dataset_root}/train", transform=build_train_transforms(config.random_erasing_scale)
    # )
    # validation_dataset = datasets.ImageFolder(f"{config.dataset_root}/validation", transform=build_eval_transforms())
    # test_dataset = datasets.ImageFolder(f"{config.dataset_root}/test", transform=build_eval_transforms())


    train_dataset = FERPlusVoteDataset(config.dataset_root, config.csv_path, "train",
                                   build_train_transforms(config.random_erasing_scale), config.use_soft_labels)
    validation_dataset = FERPlusVoteDataset(config.dataset_root, config.csv_path, "validation",
                                            build_eval_transforms(), soft_labels=False)
    test_dataset = FERPlusVoteDataset(config.dataset_root, config.csv_path, "test",
                                    build_eval_transforms(), soft_labels=False)

    sampler = None
    if config.use_balanced_sampling:
        class_counts: np.ndarray = np.bincount(train_dataset.targets)
        sample_weights: list[float] = [1.0 / class_counts[label] for label in train_dataset.targets]
        sampler = WeightedRandomSampler(sample_weights, num_samples=len(train_dataset), replacement=True)

    workers: int = config.num_workers
    train_loader = DataLoader(
        train_dataset, batch_size=config.batch_size, shuffle=sampler is None, sampler=sampler,
        num_workers=workers, drop_last=True, pin_memory=True,
        persistent_workers=workers > 0, prefetch_factor=4 if workers > 0 else None,
    )
    evaluation_settings = dict(batch_size=config.batch_size, num_workers=workers, pin_memory=True,
                               persistent_workers=workers > 0)
    validation_loader = DataLoader(validation_dataset, **evaluation_settings)
    test_loader = DataLoader(test_dataset, **evaluation_settings)
    # return train_loader, validation_loader, test_loader, train_dataset.classes
    return train_loader, validation_loader, test_loader, FERPLUS_CLASSES


# ---------------- Train / evaluate ----------------
def train_one_epoch(
    model: NKF, loader: DataLoader, optimizer: SAM, criterion: nn.Module,
    device: torch.device, log_every_steps: int, use_sam: bool,
    use_mixed_precision: bool, gate_loss_weight: float,
) -> tuple[float, float]:
    model.train()
    total_main_loss: float = 0.0
    correct_predictions: int = 0
    samples_seen: int = 0
    autocast_enabled: bool = use_mixed_precision and device.type == "cuda"

    for step, (image_batch, label_batch) in enumerate(loader):
        image_batch = image_batch.to(device, non_blocking=True)
        label_batch = label_batch.to(device, non_blocking=True)

        # Pass 1: gradient at the current weights
        with torch.autocast(device.type, dtype=torch.bfloat16, enabled=autocast_enabled):
            logits, _, _ = model(image_batch)
        main_loss: Tensor = criterion(logits.float(), label_batch)
        total_loss: Tensor = main_loss + gate_loss_weight * model.gate_loss(label_batch)   # gate_loss is 0 when the gate is off
        total_loss.backward()

        if use_sam:
            optimizer.first_step(zero_grad=True)                       # nudge the weights uphill

            # Pass 2: gradient at the nudged weights (a fresh forward, so the gate state is fresh too)
            with torch.autocast(device.type, dtype=torch.bfloat16, enabled=autocast_enabled):
                second_logits, _, _ = model(image_batch)
            second_total_loss: Tensor = (
                criterion(second_logits.float(), label_batch)
                + gate_loss_weight * model.gate_loss(label_batch)
            )
            second_total_loss.backward()
            optimizer.second_step(zero_grad=True)                      # real update from the nudged point
        else:
            optimizer.base_optimizer.step()                            # plain Adam step
            optimizer.zero_grad()

        # Log the main loss only, so runs with the gate on and off stay comparable
        total_main_loss += main_loss.item() * image_batch.size(0)
        hard_labels: Tensor = label_batch.argmax(dim=1) if label_batch.ndim == 2 else label_batch
        correct_predictions += (logits.argmax(dim=1) == hard_labels).sum().item()
        samples_seen += image_batch.size(0)
        if step % log_every_steps == 0:
            print(f"    step {step:4d}/{len(loader)} | loss {main_loss.item():.4f}")

    return total_main_loss / samples_seen, correct_predictions / samples_seen


@torch.no_grad()
def evaluate(
    model: NKF, loader: DataLoader, device: torch.device, num_classes: int, use_mixed_precision: bool,
) -> tuple[float, float, list[float], float, list[float], float, list[float]]:
    model.eval()
    confusion_matrix: Tensor = torch.zeros((num_classes, num_classes), dtype=torch.int64)
    autocast_enabled: bool = use_mixed_precision and device.type == "cuda"

    for image_batch, label_batch in loader:
        with torch.autocast(device.type, dtype=torch.bfloat16, enabled=autocast_enabled):
            logits: Tensor = model(image_batch.to(device, non_blocking=True))[0]
        predictions: Tensor = logits.argmax(dim=1).cpu()
        labels: Tensor = label_batch.cpu()

        # Vectorized confusion matrix update (rows = true labels, cols = predictions)
        indices = labels * num_classes + predictions
        confusion_matrix += torch.bincount(indices, minlength=num_classes * num_classes).reshape(num_classes, num_classes)
    
    print("Confusion Matrix: \n", confusion_matrix, "\n")

    true_positives: Tensor = confusion_matrix.diag().float()
    false_positives: Tensor = confusion_matrix.sum(dim=0).float() - true_positives
    false_negatives: Tensor = confusion_matrix.sum(dim=1).float() - true_positives
    total_per_class: Tensor = confusion_matrix.sum(dim=1).float()

    # Micro-averaged overall metrics
    overall_accuracy: float = (true_positives.sum() / total_per_class.sum().clamp(min=1)).item()

    # Per-class metrics (note: per-class accuracy is mathematically equal to per-class recall)
    per_class_precision: Tensor = (true_positives / (true_positives + false_positives).clamp(min=1))
    per_class_recall: Tensor = (true_positives / (true_positives + false_negatives).clamp(min=1))
    per_class_f1: list[float] = (2 * ((per_class_precision * per_class_recall) / (per_class_precision + per_class_recall).clamp(min=1))).tolist()

    # Macro-averaged overall precision and recall (averages the per-class scores)
    overall_precision: float = (per_class_precision.sum().float() / num_classes).item()
    overall_recall: float = (per_class_recall.sum().float() / num_classes).item()   
    overall_f1: float = 2 * ((overall_precision * overall_recall) / (overall_precision + overall_recall))

    return overall_accuracy, overall_precision, per_class_precision.tolist(), overall_recall, per_class_recall.tolist(), overall_f1, per_class_f1


# ---------------- Main ----------------
def main() -> None:
    config = TrainingConfig()
    checkpoint_path = config.gated_checkpoint_path if config.use_reliability_gate else config.checkpoint_path
    history_path = config.gated_history_path if config.use_reliability_gate else config.history_path

    epochs: int = 3 if TRIAL_RUN else config.epochs
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    torch.backends.cudnn.benchmark = True                  # picks the fastest convolution algorithms
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True

    train_loader, validation_loader, test_loader, class_names = build_loaders(config)
    num_classes: int = len(class_names)
    print("device:", device, "| classes:", class_names, "| trial run:", TRIAL_RUN)

    model = NKF(
        num_classes=num_classes,
        landmark_noise_ratio=config.landmark_noise_ratio,
        use_reliability_gate=config.use_reliability_gate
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
    criterion = SoftTargetCrossEntropy() if config.use_soft_labels else nn.CrossEntropyLoss()

    history: dict[str, list[float]] = {"train_loss": [], "train_accuracy": [], "validation_accuracy": []}
    best_validation_accuracy: float = 0.0
    last_validation_accuracy: float = 0.0

    epochs_without_improvement: int = 0

    for epoch in range(epochs):
        use_sam: bool = epoch >= config.sam_start_epoch
        if epoch == config.sam_start_epoch:
            print("switching on SAM from this epoch")

        epoch_start: float = time.time()
        train_loss, train_accuracy = train_one_epoch(
            model, train_loader, optimizer, criterion, device,
            config.log_every_steps, use_sam, config.use_mixed_precision, config.gate_loss_weight,
        )
        scheduler.step()

        if (epoch + 1) % config.evaluate_every_epochs == 0 or epoch == epochs - 1:
            last_validation_accuracy, _, _, _, _, _, _ = evaluate(model, validation_loader, device, num_classes, config.use_mixed_precision)
            if last_validation_accuracy > best_validation_accuracy:
                best_validation_accuracy = last_validation_accuracy
                torch.save(model.state_dict(), checkpoint_path)
                epochs_without_improvement = 0
            else:
                epochs_without_improvement += config.evaluate_every_epochs

        history["train_loss"].append(train_loss)
        history["train_accuracy"].append(train_accuracy)
        history["validation_accuracy"].append(last_validation_accuracy)
        Path(history_path).write_text(json.dumps(history))

        print(
            f"epoch {epoch + 1:3d}/{epochs} | {'SAM ' if use_sam else 'Adam'} | loss {train_loss:.4f} | "
            f"train {train_accuracy:.4f} | val {last_validation_accuracy:.4f} | {time.time() - epoch_start:.0f}s"
        )
        if device.type == "cuda":
            print(f"    peak GPU memory: {torch.cuda.max_memory_allocated() / 1e9:.1f} GB")
            torch.cuda.reset_peak_memory_stats()
        
        if epochs_without_improvement >= config.patience:
            print(f"No improvement for {config.patience} epochs, stopping early.")
            break

    # Report the test score once, from the best validation epoch
    model.load_state_dict(torch.load(checkpoint_path, map_location=device))
    test_accuracy, test_precision, per_class_precision, test_recall, per_class_recall, test_f1, per_class_f1 = evaluate(model, test_loader, device, len(class_names), config.use_mixed_precision)
    print(f"test accuracy: {test_accuracy:.4f}")
    
    # Precision grid
    print(f"test precision: {test_precision:.4f}")
    for class_name, precision in zip(class_names, per_class_precision):
        print(f"  {class_name:10s} {precision:.3f}")
    
    # Recall grid
    print(f"test recall: {test_recall:.4f}")
    for class_name, recall in zip(class_names, per_class_recall):
        print(f"  {class_name:10s} {recall:.3f}")
    
    # F1 grid
    print(f"test f1: {test_f1:.4f}")
    for class_name, f1 in zip(class_names, per_class_f1):
        print(f"  {class_name:10s} {f1:.3f}")


if __name__ == "__main__":
    main()