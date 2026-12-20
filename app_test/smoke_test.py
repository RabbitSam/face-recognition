import math
import random
import time

import torch
import torch.nn as nn
from torch import Tensor
from torchvision import datasets

from app.nkf import NKF      
from app.augmentations import build_eval_transforms
from app.vote_dataset import FERPLUS_CLASSES, FERPlusVoteDataset
from app.globals import IMAGE_SIZE

DATASET_ROOT: str = r"data/FERPlus/images"
CSV_PATH: str = r"data/FERPlus/fer2013new.csv"


def report(name: str, passed: bool, detail: str = "") -> bool:
    print(f"[{'PASS' if passed else 'FAIL'}] {name} {detail}")
    return passed


# ---------------- 1. Shapes ----------------
def check_shapes(model: NKF, device: torch.device, num_classes: int) -> bool:
    model.train()
    image_batch: Tensor = torch.randn(4, 3, IMAGE_SIZE, IMAGE_SIZE, device=device)
    logits, refined_features, landmark_coordinates = model(image_batch)
    shapes_ok: bool = (
        logits.shape == (4, num_classes)
        and refined_features.shape == (4, 68, 768)
        and landmark_coordinates.shape == (4, 68, 2)
    )
    return report(
        "output shapes", shapes_ok,
        f"logits {tuple(logits.shape)}, features {tuple(refined_features.shape)}, "
        f"landmarks {tuple(landmark_coordinates.shape)}",
    )


# ---------------- 2. Frozen face alignment network ----------------
def check_freezing(model: NKF) -> None:
    fan = model.global_network.fan
    model.train()    # the override should keep the alignment network in eval mode
    report("alignment weights frozen", all(not p.requires_grad for p in fan.parameters()))
    report("alignment stays in eval mode after model.train()", not fan.training)
    frozen: int = sum(p.numel() for p in fan.parameters())
    trainable: int = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"       frozen parameters: {frozen:,} | trainable parameters: {trainable:,}")


# ---------------- 3. Gradients reach the right layers (and only those) ----------------
def check_gradient_flow(model: NKF, device: torch.device, num_classes: int) -> None:
    model.train()
    model.zero_grad()
    image_batch: Tensor = torch.randn(8, 3, IMAGE_SIZE, IMAGE_SIZE, device=device)
    label_batch: Tensor = torch.randint(0, num_classes, (8,), device=device)
    logits, _, _ = model(image_batch)
    nn.CrossEntropyLoss()(logits, label_batch).backward()

    global_network, keypoint_network = model.global_network, model.keypoint_network
    should_learn: dict[str, nn.Module] = {
        "bbn": global_network.bbn,
        "alignment_early_conv": global_network.alignment_early_conv,
        "alignment_late_conv": global_network.alignment_late_conv,
        "fusion_conv": global_network.fusion_conv,
        "rkfa": keypoint_network.rkfa,
        "classifier": keypoint_network.classifier,
    }
    for name, module in should_learn.items():
        gradients: list[Tensor] = [p.grad for p in module.parameters() if p.grad is not None]
        has_signal: bool = len(gradients) > 0 and any(g.abs().sum() > 0 for g in gradients)
        has_bad_values: bool = any(not torch.isfinite(g).all() for g in gradients)
        report(f"gradients reach {name}", has_signal and not has_bad_values)
    report(
        "no gradients in the frozen alignment network",
        all(p.grad is None for p in global_network.fan.parameters()),
    )


# ---------------- 4. Landmark noise: on in training, off in eval ----------------
@torch.no_grad()
def check_landmark_noise(model: NKF, device: torch.device) -> None:
    image_batch: Tensor = torch.randn(4, 3, IMAGE_SIZE, IMAGE_SIZE, device=device)
    keypoint_network = model.keypoint_network

    model.eval()
    first_eval, _, _ = model(image_batch)
    second_eval, _, _ = model(image_batch)
    report("eval mode is deterministic (no noise)", torch.allclose(first_eval, second_eval, atol=1e-5))

    model.train()
    original_ratio: float = keypoint_network.landmark_noise_ratio
    keypoint_network.landmark_noise_ratio = 0.0
    first_clean, _, _ = model(image_batch)
    second_clean, _, _ = model(image_batch)
    report("train mode with noise ratio 0 is deterministic", torch.allclose(first_clean, second_clean, atol=1e-5))

    keypoint_network.landmark_noise_ratio = max(original_ratio, 0.1)
    first_noisy, _, _ = model(image_batch)
    second_noisy, _, _ = model(image_batch)
    report("train mode with noise changes the output", not torch.allclose(first_noisy, second_noisy, atol=1e-5))
    keypoint_network.landmark_noise_ratio = original_ratio


# ---------------- 5. Overfit test: memorize 16 images ----------------
def check_overfit(
    model: NKF, dataset: datasets.ImageFolder, device: torch.device,
    num_images: int = 16, steps: int = 100,
) -> None:
    indices: list[int] = random.Random(0).sample(range(len(dataset)), num_images)   # a mix of classes
    image_batch: Tensor = torch.stack([dataset[index][0] for index in indices]).to(device)
    label_batch: Tensor = torch.tensor([dataset[index][1] for index in indices], device=device)

    model.train()
    model.keypoint_network.landmark_noise_ratio = 0.0     # remove the randomness for this test
    trainable_parameters = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.Adam(trainable_parameters, lr=1e-4)   # larger than the paper's 5e-6 on purpose
    criterion = nn.CrossEntropyLoss()

    losses: list[float] = []
    for step in range(steps):
        optimizer.zero_grad()
        logits, _, _ = model(image_batch)
        loss: Tensor = criterion(logits, label_batch)
        loss.backward()
        optimizer.step()
        losses.append(loss.item())
        if step % 10 == 0 or step == steps - 1:
            accuracy: float = (logits.argmax(dim=1) == label_batch).float().mean().item()
            print(f"       step {step:3d} | loss {loss.item():.4f} | accuracy {accuracy:.2f}")

    report(
        "overfit: loss falls on a fixed batch",
        losses[-1] < 0.1 * losses[0] or losses[-1] < 0.05,
        f"({losses[0]:.3f} -> {losses[-1]:.3f})",
    )


# ---------------- 6. Speed and memory ----------------
def check_speed(model: NKF, device: torch.device, num_classes: int, train_set_size: int, batch_size: int = 64) -> None:
    model.train()
    model.keypoint_network.landmark_noise_ratio = 0.1
    optimizer = torch.optim.Adam([p for p in model.parameters() if p.requires_grad], lr=1e-6)
    criterion = nn.CrossEntropyLoss()
    image_batch: Tensor = torch.randn(batch_size, 3, IMAGE_SIZE, IMAGE_SIZE, device=device)
    label_batch: Tensor = torch.randint(0, num_classes, (batch_size,), device=device)

    def one_step() -> None:
        optimizer.zero_grad()
        criterion(model(image_batch)[0], label_batch).backward()
        optimizer.step()

    one_step()                                      # warm-up
    if device.type == "cuda":
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
    start: float = time.time()
    for _ in range(5):
        one_step()
    if device.type == "cuda":
        torch.cuda.synchronize()
    seconds_per_step: float = (time.time() - start) / 5

    steps_per_epoch: int = math.ceil(train_set_size / batch_size)
    print(f"       one plain step (batch {batch_size}): {seconds_per_step:.2f}s")
    print(f"       with SAM (2 passes): ~{2 * seconds_per_step:.2f}s per step, "
          f"~{2 * seconds_per_step * steps_per_epoch / 60:.1f} min per epoch (GPU compute only)")
    print(f"       200 epochs would take roughly {2 * seconds_per_step * steps_per_epoch * 200 / 3600:.1f} hours")
    if device.type == "cuda":
        print(f"       peak GPU memory: {torch.cuda.max_memory_allocated() / 1e9:.1f} GB")


if __name__ == "__main__":
    device: torch.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("device:", device)

    # train_dataset = datasets.ImageFolder(f"{DATASET_ROOT}/train", transform=build_eval_transforms())
    # num_classes: int = len(train_dataset.classes)
    # print("classes:", train_dataset.classes)

    train_dataset = FERPlusVoteDataset(DATASET_ROOT, CSV_PATH, "train",
                                    build_eval_transforms(), soft_labels=False)
    num_classes = len(FERPLUS_CLASSES)
    print("classes:", FERPLUS_CLASSES)

    model: NKF = NKF(
        num_classes=num_classes,
        landmark_noise_ratio=0.1,
    ).to(device)

    if check_shapes(model, device, num_classes):       # stop here if the shapes are wrong
        check_freezing(model)
        check_gradient_flow(model, device, num_classes)
        check_landmark_noise(model, device)
        check_speed(model, device, num_classes, len(train_dataset))
        check_overfit(model, train_dataset, device)     # last, because it changes the weights