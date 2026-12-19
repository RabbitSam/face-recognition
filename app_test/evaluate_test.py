import torch
from torch.utils.data import DataLoader
from torchvision import datasets

from app.augmentations import build_eval_transforms
from app.nkf import NKF
from app.training import TrainingConfig, evaluate
from app.vote_dataset import FERPLUS_CLASSES, FERPlusVoteDataset

if __name__ == "__main__":
    config = TrainingConfig()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # test_dataset = datasets.ImageFolder(f"{config.dataset_root}/test", transform=build_eval_transforms())
    # class_names: list[str] = test_dataset.classes
    test_dataset = FERPlusVoteDataset(config.dataset_root, config.csv_path, "test",
                                    build_eval_transforms(), soft_labels=False)
    class_names = FERPLUS_CLASSES
    test_loader = DataLoader(test_dataset, batch_size=config.batch_size, num_workers=0)

    # Original NKF
    model = NKF(len(class_names)).to(device)
    model.load_state_dict(torch.load(config.checkpoint_path, map_location=device))

    print("Model: Original NKF")
    print("=====================")

    test_accuracy, test_precision, per_class_precision, test_recall, per_class_recall, test_f1, per_class_f1 = evaluate(model, test_loader, device, len(class_names), config.use_mixed_precision)
    print(f"test accuracy: {test_accuracy:.4f}\n")
    
    # Precision grid
    print(f"test precision: {test_precision:.4f}")
    for class_name, precision in zip(class_names, per_class_precision):
        print(f"  {class_name:10s} {precision:.3f}")
    
    print("\n")
    # Recall grid
    print(f"test recall: {test_recall:.4f}")
    for class_name, recall in zip(class_names, per_class_recall):
        print(f"  {class_name:10s} {recall:.3f}")
    
    print("\n")
    # F1 grid
    print(f"test f1: {test_f1:.4f}")
    for class_name, f1 in zip(class_names, per_class_f1):
        print(f"  {class_name:10s} {f1:.3f}")
    
    print("\n")
    # With Heteroscedastic Uncertainty Weights Gating
    model = NKF(len(class_names), landmark_noise_ratio=config.landmark_noise_ratio, use_reliability_gate=True).to(device)
    model.load_state_dict(torch.load(config.gated_checkpoint_path, map_location=device))

    print("Model: Heteroscedastic Uncertainty Weights Gating")
    print("==================================================")

    test_accuracy, test_precision, per_class_precision, test_recall, per_class_recall, test_f1, per_class_f1 = evaluate(model, test_loader, device, len(class_names), config.use_mixed_precision)
    print(f"test accuracy: {test_accuracy:.4f}\n")
    
    # Precision grid
    print(f"test precision: {test_precision:.4f}")
    for class_name, precision in zip(class_names, per_class_precision):
        print(f"  {class_name:10s} {precision:.3f}")
    
    print("\n")
    # Recall grid
    print(f"test recall: {test_recall:.4f}")
    for class_name, recall in zip(class_names, per_class_recall):
        print(f"  {class_name:10s} {recall:.3f}")

    print("\n")
    # F1 grid
    print(f"test f1: {test_f1:.4f}")
    for class_name, f1 in zip(class_names, per_class_f1):
        print(f"  {class_name:10s} {f1:.3f}")
    
    