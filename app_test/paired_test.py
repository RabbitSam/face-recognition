import numpy as np
import torch
from scipy.stats import binomtest
from sklearn.metrics import f1_score
from torch.utils.data import DataLoader
from torchvision import datasets


from app.vote_dataset import FERPLUS_CLASSES, FERPlusVoteDataset
from app_test.evaluate_test import TrainingConfig
from app.augmentations import build_eval_transforms
from app.nkf import NKF
from app.main import load_trained_model, load_trained_gated_model


@torch.no_grad()
def collect_predictions(model, loader, device):
    model.eval()
    labels, predictions = [], []
    for images, targets in loader:
        logits = model(images.to(device))[0]
        predictions.append(logits.argmax(dim=1).cpu())
        labels.append(targets)
    return torch.cat(labels).numpy(), torch.cat(predictions).numpy()


if __name__ == "__main__":
    config : TrainingConfig = TrainingConfig()    

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # test_dataset = datasets.ImageFolder(f"{config.dataset_root}/test", transform=build_eval_transforms())
    # class_names: list[str] = test_dataset.classes

    test_dataset = FERPlusVoteDataset(config.dataset_root, config.csv_path, "test",
                                    build_eval_transforms(), soft_labels=False)
    class_names = FERPLUS_CLASSES
    test_loader = DataLoader(test_dataset, batch_size=config.batch_size, num_workers=0)

    model_off: NKF = load_trained_model(len(class_names), device)
    model_on: NKF = load_trained_gated_model(len(class_names), device)

    labels, preds_off = collect_predictions(model_off, test_loader, device)    
    _, preds_on = collect_predictions(model_on, test_loader, device) 

    correct_off, correct_on = preds_off == labels, preds_on == labels
    only_on = int((~correct_off & correct_on).sum())      # images only the gated model gets right
    only_off = int((correct_off & ~correct_on).sum())     # images only the original gets right
    print(f"gate right / original wrong: {only_on} | original right / gate wrong: {only_off}")
    print("McNemar exact p-value:", binomtest(only_on, only_on + only_off, 0.5).pvalue)

    rng = np.random.default_rng(0)
    class_ids = list(range(8))
    differences = []
    for _ in range(2000):
        sample = rng.integers(0, len(labels), len(labels))
        differences.append(
            f1_score(labels[sample], preds_on[sample], labels=class_ids, average="macro", zero_division=0)
            - f1_score(labels[sample], preds_off[sample], labels=class_ids, average="macro", zero_division=0)
        )
    print("macro-F1 difference, 95% bootstrap interval:", np.percentile(differences, [2.5, 97.5]))

    print("\n")

    