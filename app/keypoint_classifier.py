from torch import Tensor
import torch.nn as nn


class KeypointClassifier(nn.Module):
    def __init__(self, num_classes: int = 7, feature_dim: int = 768) -> None:
        super().__init__()
        self.linear1: nn.Linear = nn.Linear(feature_dim, feature_dim)
        self.batch_norm: nn.BatchNorm1d = nn.BatchNorm1d(feature_dim)
        self.relu: nn.ReLU = nn.ReLU()
        self.linear2: nn.Linear = nn.Linear(feature_dim, num_classes)

    def forward(self, x: Tensor) -> Tensor:        # x: (B, 768)
        return self.linear2(self.relu(self.batch_norm(self.linear1(x))))