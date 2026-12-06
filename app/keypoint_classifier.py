from typing import override

from torch import Tensor
import torch.nn as nn


class KeypointClassifier(nn.Module):
    def __init__(self, num_classes: int = 8, feature_dim: int = 768, num_landmarks: int = 68) -> None:
        super().__init__()
        self.first_linear: nn.Linear = nn.Linear(num_landmarks * feature_dim, feature_dim)   # 52,224 -> 768
        self.batch_norm: nn.BatchNorm1d = nn.BatchNorm1d(feature_dim)
        self.activation: nn.ReLU = nn.ReLU()
        self.second_linear: nn.Linear = nn.Linear(feature_dim, num_classes)

    @override
    def forward(self, refined_features: Tensor) -> Tensor:          # (B, 68, 768)
        hidden: Tensor = self.activation(self.batch_norm(self.first_linear(refined_features.flatten(1))))
        return self.second_linear(hidden)