from typing import override

import torch
import torch.nn as nn
from torch import Tensor
from app.globals import NASAL_BASE_INDEX


class RKFA(nn.Module):
    def __init__(self, feature_dim: int = 768, nasal_base_index: int = NASAL_BASE_INDEX) -> None:
        super().__init__()
        self.nasal_base_index: int = nasal_base_index
        self.attention_linear: nn.Linear = nn.Linear(feature_dim * 2, feature_dim)   # N x 2 x 768 -> N x 768

    @override
    def forward(self, keypoint_features: Tensor, anchor: Tensor | None = None) -> Tensor:     # (B, 68, 768)
        num_landmarks: int = keypoint_features.shape[1]
        if anchor is None:
            nasal_base_feature: Tensor = keypoint_features[
                :, self.nasal_base_index : self.nasal_base_index + 1, :
            ]                                                                       # (B, 1, 768)
        else:
            nasal_base_feature: Tensor = anchor
        replicated_nasal_base: Tensor = nasal_base_feature.expand(-1, num_landmarks, -1)
        combined_features: Tensor = torch.cat(
            [replicated_nasal_base, keypoint_features], dim=2
        )                                                                       # (B, 68, 1536)
        attention_weights: Tensor = torch.softmax(self.attention_linear(combined_features), dim=1)
        return keypoint_features * attention_weights + keypoint_features        # residual: F_K*(1 + weights)


if __name__ == "__main__":
    rkfa = RKFA()
    x = torch.randn(2, 68, 768)
    print(torch.allclose(rkfa(x), rkfa(x, anchor=torch.randn(2, 1, 768)), atol=1e-6))