from typing import override

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor


class ReliabilityGate(nn.Module):
    def __init__(
        self, feature_dim: int = 768, num_classes: int = 8, hidden_dim: int = 128,
        min_log_variance: float = -3.0, max_log_variance: float = 3.0,
    ) -> None:
        super().__init__()
        self.min_log_variance: float = min_log_variance
        self.max_log_variance: float = max_log_variance
        self.log_variance_head: nn.Sequential = nn.Sequential(
            nn.Linear(feature_dim, hidden_dim), nn.ReLU(), nn.Linear(hidden_dim, 1)
        )
        nn.init.zeros_(self.log_variance_head[-1].weight)     # s = 0 at the start, so all weights are 1
        nn.init.zeros_(self.log_variance_head[-1].bias)
        self.landmark_classifier: nn.Linear = nn.Linear(feature_dim, num_classes)   # shared across landmarks

        self.last_log_variance: Tensor | None = None
        self.last_landmark_logits: Tensor | None = None
        self.last_weights: Tensor | None = None                # (B, 68), handy for plotting

    @override
    def forward(self, features: Tensor) -> Tensor:             # (B, 68, 768)
        detached_features: Tensor = features.detach()
        log_variance: Tensor = self.log_variance_head(detached_features).squeeze(-1) # (B, 68, 1) out
        log_variance = log_variance.clamp(self.min_log_variance, self.max_log_variance)    # (B, 68)
        precision: Tensor = torch.exp(-log_variance)
        weights: Tensor = precision / precision.mean(dim=1, keepdim=True)    # mean 1 over the landmarks

        self.last_log_variance = log_variance
        self.last_landmark_logits = self.landmark_classifier(detached_features)    # (B, 68, classes)
        self.last_weights = weights.detach()
        return features * weights.unsqueeze(-1)

    def loss(self, labels: Tensor) -> Tensor:                  # labels: (B,) class indices
        # batch_size, num_landmarks, num_classes = self.last_landmark_logits.shape
        log_variance: Tensor = self.last_log_variance.float()
        # landmark_cross_entropy: Tensor = F.cross_entropy(
        #     self.last_landmark_logits.float().reshape(-1, num_classes),
        #     labels.repeat_interleave(num_landmarks),
        #     reduction="none",
        # ).view(batch_size, num_landmarks)

        log_p = F.log_softmax(self.last_landmark_logits.float(), dim=-1)   # (B, 68, C)
        landmark_cross_entropy = -(labels.unsqueeze(1) * log_p).sum(dim=-1)                    # (B, 68) — soft CE per landmark
        return (torch.exp(-log_variance) * landmark_cross_entropy + log_variance).mean()