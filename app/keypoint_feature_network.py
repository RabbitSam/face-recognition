from torch import Tensor, rand_like, zeros
import torch.nn as nn
import torch.nn.functional as F
from typing import override
from app.augmentations import IMAGE_SIZE
from app.rkfa import RKFA
from app.keypoint_classifier import KeypointClassifier
from app.reliability_gate import ReliabilityGate


def perturb_landmarks(landmark_coordinates: Tensor, max_offset: float) -> Tensor:
    # Uniform random shift in [-max_offset, +max_offset] for every coordinate
    random_offsets: Tensor = (rand_like(landmark_coordinates) * 2 - 1) * max_offset
    return landmark_coordinates + random_offsets


def sample_keypoint_features(
    global_features: Tensor, landmark_coords: Tensor, image_size: int = 112
) -> Tensor:
    # global_features: (B, 768, 14, 14)  global feature map
    # landmark_coords: (B, 68, 2)        (x, y) in pixels of the 112x112 image
    # returns:         (B, 68, 768)      F_K
    grid: Tensor = landmark_coords / image_size * 2 - 1           # (B, 68, 2), range [-1, 1]
    grid = grid.unsqueeze(2)                                # (B, 68, 1, 2)
    sampled: Tensor = F.grid_sample(
        global_features, grid, mode="bilinear", padding_mode="border", align_corners=False
    )                                                       # (B, 768, 68, 1)
    return sampled.squeeze(3).transpose(1, 2)               # (B, 68, 768)


class KeypointFeatureNetwork(nn.Module):
    """Keypoint sampling (Eq. 2-4) + RKFA (Eq. 5) + average pooling + classifier."""

    def __init__(self, num_classes: int = 7, landmark_noise_ratio: float = 0.1, use_reliability_gate: bool = False) -> None:
        super().__init__()
        self.landmark_noise_ratio: float = landmark_noise_ratio
        self.rkfa: RKFA = RKFA(768)
        self.gate: ReliabilityGate | None = ReliabilityGate(768, num_classes) if use_reliability_gate else None

        self.classifier: KeypointClassifier = KeypointClassifier(num_classes, 768)

    @override
    def forward(self, global_features: Tensor, landmark_coordinates: Tensor) -> tuple[Tensor, Tensor]:
        sampling_points: Tensor = landmark_coordinates
        if self.training:                                    # the 1_train switch in Equation 4
            sampling_points = perturb_landmarks(sampling_points, self.landmark_noise_ratio * IMAGE_SIZE)

        keypoint_features: Tensor = sample_keypoint_features(global_features, sampling_points)  # (B,68,768)
        refined_features: Tensor = keypoint_features
        anchor: Tensor | None = None
        if self.gate is not None:
            refined_features = self.gate(keypoint_features)
            anchor = refined_features.mean(dim=1, keepdim=True)

        refined_features: Tensor = self.rkfa(refined_features, anchor)                                 # (B,68,768)
        
        logits: Tensor = self.classifier(refined_features)                                      # (B,num_classes)
        return logits, refined_features

    def gate_loss(self, labels: Tensor) -> Tensor:
        if self.gate is None:
            return zeros((), device=labels.device)
        return self.gate.loss(labels)