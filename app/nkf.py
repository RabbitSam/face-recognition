"""
NKF (So & Han, Sensors 2025) re-implementation sketch + optional reliability gate.
"""
from typing import override

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor
from app.global_feature_network import GlobalFeatureNetwork
from app.keypoint_feature_network import KeypointFeatureNetwork
from app.reliability_gate import ReliabilityGate


# ----------------------------------------------------------- full model
class NKF(nn.Module):
    """The whole model: Global Feature Network followed by Keypoint Feature Network."""

    def __init__(
        self,
        num_classes: int = 7,
        landmark_noise_ratio: float = 0.1,
        use_reliability_gate: bool = False
    ) -> None:
        super().__init__()
        self.global_network: GlobalFeatureNetwork = GlobalFeatureNetwork()
        self.keypoint_network: KeypointFeatureNetwork = KeypointFeatureNetwork(num_classes, landmark_noise_ratio, use_reliability_gate)

    @override
    def forward(self, image_batch: Tensor) -> tuple[Tensor, Tensor, Tensor]:
        global_features, landmark_coordinates = self.global_network(image_batch)
        logits, refined_features = self.keypoint_network(global_features, landmark_coordinates)
        return logits, refined_features, landmark_coordinates            # logits, gate weights, coords used
    
    def gate_loss(self, labels: Tensor) -> Tensor:
        return self.keypoint_network.gate_loss(labels)




if __name__ == "__main__":
    device = "cuda" if torch.cuda.is_available() else "cpu"

    model = NKF().to(device)

    # (the manual freezing loop stays deleted: GlobalFeatureNet freezes the FAN itself)

    bbn_params = list(model.global_network.bbn.parameters())
    bbn_param_ids = {id(parameter) for parameter in bbn_params}
    new_layer_parameters = [
        parameter for parameter in model.parameters()
        if parameter.requires_grad and id(parameter) not in bbn_param_ids
    ]