from typing import override

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor

"""
    Models imported from https://github.com/Talented-Q/POSTER_V2/tree/main
    Both models use pretrained weights.
"""
from lib.models.ir50 import Backbone, load_pretrained_weights
from lib.models.mobilefacenet import MobileFaceNet


class BBN(nn.Module):
    weights_path : str = "weights/backbone.pth"

    def __init__(self) -> None:
        super().__init__()
        
        network: Backbone = Backbone(50, 0.0, "ir")
        checkpoint = torch.load(self.weights_path, map_location="cpu", weights_only=True)
        network = load_pretrained_weights(network, checkpoint)
        self.network: Backbone = network

    def forward(self, x: Tensor) -> tuple[Tensor, Tensor]:
        _, stage1_features, stage2_features = self.network(x)    # stage1: (B,128,28,28), stage2: (B,256,14,14)
        return stage1_features, stage2_features


# ---------------- Face alignment network (MobileFaceNet) ----------------
class FAN(nn.Module):
    weights_path = "weights/mobilefacenet_model_best.pth"

    def __init__(self, image_size: int = 112) -> None:
        super().__init__()
        self.image_size: int = image_size
        mobileFaceNet = MobileFaceNet([112, 112], 136)
        checkpoint = torch.load(self.weights_path, map_location="cpu", weights_only=True)
        state_dict = checkpoint.get("state_dict", checkpoint)
        state_dict = {k.removeprefix("module."): v for k, v in state_dict.items()}
        mobileFaceNet.load_state_dict(state_dict)
        self.network: MobileFaceNet = mobileFaceNet

    def forward(self, image_batch: Tensor) -> tuple[Tensor, Tensor, Tensor]:
        network = self.network
        hidden = network.conv2_dw(network.conv1(image_batch))
        hidden = network.conv_3(network.conv_23(hidden))
        hidden = network.conv_34(hidden)
        stage1_features: Tensor = network.conv_4(hidden)                      # (B, 128, 14, 14)
        hidden = network.conv_5(network.conv_45(stage1_features))
        stage2_features: Tensor = network.conv_6_sep(hidden)                  # (B, 512, 7, 7)
        raw_landmarks: Tensor = network.output_layer(stage2_features)              # (B, 136)
        landmark_coords: Tensor = raw_landmarks.view(-1, 68, 2) * self.image_size  # (B, 68, 2) [0, 1]

        return stage1_features, stage2_features, landmark_coords


# ---------------- Fusion (Equation 1) ----------------
class GlobalFeatureNetwork(nn.Module):
    def __init__(self, num_classes: int = 7, landmark_noise_range: float = 2.0) -> None:
        super().__init__()
        # Plain 3x3 convs: no BN, no activation
        self.bbn: BBN = BBN()
        self.fan: FAN = FAN()
        self.landmark_noise_range: float = landmark_noise_range

        # FAN Freezing
        for parameter in self.fan.parameters():
            parameter.requires_grad_(False)
        self.fan.eval()

        # Plain 3x3 convolutions: no batch norm, no activation
        self.alignment_early_conv: nn.Conv2d = nn.Conv2d(128, 128, 3, padding=1)  # F3x3,0
        self.alignment_late_conv: nn.Conv2d = nn.Conv2d(512, 256, 3, padding=1)   # F3x3,1
        self.fusion_conv: nn.Conv2d = nn.Conv2d(768, 768, 3, padding=1)           # F3x3,2
    
    @override
    def train(self, mode: bool = True) -> GlobalFeatureNetwork:
        super().train(mode)
        self.fan.eval()    # keep the pretrained landmark network in eval mode
        return self

    @override
    def forward(self, image_batch: Tensor) -> tuple[Tensor, Tensor]:
        # img: (B, 3, 112, 112), used by both networks
        backbone_early, backbone_late = self.bbn(image_batch)                # (B,128,28,28), (B,256,14,14)
        with torch.no_grad():
            alignment_early, alignment_late, landmark_coords = self.fan(image_batch)    # (B,128,14,14), (B,512,7,7), (B,68,2)

        # Fusion (Equation 1)
        down_sampled: Tensor = F.avg_pool2d(backbone_early, 2)                                  # D: (B,128,14,14)
        alignment_early = self.alignment_early_conv(alignment_early)                                              # (B,128,14,14)
        up_sampled: Tensor = F.interpolate(
            alignment_late, scale_factor=2, mode="bilinear", align_corners=False
        )                                                                # U: (B,512,14,14)
        alignment_late = self.alignment_late_conv(up_sampled)                                              # (B,256,14,14)
        fused: Tensor = torch.cat([down_sampled, backbone_late, alignment_early, alignment_late], dim=1)                # (B,768,14,14)
        global_features: Tensor = self.fusion_conv(fused)                                   # F_G
        
        return global_features, landmark_coords


if __name__ == "__main__":
    device: torch.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model: GlobalFeatureNetwork = GlobalFeatureNetwork().to(device).eval()

    image_batch: Tensor = torch.randn(2, 3, 112, 112, device=device)
    with torch.no_grad():
        logits, keypoint_features, landmark_coordinates = model(image_batch)
    print(logits.shape)                # [2, 7]
    print(keypoint_features.shape)     # [2, 68, 768]
    print(landmark_coordinates.shape)