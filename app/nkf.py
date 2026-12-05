"""
NKF (So & Han, Sensors 2025) re-implementation sketch + optional reliability gate.

UNTESTED at runtime (written without PyTorch available). Check every tensor shape.

Paper sections implemented
  Eq. 1 / Fig. 2   GlobalFeatureNetwork   (fuse backbone + face-alignment features)
  Eq. 2-3          sample_keypoints       (bilinear sampling at landmark coordinates)
  Eq. 4            jitter argument        (landmark perturbation, training only)
  Eq. 5 / Fig. 2   RKFA                   (nasal-base attention)
  Sec. 3.2         ClassifierHead         (FC 68*768 -> 768, BN, ReLU, FC -> classes)
Your addition
  ReliabilityGate + reliability_loss

Assumptions the paper does not settle (verify or ablate them)
  1. Landmarks from the alignment net are normalised to [0, 1] in (x, y) order.
  2. "Downsampling" of the 28x28 backbone map is average pooling.
  3. RKFA follows Fig. 2 (F*S + F); Eq. 5 as typeset reads (F+1)*S.
  4. RKFA softmax runs over the landmark axis; the text only says "channel-wise".
  5. Nasal base = index 33 of the 68-point scheme (subnasale, 0-indexed).
"""
from typing import override

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor
from app.global_feature_network import GlobalFeatureNetwork
from app.keypoint_feature_network import KeypointFeatureNetwork
from app.globals import LEFT_EYE_OUTER, RIGHT_EYE_OUTER


# ----------------------------------------------------------- full model
class NKF(nn.Module):
    """The whole model: Global Feature Network followed by Keypoint Feature Network."""

    def __init__(
        self,
        num_classes: int = 7,
        backbone_weights: str | None = None,
        alignment_weights: str | None = None,
        landmark_noise_ratio: float = 0.1,
    ) -> None:
        super().__init__()
        self.global_network: GlobalFeatureNetwork = GlobalFeatureNetwork()
        self.keypoint_network: KeypointFeatureNetwork = KeypointFeatureNetwork(num_classes, landmark_noise_ratio)

    @override
    def forward(self, image_batch: Tensor) -> tuple[Tensor, Tensor, Tensor]:
        global_features, landmark_coordinates = self.global_network(image_batch)
        logits, refined_features = self.keypoint_network(global_features, landmark_coordinates)
        return logits, refined_features, landmark_coordinates            # logits, gate weights, coords used


# ---------------------------------------------------------------- losses
def inter_ocular(lmk):
    """Distance between outer eye corners. lmk: (B,68,2) -> (B,)"""
    return (lmk[:, LEFT_EYE_OUTER] - lmk[:, RIGHT_EYE_OUTER]).norm(dim=-1)


def reliability_loss(w, lmk_used, lmk_gt, tau=0.1, w_min=0.05):
    """
    Push each weight toward exp(-error/tau), where error is the landmark error
    (of the coordinates actually sampled) divided by inter-ocular distance.
    lmk_gt must be in the same normalised coordinates as lmk_used.
    """
    err = (lmk_used.detach() - lmk_gt).norm(dim=-1) / inter_ocular(lmk_gt).unsqueeze(1)
    target = torch.exp(-err / tau).clamp(min=w_min).detach()
    return F.mse_loss(w, target)


def train_step(model, batch, optimizer, lam=1.0, tau=0.1):
    images, labels, lmk_gt = batch                           # lmk_gt: (B,68,2) in [0,1]
    logits, w, lmk_used = model(images)
    loss_cls = F.cross_entropy(logits, labels)
    if w is not None:
        loss_rel = reliability_loss(w, lmk_used, lmk_gt, tau, model.gate.w_min)
    else:
        loss_rel = torch.zeros((), device=images.device)
    loss = loss_cls + lam * loss_rel
    optimizer.zero_grad()
    loss.backward()
    optimizer.step()
    return loss_cls.item(), loss_rel.item()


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