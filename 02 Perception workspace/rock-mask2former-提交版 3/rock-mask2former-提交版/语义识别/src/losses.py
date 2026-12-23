import torch
import torch.nn as nn
import torch.nn.functional as F


def dice_loss_with_logits(logits: torch.Tensor, targets: torch.Tensor, smooth: float = 1.0) -> torch.Tensor:
    """Soft Dice loss on sigmoid probabilities; targets in {0,1}. Per-sample over spatial dims, then mean batch."""
    probs = torch.sigmoid(logits)
    targets = targets.float()
    spatial = (2, 3)
    intersection = (probs * targets).sum(dim=spatial)
    denom = probs.sum(dim=spatial) + targets.sum(dim=spatial)
    dice = (2.0 * intersection + smooth) / (denom + smooth)
    return 1.0 - dice.mean()


class BCEDiceLoss(nn.Module):
    """Combined BCE-with-logits and Dice; better for imbalanced rock/background."""

    def __init__(self, bce_weight: float = 0.5, dice_weight: float = 0.5) -> None:
        super().__init__()
        self.bce_weight = bce_weight
        self.dice_weight = dice_weight
        self.bce = nn.BCEWithLogitsLoss()

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        bce = self.bce(logits, targets)
        dice = dice_loss_with_logits(logits, targets)
        return self.bce_weight * bce + self.dice_weight * dice


class RockAuxGeometryLoss(nn.Module):
    """
    Main rock head: BCE+Dice on logits[:,0] vs targets[:,0].
    Aux (no new human labels): auto boundary + normalized interior DT on logits[:,1],[:,2].
    logits / targets: (B, 3, H, W).
    """

    def __init__(
        self,
        bce_weight: float = 0.5,
        dice_weight: float = 0.5,
        lambda_boundary: float = 0.12,
        lambda_dt: float = 0.18,
    ) -> None:
        super().__init__()
        self.main = BCEDiceLoss(bce_weight=bce_weight, dice_weight=dice_weight)
        self.lambda_boundary = float(lambda_boundary)
        self.lambda_dt = float(lambda_dt)

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        if logits.shape[1] != 3 or targets.shape[1] != 3:
            raise ValueError(f"RockAuxGeometryLoss expects 3 channels, got logits={logits.shape} targets={targets.shape}")
        t0, t1, t2 = targets[:, 0:1], targets[:, 1:2], targets[:, 2:3]
        main = self.main(logits[:, 0:1], t0)

        pos_count = t1.sum() + 1e-6
        neg_count = t1.numel() - t1.sum() + 1e-6
        pw = (neg_count / pos_count).clamp(2.0, 120.0)
        bd = F.binary_cross_entropy_with_logits(
            logits[:, 1:2],
            t1,
            reduction="mean",
            pos_weight=torch.as_tensor(pw, device=logits.device, dtype=logits.dtype),
        )

        pred_dt = torch.sigmoid(logits[:, 2:3])
        dt = F.smooth_l1_loss(pred_dt, t2, reduction="mean", beta=0.05)

        return main + self.lambda_boundary * bd + self.lambda_dt * dt
