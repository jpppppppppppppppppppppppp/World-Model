from typing import Dict
import torch
import torch.nn as nn


class ImageLoss(nn.Module):
    """Combined L1 + L2 + LPIPS perceptual loss for image generation."""

    def __init__(
        self,
        l1_weight: float = 1.0,
        l2_weight: float = 0.0,
        lpips_weight: float = 0.0,
        lpips_net: str = "alex",
        l_recon: float = 1.0,
        l_trans: float = 1.0,
    ):
        super().__init__()
        self.l1_weight = l1_weight
        self.l2_weight = l2_weight
        self.lpips_weight = lpips_weight

        if lpips_weight > 0:
            import lpips

            self.lpips = lpips.LPIPS(net=lpips_net).eval()
            for p in self.lpips.parameters():
                p.requires_grad_(False)
        else:
            self.lpips = None
        self.l_recon = l_recon
        self.l_trans = l_trans

    def forward(self, pred: Dict, target: Dict) -> dict[str, torch.Tensor]:
        def get_loss(pred: torch.Tensor, target: torch.Tensor, mask: torch.Tensor):
            B, T, P, D = pred.shape
            # mask: (B, P) → (B, 1, P, 1) broadcast to (B, T, P, D)
            m = mask.view(B, 1, P, 1).expand(-1, T, -1, D)
            visible = m.sum()
            total = torch.tensor(0.0, device=pred.device)

            if self.l1_weight > 0:
                l1 = ((pred - target).abs() * m).sum() / visible
                total = total + self.l1_weight * l1

            if self.l2_weight > 0:
                l2 = ((pred - target).pow(2) * m).sum() / visible
                total = total + self.l2_weight * l2

            if self.lpips is not None and self.lpips_weight > 0:
                # LPIPS needs pixel images, skip at patch level
                pass
            return total

        losses = {}

        source = target["source"]
        images = target["images_patchify"][:, source:]
        masks = target["mask"]
        target = target["target"]
        device = images.device

        a_act_a, b_act_b, a_act_b, b_act_a = (
            pred["pred_a_act_a"],
            pred["pred_b_act_b"],
            pred["pred_a_act_b"],
            pred["pred_b_act_a"],
        )

        losses["loss_recon_a_a"] = torch.tensor(0.0, device=device)
        losses["loss_recon_b_b"] = torch.tensor(0.0, device=device)
        losses["loss_recon"] = torch.tensor(0.0, device=device)
        losses["loss_trans_a_b"] = torch.tensor(0.0, device=device)
        losses["loss_trans_b_a"] = torch.tensor(0.0, device=device)
        losses["loss_trans"] = torch.tensor(0.0, device=device)
        if self.l_recon > 0.0:
            losses["loss_recon_a_a"] = get_loss(a_act_a, images, masks)
            losses["loss_recon_b_b"] = get_loss(b_act_b, images, ~masks)
            losses["loss_recon"] = losses["loss_recon_a_a"] + losses["loss_recon_b_b"]
        if self.l_trans > 0.0:
            losses["loss_trans_a_b"] = get_loss(a_act_b, images, masks)
            losses["loss_trans_b_a"] = get_loss(b_act_a, images, ~masks)
            losses["loss_trans"] = losses["loss_trans_a_b"] + losses["loss_trans_b_a"]
        losses["objective"] = (
            self.l_recon * losses["loss_recon"] + self.l_trans * losses["loss_trans"]
        )
        return losses
