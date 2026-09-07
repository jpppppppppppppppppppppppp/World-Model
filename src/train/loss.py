import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision.models import vgg19
import scipy.io
import os
from pathlib import Path


class PerceptualLoss(nn.Module):
    def __init__(self, device="cpu"):
        super().__init__()
        self.device = device
        self.vgg = self._build_vgg()
        self._load_weights()
        self._setup_feature_blocks()

    def _build_vgg(self):
        """Create VGG model with average pooling instead of max pooling."""
        model = vgg19()
        # Replace max pooling with average pooling
        for i, layer in enumerate(model.features):
            if isinstance(layer, nn.MaxPool2d):
                model.features[i] = nn.AvgPool2d(kernel_size=2, stride=2)

        return model.to(self.device).eval()

    def _load_weights(self):
        """Load pre-trained VGG weights."""
        weight_file = Path("./metric_checkpoint/imagenet-vgg-verydeep-19.mat")
        weight_file.parent.mkdir(exist_ok=True, parents=True)

        if not torch.distributed.is_initialized() or torch.distributed.get_rank() == 0:
            # Download weights if needed
            if not weight_file.exists():
                os.system(
                    f"wget https://www.vlfeat.org/matconvnet/models/imagenet-vgg-verydeep-19.mat -O {weight_file}"
                )
        if torch.distributed.is_initialized():
            torch.distributed.barrier()

        # Load MatConvNet weights
        vgg_data = scipy.io.loadmat(weight_file)
        vgg_layers = vgg_data["layers"][0]

        # Layer indices and filter sizes
        layer_indices = [0, 2, 5, 7, 10, 12, 14, 16, 19, 21, 23, 25, 28, 30, 32, 34]
        filter_sizes = [
            64,
            64,
            128,
            128,
            256,
            256,
            256,
            256,
            512,
            512,
            512,
            512,
            512,
            512,
            512,
            512,
        ]

        # Transfer weights to PyTorch model
        with torch.no_grad():
            for i, layer_idx in enumerate(layer_indices):
                # Set weights
                weights = torch.from_numpy(
                    vgg_layers[layer_idx][0][0][2][0][0]
                ).permute(3, 2, 0, 1)
                self.vgg.features[layer_idx].weight = nn.Parameter(
                    weights, requires_grad=False
                )

                # Set biases
                biases = torch.from_numpy(vgg_layers[layer_idx][0][0][2][0][1]).view(
                    filter_sizes[i]
                )
                self.vgg.features[layer_idx].bias = nn.Parameter(
                    biases, requires_grad=False
                )

    def _setup_feature_blocks(self):
        """Create feature extraction blocks at different network depths."""
        output_indices = [0, 4, 9, 14, 23, 32]
        self.blocks = nn.ModuleList()

        # Create sequential blocks
        for i in range(len(output_indices) - 1):
            block = nn.Sequential(
                *list(self.vgg.features[output_indices[i] : output_indices[i + 1]])
            )
            self.blocks.append(block.to(self.device).eval())

        # Freeze all parameters
        for param in self.vgg.parameters():
            param.requires_grad = False

    def _extract_features(self, x):
        """Extract features from each block."""
        features = []
        for block in self.blocks:
            x = block(x)
            features.append(x)
        return features

    def _preprocess_images(self, images):
        """Convert images to VGG input format."""
        # VGG mean values for ImageNet
        mean = (
            torch.tensor([123.6800, 116.7790, 103.9390])
            .reshape(1, 3, 1, 1)
            .to(images.device)
        )
        return images * 255.0 - mean

    @staticmethod
    def _compute_error(real, fake):
        return torch.mean(torch.abs(real - fake))

    def forward(self, pred_img, target_img):
        """Compute perceptual loss between prediction and target."""
        # Preprocess images
        target_img_p = self._preprocess_images(target_img)
        pred_img_p = self._preprocess_images(pred_img)

        # Extract features
        target_features = self._extract_features(target_img_p)
        pred_features = self._extract_features(pred_img_p)

        # Pixel-level error
        e0 = self._compute_error(target_img_p, pred_img_p)

        # Feature-level errors with scaling factors
        e1 = self._compute_error(target_features[0], pred_features[0]) / 2.6
        e2 = self._compute_error(target_features[1], pred_features[1]) / 4.8
        e3 = self._compute_error(target_features[2], pred_features[2]) / 3.7
        e4 = self._compute_error(target_features[3], pred_features[3]) / 5.6
        e5 = self._compute_error(target_features[4], pred_features[4]) * 10 / 1.5

        # Combine all errors and normalize
        total_loss = (e0 + e1 + e2 + e3 + e4 + e5) / 255.0

        return total_loss


class ImageLoss(nn.Module):
    """L1 + L2 + LPIPS loss for pixel image generation."""

    def __init__(
        self,
        l1_weight: float = 1.0,
        l2_weight: float = 0.0,
        lpips_weight: float = 0.0,
        lpips_net: str = "alex",
        lperception: float = 0.0,
        l_recon: float = 1.0,
        l_trans: float = 1.0,
        device: str = "cuda",
    ):
        super().__init__()
        self.l1_weight = l1_weight
        self.l2_weight = l2_weight
        self.lpips_weight = lpips_weight
        self.lperception = lperception
        self.l_recon = l_recon
        self.l_trans = l_trans

        if lpips_weight > 0.0:
            import lpips

            self.lpips = lpips.LPIPS(net=lpips_net).eval().to(device)
            for p in self.lpips.parameters():
                p.requires_grad_(False)
        else:
            self.lpips = None

        if lperception > 0.0:
            self.perceptual = PerceptualLoss().eval().to(device)
            for p in self.perceptual.parameters():
                p.requires_grad_(False)
        else:
            self.perceptual = None

    def _pixel_loss(self, pred: torch.Tensor, gt: torch.Tensor):
        total = torch.tensor(0.0, device=pred.device)
        if self.l1_weight > 0:
            l1 = F.l1_loss(pred, gt)
            total = total + self.l1_weight * l1
        if self.l2_weight > 0:
            l2 = F.mse_loss(pred, gt)
            total = total + self.l2_weight * l2
        if self.lpips_weight > 0:
            B, T = pred.shape[:2]
            lpip = self.lpips(
                pred.reshape(B * T, *pred.shape[2:]) * 2.0 - 1.0,
                gt.reshape(B * T, *gt.shape[2:]) * 2.0 - 1.0,
            ).mean()
            total = total + self.lpips_weight * lpip
        if self.lperception > 0:
            B, T = pred.shape[:2]
            perceptual_loss = self.perceptual(
                pred.reshape(B * T, *pred.shape[2:]), gt.reshape(B * T, *gt.shape[2:])
            )
            total = total + self.lperception * perceptual_loss
        return total

    def _subset_losses(
        self,
        pred: dict,
        gt_a: torch.Tensor,
        gt_b: torch.Tensor,
        selector: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        zero = pred["pred_a_act_a"].sum() * 0.0
        if not selector.any():
            return zero, zero

        a_a = pred["pred_a_act_a"][selector]
        b_b = pred["pred_b_act_b"][selector]
        a_b = pred["pred_a_act_b"][selector]
        b_a = pred["pred_b_act_a"][selector]
        gt_a = gt_a[selector]
        gt_b = gt_b[selector]

        recon = self._pixel_loss(a_a, gt_a) + self._pixel_loss(b_b, gt_b)
        # condition A keeps appearance A, so an action extracted from B must
        # still reconstruct A's future. The reverse direction targets B.
        transfer = self._pixel_loss(a_b, gt_a) + self._pixel_loss(b_a, gt_b)
        return recon, transfer

    def forward(self, pred: dict, batch: dict) -> dict:
        source = batch["source"]
        gt_a = batch["images_a"][:, source:]
        gt_b = batch["images_b"][:, source:]
        self_supervised = batch["self_supervised"].bool()
        explicit_transfer = ~self_supervised

        self_recon, self_trans = self._subset_losses(
            pred, gt_a, gt_b, self_supervised
        )
        explicit_recon, explicit_trans = self._subset_losses(
            pred, gt_a, gt_b, explicit_transfer
        )

        # Average over the active training modes so a rare explicit-transfer
        # sample is not drowned out by the larger self-supervised subset.
        active_modes = int(self_supervised.any()) + int(explicit_transfer.any())
        active_modes = max(active_modes, 1)
        losses = {
            "loss_self_recon": self_recon,
            "loss_self_transfer": self_trans,
            "loss_explicit_recon": explicit_recon,
            "loss_explicit_transfer": explicit_trans,
            "loss_recon": (self_recon + explicit_recon) / active_modes,
            "loss_trans": (self_trans + explicit_trans) / active_modes,
            "self_supervised_ratio": self_supervised.float().mean().detach(),
            "mask_usage_ratio": batch["use_mask"].float().mean().detach(),
        }
        losses["objective"] = (
            self.l_recon * losses["loss_recon"] + self.l_trans * losses["loss_trans"]
        )
        return losses
