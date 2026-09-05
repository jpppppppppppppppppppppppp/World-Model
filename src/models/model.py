from omegaconf import DictConfig
import torch
from torch import nn, Tensor
from .vit import MultiViewVisionTransformer
from .modules import PatchifyConv2D


class WorldModel(nn.Module):
    def __init__(
        self,
        embed_dim: int,
        num_action_tokens: int,
        encoder: DictConfig,
        decoder: DictConfig,
    ):
        super().__init__()
        self.embed_dim = embed_dim
        self.num_action = num_action_tokens

        self.encoder = MultiViewVisionTransformer(
            img_size=encoder.image_size,
            patch_size=encoder.patch_size,
            in_channels=encoder.in_channels,
            embed_dim=embed_dim,
            depth=encoder.depth,
            num_heads=encoder.heads,
            mlp_ratio=encoder.mlp_ratio,
            qkv_bias=True,
            proj_bias=True,
            ffn_bias=True,
            frame_depth=encoder.frame_depth,
            global_depth=encoder.global_depth,
            aa_order=list(encoder.aa_order),
            num_action_tokens=num_action_tokens,
            has_out_proj=False,
            has_patchify=True,
            Patchify=PatchifyConv2D,
        )

        self.decoder = MultiViewVisionTransformer(
            img_size=decoder.image_size,
            patch_size=decoder.patch_size,
            embed_dim=embed_dim,
            depth=decoder.depth,
            num_heads=decoder.heads,
            mlp_ratio=decoder.mlp_ratio,
            qkv_bias=True,
            proj_bias=True,
            ffn_bias=True,
            frame_depth=decoder.frame_depth,
            global_depth=decoder.global_depth,
            aa_order=list(decoder.aa_order),
            num_action_tokens=num_action_tokens,
            has_out_proj=True,
            has_patchify=False,
            use_dpt=decoder.use_dpt,
            use_scratch=decoder.use_scratch,
            intermediate_layer_idx=decoder.intermediate_layer_idx,
        )

    def forward(
        self,
        images: Tensor | None = None,
        source: int = 1,
        target: int = 1,
        mask: Tensor | None = None,
        *,
        images_a: Tensor | None = None,
        images_b: Tensor | None = None,
        mask_a: Tensor | None = None,
        mask_b: Tensor | None = None,
    ) -> dict:
        """
        Extract actions from two views and cross them during decoding.

        For self-supervised samples, ``images_a`` and ``images_b`` contain the
        same video under two independently sampled masks. For explicit-transfer
        samples, they are different appearances of the same trajectory. A mask
        value of True means that patch is visible.

        ``images`` and ``mask`` are retained as a backwards-compatible single-
        video interface. In that case both branches use the same inputs.

        Returns:
            pred_a_act_a  — condition_a + action_a  (reconstruction)
            pred_b_act_b  — condition_b + action_b  (reconstruction)
            pred_a_act_b  — condition_a + action_b  (transfer)
            pred_b_act_a  — condition_b + action_a  (transfer)
            Each: (B, T, C, H, W)
        """
        if images_a is None:
            if images is None:
                raise ValueError("Either images or images_a must be provided")
            images_a = images
        if images_b is None:
            images_b = images_a
        if images_a.shape != images_b.shape:
            raise ValueError(
                f"images_a and images_b must have the same shape, got "
                f"{images_a.shape} and {images_b.shape}"
            )

        B, S = images_a.shape[:2]
        tokens_a, loc = self.encoder.process_image(images_a)  # (B*S, P, D)
        tokens_b, loc_b = self.encoder.process_image(images_b)
        tokens_a = tokens_a.view(B, S, -1, self.embed_dim)
        tokens_b = tokens_b.view(B, S, -1, self.embed_dim)

        if mask_a is None:
            mask_a = mask
        if mask_a is None:
            mask_a = tokens_a.new_ones(B, tokens_a.shape[2], dtype=torch.bool)
        if mask_b is None:
            mask_b = mask_a

        enc_a = self.encoder.process_mask(tokens_a, mask_a)
        act_a, _, _ = self.encoder.process_token(enc_a, loc)
        act_a = act_a[:, source:]

        enc_b = self.encoder.process_mask(tokens_b, mask_b)
        act_b, _, _ = self.encoder.process_token(enc_b, loc_b)
        act_b = act_b[:, source:]

        cond_tokens_a = self.decoder.process_mask(tokens_a[:, :source, ...], mask_a)
        cond_tokens_b = self.decoder.process_mask(tokens_b[:, :source, ...], mask_b)

        # Reconstruction
        pred_a_act_a = self.decoder.process_token_with_action(cond_tokens_a, loc, act_a)
        pred_b_act_b = self.decoder.process_token_with_action(cond_tokens_b, loc, act_b)

        # Transfer
        pred_a_act_b = self.decoder.process_token_with_action(cond_tokens_a, loc, act_b)
        pred_b_act_a = self.decoder.process_token_with_action(cond_tokens_b, loc, act_a)

        return {
            "pred_a_act_a": pred_a_act_a,
            "pred_b_act_b": pred_b_act_b,
            "pred_a_act_b": pred_a_act_b,
            "pred_b_act_a": pred_b_act_a,
        }
