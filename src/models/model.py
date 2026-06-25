from omegaconf import DictConfig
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
        images: Tensor,
        source: int,
        target: int,
        mask: Tensor,
    ) -> dict:
        """
        Encoder sees frames [0, source) masked by ``mask`` / ``~mask``,
        producing two action representations (act_a, act_b).

        Decoder receives a condition frame (masked the same way) and each
        action, generating four predictions:

        Returns:
            pred_a_act_a  — condition_a + action_a  (reconstruction)
            pred_b_act_b  — condition_b + action_b  (reconstruction)
            pred_a_act_b  — condition_a + action_b  (transfer)
            pred_b_act_a  — condition_b + action_a  (transfer)
            Each: (B, T, H, W, C)
        """
        B, S = images.shape[:2]
        tokens, loc = self.encoder.process_image(images)  # (B*S, P, D)
        tokens = tokens.view(B, S, -1, self.embed_dim)  # (B, S, P, D)

        enc_a = self.encoder.process_mask(tokens, mask)
        act_a, _, _ = self.encoder.process_token(enc_a, loc)
        act_a = act_a[:, source:]

        enc_b = self.encoder.process_mask(tokens, ~mask)
        act_b, _, _ = self.encoder.process_token(enc_b, loc)
        act_b = act_b[:, source:]

        cond_tokens_a = self.decoder.process_mask(tokens[:, :source, ...], mask)
        cond_tokens_b = self.decoder.process_mask(tokens[:, :source, ...], ~mask)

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
