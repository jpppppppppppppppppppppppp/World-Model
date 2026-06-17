from omegaconf import DictConfig
from torch import nn, Tensor
from .vit import MultiViewVisionTransformer
from .modules.embed import PatchifyConv2D


class WorldModel(nn.Module):
    def __init__(self, config: DictConfig):
        super().__init__()
        self.embed_dim = config.model.embed_dim
        self.num_action = config.model.num_action_tokens

        self.encoder = MultiViewVisionTransformer(
            img_size=config.image_size,
            patch_size=config.patch_size,
            in_channels=3,
            embed_dim=config.model.embed_dim,
            depth=config.model.encoder.depth,
            num_heads=config.model.encoder.heads,
            mlp_ratio=config.model.encoder.mlp_ratio,
            qkv_bias=True,
            proj_bias=True,
            ffn_bias=True,
            frame_depth=config.model.encoder.frame_depth,
            global_depth=config.model.encoder.global_depth,
            aa_order=list(config.model.encoder.aa_order),
            num_action_tokens=config.model.num_action_tokens,
            has_out_proj=False,
            has_patchify=True,
            patchify=PatchifyConv2D,
        )

        self.decoder = MultiViewVisionTransformer(
            img_size=config.image_size,
            patch_size=config.patch_size,
            embed_dim=config.model.embed_dim,
            depth=config.model.decoder.depth,
            num_heads=config.model.decoder.heads,
            mlp_ratio=config.model.decoder.mlp_ratio,
            qkv_bias=True,
            proj_bias=True,
            ffn_bias=True,
            frame_depth=config.model.decoder.frame_depth,
            global_depth=config.model.decoder.global_depth,
            aa_order=list(config.model.decoder.aa_order),
            num_action_tokens=config.model.num_action_tokens,
            has_out_proj=True,
            has_patchify=False,
        )

    def forward(
        self,
        images: Tensor,
        source: int,
        target: int,
        mask: Tensor,
        use_recons_loss: bool = True,
        use_transf_loss: bool = True,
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

        cond_tokens_a = self.encoder.process_mask(tokens[:, :source, ...], mask)
        cond_tokens_b = self.encoder.process_mask(tokens[:, :source, ...], ~mask)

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
