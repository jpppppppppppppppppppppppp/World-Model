from omegaconf import DictConfig
from torch import nn
from .vit import MultiViewVisionTransformer


class WorldModel(nn.Module):
    def __init__(self, config: DictConfig):
        super().__init__()
        self.encoder = MultiViewVisionTransformer(
            img_size=config.image_size,
            patch_size=config.patch_size,
            in_channels=3,
            embed_dim=config.model.encoder.embed_dim,
            depth=config.model.encoder.depth,
            num_heads=config.model.encoder.heads,
            mlp_ratio=config.model.encoder.mlp_ratio,
            qkv_bias=True,
            proj_bias=True,
            ffn_bias=True,
            frame_depth=config.model.encoder.frame_depth,
            global_depth=config.model.encoder.global_depth,
            aa_order=config.model.encoder.aa_order,
            num_action_tokens=config.model.encoder.num_action_tokens,
        )
