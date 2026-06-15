from omegaconf import DictConfig
from torch import nn
from .modules.embed import PatchifyConv2D


class WorldModel(nn.Module):
    def __init__(self, config: DictConfig):
        super().__init__()
        self.patchify = PatchifyConv2D(
            img_size=config.image_size,
            patch_size=config.patch_size,
            in_channels=3,
            embed_dim=config.model.embed_dim,
        )
        self.unpatchify = self.patchify.inverse
