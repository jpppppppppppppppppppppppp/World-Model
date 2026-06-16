"""Configuration utilities using OmegaConf."""

from pathlib import Path
from omegaconf import OmegaConf, DictConfig
from typing import List


def load_config(
    config_path: str | Path = "configs/config.yaml", overrides: List[str] | None = None
) -> DictConfig:
    """Load and merge OmegaConf configs. Returns a DictConfig."""
    cfg = OmegaConf.load(config_path)
    if overrides:
        cfg = OmegaConf.merge(cfg, OmegaConf.from_dotlist(overrides))
    OmegaConf.set_struct(cfg, False)
    return cfg


def save_config(cfg: DictConfig, path: str | Path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    OmegaConf.save(cfg, str(path))
