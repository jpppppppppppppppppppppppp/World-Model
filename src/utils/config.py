from pathlib import Path
from omegaconf import DictConfig, OmegaConf
from hydra import initialize_config_dir, compose
from typing import List


def load_config(
    config_dir: str = "configs",
    config_name: str = "config",
    overrides: List[str] | None = None,
) -> DictConfig:
    """Load Hydra config for scripts not using @hydra.main decorator."""
    abs_dir = str(Path(config_dir).resolve())
    with initialize_config_dir(config_dir=abs_dir, version_base=None):
        cfg = compose(config_name=config_name, overrides=overrides or [])
    return cfg


def save_config(cfg: DictConfig, path: str | Path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    OmegaConf.save(cfg, str(path))
