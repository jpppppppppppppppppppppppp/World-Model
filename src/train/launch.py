import sys
import os
import argparse
from hydra import initialize, compose
from omegaconf import OmegaConf
from trainer import Trainer

print("Using Python version:", sys.version)


def main():
    parser = argparse.ArgumentParser(
        description="Train model with configurable YAML file"
    )
    parser.add_argument("--config", type=str, default="config")
    args = parser.parse_args()

    with initialize(version_base=None, config_path="../../configs"):
        cfg = compose(config_name=args.config)

    log_dir = cfg.logging_dir
    os.makedirs(log_dir, exist_ok=True)
    OmegaConf.save(cfg, os.path.join(log_dir, "config.yaml"))

    trainer = Trainer(**cfg)
    trainer.run()


if __name__ == "__main__":
    main()
