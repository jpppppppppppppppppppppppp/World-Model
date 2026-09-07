import sys
import os
import argparse
import faulthandler
from hydra import initialize, compose
from omegaconf import OmegaConf
from torch.distributed.elastic.multiprocessing.errors import record


@record
def main():
    # Keep heavy training imports out of spawned DataLoader workers.
    from trainer import Trainer

    faulthandler.enable()
    print("Using Python version:", sys.version)
    parser = argparse.ArgumentParser(
        description="Train model with configurable YAML file"
    )
    parser.add_argument("--config", type=str, default="config")
    parser.add_argument("overrides", nargs="*", help="Hydra key=value overrides")
    args = parser.parse_args()

    with initialize(version_base=None, config_path="../../configs"):
        cfg = compose(config_name=args.config, overrides=args.overrides)

    log_dir = cfg.logging_dir
    os.makedirs(log_dir, exist_ok=True)
    if int(os.environ.get("RANK", "0")) == 0:
        OmegaConf.save(cfg, os.path.join(log_dir, "config.yaml"))

    trainer = Trainer(**cfg)
    trainer.run()
    trainer.accelerator.end_training()


if __name__ == "__main__":
    main()
