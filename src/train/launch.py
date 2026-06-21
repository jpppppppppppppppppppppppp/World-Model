import sys
import argparse
from hydra import initialize, compose
from trainer import Trainer

print("Using Python version:", sys.version)


def main():
    parser = argparse.ArgumentParser(
        description="Train model with configurable YAML file"
    )
    parser.add_argument(
        "--config",
        type=str,
        default="config",
        help="Name of the config file (without .yaml extension)",
    )
    args = parser.parse_args()

    with initialize(version_base=None, config_path="../../configs"):
        cfg = compose(config_name=args.config)

    trainer = Trainer(**cfg)
    trainer.run()


if __name__ == "__main__":
    main()
