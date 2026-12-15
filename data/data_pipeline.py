
import random
import numpy as np
import torch
import yaml

from pathlib import Path
from datasets import load_dataset


PROJECT_ROOT = Path(__file__).resolve().parents[1]
CONFIG_PATH = PROJECT_ROOT / "configs" / "shared_config.yaml"


def load_config(config_path=CONFIG_PATH):
    """Load the shared project configuration."""
    with open(config_path, "r", encoding="utf-8") as file:
        return yaml.safe_load(file)


def set_seed(seed=42):
    """Set random seeds for reproducibility."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def load_raw_dataset(config=None):
    """Load WikiText-2 using its official dataset splits."""
    if config is None:
        config = load_config()

    set_seed(config["seed"])

    dataset = load_dataset(
        config["dataset_name"],
        config["dataset_config"],
        revision=config.get("dataset_revision")
    )

    required_splits = ["train", "validation", "test"]

    for split in required_splits:
        if split not in dataset:
            raise ValueError(f"Missing dataset split: {split}")

    return dataset


def print_dataset_info(dataset):
    """Display the number of raw rows in each split."""
    print("Dataset Information")
    print("-" * 35)

    total = 0

    for split in ["train", "validation", "test"]:
        count = len(dataset[split])
        total += count
        print(f"{split}: {count:,} rows")

    print("-" * 35)
    print(f"Total: {total:,} rows")


if __name__ == "__main__":
    config = load_config()
    dataset = load_raw_dataset(config)
    print_dataset_info(dataset)
