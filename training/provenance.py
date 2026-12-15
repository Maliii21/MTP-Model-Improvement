"""Shared experiment provenance utilities for Phase 2."""

import hashlib
import json
import platform
import subprocess

from pathlib import Path

import datasets
import numpy as np
import torch
import transformers

from data.data_pipeline import PROJECT_ROOT


def sha256_file(path):
    """Calculate the SHA-256 digest of a file."""

    path = Path(path)

    with path.open("rb") as stream:
        return hashlib.file_digest(
            stream, "sha256"
        ).hexdigest()


def dataset_fingerprint(dataset):
    """Hash processed dataset rows in their original order."""

    fingerprint = hashlib.sha256()

    for row in dataset:

        block = [
            row[key]
            for key in (
                "input_ids",
                "attention_mask",
                "labels"
            )
        ]

        encoded = json.dumps(
            block,
            separators=(",", ":")
        ).encode("utf-8")

        fingerprint.update(encoded + b"\n")

    return fingerprint.hexdigest()


def collect_dataset_info(dataset):
    """Record processed sequence counts and split fingerprints."""

    information = {}

    for split, split_dataset in dataset.items():

        information[split] = {
            "sequences": len(split_dataset),
            "blocks_sha256": dataset_fingerprint(
                split_dataset
            )
        }

    return information


def tokenizer_signature(tokenizer):
    """Return the tokenizer configuration used for hashing."""

    return {
        "backend": json.loads(
            tokenizer.backend_tokenizer.to_str()
        ),
        "special_tokens": tokenizer.special_tokens_map,
        "special_ids": tokenizer.all_special_ids
    }


def tokenizer_fingerprint(tokenizer):
    """Hash tokenizer behavior and special-token settings."""

    signature = tokenizer_signature(tokenizer)

    encoded = json.dumps(
        signature,
        sort_keys=True
    ).encode("utf-8")

    return hashlib.sha256(encoded).hexdigest()


def collect_tokenizer_info(tokenizer):
    """Record tokenizer identity."""

    return {
        "vocabulary_size": len(tokenizer),
        "sha256": tokenizer_fingerprint(tokenizer)
    }


def collect_environment(device):
    """Record the software and hardware environment."""

    device = torch.device(device)

    return {
        "python": platform.python_version(),
        "platform": platform.platform(),

        "torch": torch.__version__,
        "transformers": transformers.__version__,
        "datasets": datasets.__version__,
        "numpy": np.__version__,

        "cuda": torch.version.cuda,

        "cudnn": (
            torch.backends.cudnn.version()
            if device.type == "cuda"
            else None
        ),

        "device": str(device),

        "gpu": (
            torch.cuda.get_device_name(device)
            if device.type == "cuda"
            else None
        ),

        "gpu_count": (
            torch.cuda.device_count()
            if device.type == "cuda"
            else 0
        ),

        "deterministic_algorithms": (
            torch.are_deterministic_algorithms_enabled()
        ),

        "cudnn_deterministic": (
            torch.backends.cudnn.deterministic
        ),

        "cudnn_benchmark": (
            torch.backends.cudnn.benchmark
        )
    }


def collect_git_info(project_root=PROJECT_ROOT):
    """Record the Git commit and working-tree status."""

    try:

        commit = subprocess.check_output(
            ["git", "rev-parse", "HEAD"],
            cwd=project_root,
            text=True,
            stderr=subprocess.DEVNULL
        ).strip()

        status = subprocess.check_output(
            ["git", "status", "--porcelain"],
            cwd=project_root,
            text=True,
            stderr=subprocess.DEVNULL
        ).strip()

        return {
            "code_commit": commit,
            "working_tree_dirty": bool(status)
        }

    except (OSError, subprocess.CalledProcessError):

        return {
            "code_commit": None,
            "working_tree_dirty": None
        }


def collect_checkpoint_info(directory, filename):
    """Record checkpoint identity and file size."""

    path = Path(directory) / filename

    return {
        "filename": filename,
        "size_bytes": path.stat().st_size,
        "checkpoint_sha256": sha256_file(path)
    }

def collect_run_provenance(
    config,
    dataset,
    tokenizer,
    device,
    experiment,
    pilot=False
):
    """Collect experiment provenance before training."""

    return {
        "schema_version": 1,

        "experiment_name": experiment,

        "run_type": "pilot" if pilot else "final",

        "seed": config["seed"],

        "model": {
            "name": config["model_name"],
            "revision": config.get("model_revision")
        },

        "dataset": {
            "name": config["dataset_name"],
            "configuration": config["dataset_config"],
            "revision": config.get("dataset_revision"),
            "sequence_length": config["max_seq_length"],
            "splits": collect_dataset_info(dataset)
        },

        "tokenizer": collect_tokenizer_info(tokenizer),

        "environment": collect_environment(device),

        "git": collect_git_info()
    }


def save_run_provenance(
    directory,
    provenance,
    checkpoint_filename
):
    """Complete and save provenance after checkpoint creation."""

    directory = Path(directory)

    payload = {
        **provenance,

        "checkpoint": collect_checkpoint_info(
            directory,
            checkpoint_filename
        )
    }

    output_path = directory / "provenance.json"

    contents = json.dumps(
        payload,
        indent=4,
        allow_nan=False
    )

    with output_path.open(
        "x",
        encoding="utf-8"
    ) as file:

        file.write(contents + "\n")

    return payload