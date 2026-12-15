"""Integration tests for Phase 2 MTP training."""

import importlib
import json

import pytest
import torch

from datasets import Dataset
from data.data_pipeline import load_config

from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from transformers import PreTrainedTokenizerFast

trainer = importlib.import_module("training.train_mtp")


def TinyTokenizer():

    vocabulary = {
        f"token_{index}": index
        for index in range(64)
    }

    backend = Tokenizer(
        WordLevel(
            vocab=vocabulary,
            unk_token="token_0"
        )
    )

    return PreTrainedTokenizerFast(
        tokenizer_object=backend,
        unk_token="token_0",
        eos_token="token_1",
        pad_token="token_1"
    )


@pytest.fixture
def training_setup(monkeypatch, tiny_mtp, tmp_path):
    config = load_config()

    config["training"]["batch_size"] = 2
    config["training"]["gradient_accumulation_steps"] = 4
    config["training"]["fp16"] = False
    config["training"]["logging_steps"] = 1

    config["evaluation"]["batch_size"] = 2

    config["phase2"]["output_root"] = str(
        tmp_path / "runs"
    )

    generator = torch.Generator().manual_seed(42)

    samples = []

    for _ in range(32):
        ids = torch.randint(
            0, 64, (8,), generator=generator
        )

        samples.append({
            "input_ids": ids.tolist(),
            "attention_mask": [1] * 8,
            "labels": ids.tolist()
        })

    dataset = {
        "train": Dataset.from_list(samples),

        "validation": Dataset.from_list(
            samples[:4]
        ),

        "test": Dataset.from_list(
            samples[4:8]
        )
    }

    monkeypatch.setattr(
        trainer, "load_config", lambda: config
    )

    monkeypatch.setattr(
        trainer,
        "prepare_dataset",
        lambda config: (dataset, TinyTokenizer())
    )

    monkeypatch.setattr(
        trainer,
        "MTPModel",
        lambda config: tiny_mtp
    )

    monkeypatch.setattr(
        torch.cuda,
        "is_available",
        lambda: False
    )

    return config


@pytest.mark.parametrize(
    "experiment,expected",
    [
        ("standard_mtp", [0.5, 0.5, 0.5]),
        ("improved_mtp", [0.1, 0.5, 0.9]),
        ("reverse_mtp", [0.9, 0.5, 0.1]),
        ("constant_low_mtp", [0.1, 0.1, 0.1])
    ]
)
def test_training_schedule_and_accumulation(
    training_setup,
    monkeypatch,
    tmp_path,
    experiment,
    expected
):
    observed_weights = []

    original_loss = trainer.mtp_loss

    def tracked_loss(*args, **kwargs):
        observed_weights.append(
            kwargs["loss_weights"][1]
        )

        return original_loss(*args, **kwargs)

    monkeypatch.setattr(
        trainer, "mtp_loss", tracked_loss
    )

    output_dir = tmp_path / experiment

    results = trainer.train(
        max_steps=3,
        output_dir=output_dir,
        experiment=experiment,
        seed=43
    )

    assert results["seed"] == 43

    assert results["experiment_name"] == experiment

    assert results["successful_optimizer_updates"] == 3

    assert results["micro_steps"] == 12

    assert results["skipped_updates"] == 0

    assert results["training_input_tokens"] == 192

    assert results[
        "successful_auxiliary_weights"
    ] == pytest.approx(expected)

    expected_micro_weights = [
        weight
        for weight in expected
        for _ in range(4)
    ]

    assert observed_weights == pytest.approx(
        expected_micro_weights
    )

    assert results[
        "mean_auxiliary_weight"
    ] == pytest.approx(sum(expected) / 3)

    assert (output_dir / "model.pt").is_file()

    assert (output_dir / "metrics.json").is_file()

    assert (output_dir / "training_logs.json").is_file()

    assert (output_dir / "shared_config.yaml").is_file()

    logs = json.loads(
        (output_dir / "training_logs.json").read_text(
            encoding="utf-8"
        )
    )

    assert len(logs) == 3

    for index, entry in enumerate(logs):
        assert entry["step"] == index + 1

        assert entry["schedule_index"] == index

        assert entry[
            "auxiliary_weight"
        ] == pytest.approx(expected[index])

        assert entry[
            "training_loss"
        ] == pytest.approx(
            entry["head1_loss"]
            + entry["auxiliary_weight"]
            * entry["head2_loss"],
            rel=1e-6
        )


def test_existing_run_directory_is_protected(
    training_setup,
    tmp_path
):
    output_dir = tmp_path / "existing_run"

    output_dir.mkdir()

    original_file = output_dir / "metrics.json"

    original_file.write_text(
        '{"original": true}',
        encoding="utf-8"
    )

    with pytest.raises(FileExistsError):
        trainer.train(
            max_steps=3,
            output_dir=output_dir,
            experiment="improved_mtp"
        )

    assert original_file.read_text(
        encoding="utf-8"
    ) == '{"original": true}'


@pytest.mark.parametrize(
    "experiment",
    ["unknown", "base_ntp"]
)
def test_invalid_training_experiment(
    training_setup,
    experiment
):
    with pytest.raises(ValueError):
        trainer.train(
            max_steps=3,
            experiment=experiment
        )


def test_default_run_directory(
    training_setup,
    tmp_path
):
    trainer.train(
        max_steps=2,
        pilot=True,
        experiment="improved_mtp",
        seed=44
    )

    expected_dir = (
        tmp_path
        / "runs"
        / "improved_mtp"
        / "seed_44"
        / "pilot"
    )

    assert (expected_dir / "metrics.json").is_file()

    assert (expected_dir / "model.pt").is_file()

class SimulatedGradScaler:
    """Simulate one skipped optimizer update on CPU."""

    def __init__(self, *args, **kwargs):
        self.current_scale = 1024.0
        self.attempts = 0
        self.skipped = False

    def is_enabled(self):
        return True

    def scale(self, loss):
        return loss

    def get_scale(self):
        return self.current_scale

    def step(self, optimizer):
        self.attempts += 1

        self.skipped = self.attempts == 2

        if not self.skipped:
            optimizer.step()

    def update(self):
        if self.skipped:
            self.current_scale /= 2.0

def test_skipped_update_does_not_advance_schedule(
    training_setup,
    monkeypatch,
    tmp_path
):
    observed_weights = []
    observed_losses = []

    original_loss = trainer.mtp_loss

    def tracked_loss(*args, **kwargs):
        observed_weights.append(
            kwargs["loss_weights"][1]
        )

        total, components = original_loss(
            *args, **kwargs
        )

        observed_losses.append({
            "total": total.detach().item(),
            "head1": components["head1_loss"].item(),
            "head2": components["head2_loss"].item()
        })

        return total, components

    monkeypatch.setattr(
        trainer, "mtp_loss", tracked_loss
    )

    monkeypatch.setattr(
        torch.amp,
        "GradScaler",
        SimulatedGradScaler
    )

    output_dir = tmp_path / "skipped_update_test"

    results = trainer.train(
        max_steps=3,
        output_dir=output_dir,
        experiment="improved_mtp",
        seed=42
    )

    assert results[
        "successful_optimizer_updates"
    ] == 3

    assert results["skipped_updates"] == 1

    assert results["micro_steps"] == 16

    assert results["training_input_tokens"] == 256

    assert results[
        "successful_auxiliary_weights"
    ] == pytest.approx([0.1, 0.5, 0.9])

    assert results[
        "mean_auxiliary_weight"
    ] == pytest.approx(0.5)

    expected_weights = (
        [0.1] * 4
        + [0.5] * 4
        + [0.5] * 4
        + [0.9] * 4
    )

    assert observed_weights == pytest.approx(
        expected_weights
    )

    logs = json.loads(
        (output_dir / "training_logs.json").read_text(
            encoding="utf-8"
        )
    )

    assert len(logs) == 3

    assert [
        entry["step"] for entry in logs
    ] == [1, 2, 3]

    assert [
        entry["skipped_updates"] for entry in logs
    ] == [0, 1, 1]

    assert [
        entry["auxiliary_weight"] for entry in logs
    ] == pytest.approx([0.1, 0.5, 0.9])

    successful_groups = [
        observed_losses[0:4],
        observed_losses[8:12],
        observed_losses[12:16]
    ]

    for entry, group in zip(logs, successful_groups):
        assert entry["training_loss"] == pytest.approx(
            sum(item["total"] for item in group) / 4
        )

        assert entry["head1_loss"] == pytest.approx(
            sum(item["head1"] for item in group) / 4
        )

        assert entry["head2_loss"] == pytest.approx(
            sum(item["head2"] for item in group) / 4
        )

@pytest.mark.parametrize(
    "experiment",
    [
        "standard_mtp",
        "improved_mtp",
        "reverse_mtp",
        "constant_low_mtp"
    ]
)
def test_mtp_run_provenance(
    training_setup,
    tmp_path,
    experiment
):

    from training.provenance import sha256_file

    output_dir = tmp_path / experiment

    results = trainer.train(
        max_steps=3,
        output_dir=output_dir,
        experiment=experiment,
        seed=43
    )

    provenance_path = output_dir / "provenance.json"

    assert provenance_path.is_file()

    provenance = json.loads(
        provenance_path.read_text(
            encoding="utf-8"
        )
    )

    assert provenance["schema_version"] == 1

    assert provenance["experiment_name"] == experiment

    assert provenance["run_type"] == "final"

    assert provenance["seed"] == 43

    assert results["experiment_name"] == experiment

    assert results["seed"] == 43

    assert provenance["model"]["name"] == (
        training_setup["model_name"]
    )

    assert provenance["model"]["revision"] == (
        training_setup["model_revision"]
    )

    assert provenance["dataset"]["name"] == (
        training_setup["dataset_name"]
    )

    assert provenance["dataset"]["revision"] == (
        training_setup["dataset_revision"]
    )

    splits = provenance["dataset"]["splits"]

    assert set(splits) == {
        "train",
        "validation",
        "test"
    }

    assert splits["train"]["sequences"] == 32

    assert splits["validation"]["sequences"] == 4

    assert splits["test"]["sequences"] == 4

    for split_info in splits.values():

        assert len(
            split_info["blocks_sha256"]
        ) == 64

    assert provenance["tokenizer"]["vocabulary_size"] == 64

    assert len(
        provenance["tokenizer"]["sha256"]
    ) == 64

    assert provenance["environment"]["device"] == "cpu"

    assert "code_commit" in provenance["git"]

    assert "working_tree_dirty" in provenance["git"]

    checkpoint = provenance["checkpoint"]

    assert checkpoint["filename"] == "model.pt"

    assert checkpoint["size_bytes"] > 0

    assert checkpoint["checkpoint_sha256"] == (
        sha256_file(output_dir / "model.pt")
    )

    assert isinstance(
        results["total_parameters"],
        int
    )

    assert isinstance(
        results["trainable_parameters"],
        int
    )

    assert results["total_parameters"] > 0

def test_mtp_dataset_fingerprints_match_across_seeds(
    training_setup,
    tmp_path
):

    first_dir = tmp_path / "seed_42"

    second_dir = tmp_path / "seed_43"

    trainer.train(
        max_steps=2,
        output_dir=first_dir,
        experiment="improved_mtp",
        seed=42
    )

    trainer.train(
        max_steps=2,
        output_dir=second_dir,
        experiment="improved_mtp",
        seed=43
    )

    first = json.loads(
        (first_dir / "provenance.json").read_text(
            encoding="utf-8"
        )
    )

    second = json.loads(
        (second_dir / "provenance.json").read_text(
            encoding="utf-8"
        )
    )

    assert first["seed"] == 42

    assert second["seed"] == 43

    assert first["dataset"] == second["dataset"]

    assert first["tokenizer"] == second["tokenizer"]

    assert first["model"] == second["model"]
