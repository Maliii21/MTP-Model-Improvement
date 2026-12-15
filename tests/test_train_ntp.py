import importlib
import json

import pytest
import torch
import yaml

from datasets import Dataset
from transformers import GPT2Config, GPT2LMHeadModel

from data.data_pipeline import load_config
from training.train_ntp import resolve_training_steps

from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from transformers import PreTrainedTokenizerFast

trainer = importlib.import_module("training.train_ntp")

TRAIN_CONFIG = {"max_steps": 500}


def test_default_training_steps():
    assert resolve_training_steps(TRAIN_CONFIG) == 500


def test_default_pilot_steps():
    assert resolve_training_steps(
        TRAIN_CONFIG,
        pilot=True
    ) == 20


def test_explicit_max_steps():
    assert resolve_training_steps(
        TRAIN_CONFIG,
        max_steps=10
    ) == 10


def test_explicit_max_steps_overrides_pilot():
    assert resolve_training_steps(
        TRAIN_CONFIG,
        max_steps=30,
        pilot=True
    ) == 30


@pytest.mark.parametrize("max_steps", [0, -1])
def test_invalid_max_steps(max_steps):
    with pytest.raises(
        ValueError,
        match="max_steps must be positive"
    ):
        resolve_training_steps(
            TRAIN_CONFIG,
            max_steps=max_steps
        )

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
def ntp_training_setup(monkeypatch, tmp_path):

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
        ).tolist()

        samples.append({
            "input_ids": ids,
            "attention_mask": [1] * 8,
            "labels": ids.copy()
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

    def build_tiny_model(current_config):

        torch.manual_seed(current_config["seed"])

        model_config = GPT2Config(
            vocab_size=64,
            n_positions=16,
            n_embd=32,
            n_layer=2,
            n_head=4,
            bos_token_id=0,
            eos_token_id=1,
            pad_token_id=1,
            use_cache=False
        )

        return GPT2LMHeadModel(model_config)

    monkeypatch.setattr(
        trainer,
        "load_config",
        lambda: config
    )

    monkeypatch.setattr(
        trainer,
        "prepare_dataset",
        lambda config: (dataset, TinyTokenizer())
    )

    monkeypatch.setattr(
        trainer,
        "build_base_ntp",
        build_tiny_model
    )

    monkeypatch.setattr(
        torch.cuda,
        "is_available",
        lambda: False
    )

    return config

def test_ntp_training_and_checkpoint(
    ntp_training_setup,
    tmp_path
):

    output_dir = tmp_path / "ntp_run"

    results = trainer.train(
        max_steps=3,
        output_dir=output_dir,
        seed=43
    )

    assert results["experiment_name"] == "base_ntp"

    assert results["seed"] == 43

    assert results["planned_optimizer_updates"] == 3

    assert results["successful_optimizer_updates"] == 3

    assert results["training_steps"] == 3

    assert results["micro_steps"] == 12

    assert results["skipped_updates"] == 0

    assert results["training_input_tokens"] == 192

    assert results["effective_batch_size"] == 8

    assert results["total_parameters"] > 0

    assert results["trainable_parameters"] == (
        results["total_parameters"]
    )

    assert results["average_head1_training_loss"] == (
        results["average_training_loss"]
    )

    assert (output_dir / "model.safetensors").is_file()

    assert (output_dir / "config.json").is_file()

    assert (output_dir / "metrics.json").is_file()

    assert (output_dir / "training_logs.json").is_file()

    assert (output_dir / "shared_config.yaml").is_file()

    saved_config = yaml.safe_load(
        (output_dir / "shared_config.yaml").read_text(
            encoding="utf-8"
        )
    )

    assert saved_config["seed"] == 43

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
        entry["micro_steps"] for entry in logs
    ] == [4, 8, 12]

    for entry in logs:

        assert entry["head1_loss"] == pytest.approx(
            entry["training_loss"]
        )

    restored_model = GPT2LMHeadModel.from_pretrained(
        str(output_dir),
        local_files_only=True
    )

    restored_model.eval()

    with torch.no_grad():

        outputs = restored_model(
            input_ids=torch.tensor([[2, 3, 4, 5]])
        )

    assert outputs.logits.shape == (1, 4, 64)

    assert torch.isfinite(outputs.logits).all()

def test_ntp_existing_run_directory_is_protected(
    ntp_training_setup,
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
            output_dir=output_dir
        )

    assert original_file.read_text(
        encoding="utf-8"
    ) == '{"original": true}'

def test_ntp_default_pilot_directory(
    ntp_training_setup,
    tmp_path
):

    results = trainer.train(
        max_steps=2,
        pilot=True,
        seed=44
    )

    expected_dir = (
        tmp_path
        / "runs"
        / "base_ntp"
        / "seed_44"
        / "pilot"
    )

    assert results["experiment"] == "pilot"

    assert results["seed"] == 44

    assert results["successful_optimizer_updates"] == 2

    assert results["micro_steps"] == 8

    assert results["validation_sequences"] == 4

    assert (expected_dir / "metrics.json").is_file()

    assert (expected_dir / "model.safetensors").is_file()

    assert (expected_dir / "training_logs.json").is_file()

    assert (expected_dir / "shared_config.yaml").is_file()

class SimulatedGradScaler:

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


def test_ntp_skipped_optimizer_update(
    ntp_training_setup,
    monkeypatch,
    tmp_path
):

    monkeypatch.setattr(
        torch.amp,
        "GradScaler",
        SimulatedGradScaler
    )

    output_dir = tmp_path / "ntp_skipped_run"

    results = trainer.train(
        max_steps=3,
        output_dir=output_dir,
        seed=42
    )

    assert results["successful_optimizer_updates"] == 3

    assert results["skipped_updates"] == 1

    assert results["micro_steps"] == 16

    assert results["training_input_tokens"] == 256

    logs = json.loads(
        (output_dir / "training_logs.json").read_text(
            encoding="utf-8"
        )
    )

    assert [
        entry["step"] for entry in logs
    ] == [1, 2, 3]

    assert [
        entry["micro_steps"] for entry in logs
    ] == [4, 12, 16]

    assert [
        entry["skipped_updates"] for entry in logs
    ] == [0, 1, 1]

def test_ntp_run_provenance(
    ntp_training_setup,
    tmp_path
):

    from training.provenance import sha256_file

    output_dir = tmp_path / "ntp_provenance"

    trainer.train(
        max_steps=2,
        output_dir=output_dir,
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

    assert provenance["experiment_name"] == "base_ntp"

    assert provenance["run_type"] == "final"

    assert provenance["seed"] == 43

    assert provenance["model"]["revision"] == (
        ntp_training_setup["model_revision"]
    )

    assert provenance["dataset"]["revision"] == (
        ntp_training_setup["dataset_revision"]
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

    checkpoint = provenance["checkpoint"]

    assert checkpoint["filename"] == "model.safetensors"

    assert checkpoint["size_bytes"] > 0

    assert checkpoint["checkpoint_sha256"] == (
        sha256_file(
            output_dir / "model.safetensors"
        )
    )
