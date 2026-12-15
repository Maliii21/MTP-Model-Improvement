"""Tests for Phase 2 experiment provenance."""

import hashlib
import json
import subprocess

import pytest
import torch

from datasets import Dataset
from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from transformers import PreTrainedTokenizerFast

from training.provenance import (
    sha256_file,
    dataset_fingerprint,
    collect_dataset_info,
    tokenizer_fingerprint,
    collect_tokenizer_info,
    collect_environment,
    collect_git_info,
    collect_checkpoint_info
)


@pytest.fixture
def sample_dataset():

    return Dataset.from_dict({
        "input_ids": [
            [1, 2, 3],
            [4, 5, 6]
        ],
        "attention_mask": [
            [1, 1, 1],
            [1, 1, 1]
        ],
        "labels": [
            [1, 2, 3],
            [4, 5, 6]
        ]
    })


@pytest.fixture
def tiny_tokenizer():

    backend = Tokenizer(
        WordLevel(
            vocab={
                "[UNK]": 0,
                "[PAD]": 1,
                "hello": 2,
                "world": 3
            },
            unk_token="[UNK]"
        )
    )

    return PreTrainedTokenizerFast(
        tokenizer_object=backend,
        unk_token="[UNK]",
        pad_token="[PAD]"
    )


def test_sha256_file(tmp_path):

    path = tmp_path / "sample.bin"

    path.write_bytes(b"phase2-test")

    expected = hashlib.sha256(
        b"phase2-test"
    ).hexdigest()

    assert sha256_file(path) == expected


def test_sha256_missing_file(tmp_path):

    with pytest.raises(FileNotFoundError):

        sha256_file(tmp_path / "missing.bin")


def test_dataset_fingerprint_matches_reference(
    sample_dataset
):

    reference = hashlib.sha256()

    for row in sample_dataset:

        block = [
            row["input_ids"],
            row["attention_mask"],
            row["labels"]
        ]

        reference.update(
            json.dumps(
                block,
                separators=(",", ":")
            ).encode("utf-8") + b"\n"
        )

    assert dataset_fingerprint(
        sample_dataset
    ) == reference.hexdigest()


def test_dataset_fingerprint_is_repeatable(
    sample_dataset
):

    assert dataset_fingerprint(
        sample_dataset
    ) == dataset_fingerprint(
        sample_dataset
    )


def test_dataset_fingerprint_changes_with_order(
    sample_dataset
):

    reversed_dataset = sample_dataset.select(
        [1, 0]
    )

    assert dataset_fingerprint(
        sample_dataset
    ) != dataset_fingerprint(
        reversed_dataset
    )


@pytest.mark.parametrize(
    "column,new_value",
    [
        ("input_ids", [7, 2, 3]),
        ("attention_mask", [1, 1, 0]),
        ("labels", [1, 2, -100])
    ]
)
def test_dataset_fingerprint_changes_with_content(
    sample_dataset,
    column,
    new_value
):

    rows = [
        dict(row)
        for row in sample_dataset
    ]

    rows[0][column] = new_value

    modified_dataset = Dataset.from_list(rows)

    assert dataset_fingerprint(
        sample_dataset
    ) != dataset_fingerprint(
        modified_dataset
    )


def test_collect_dataset_info(sample_dataset):

    dataset = {
        "train": sample_dataset,
        "validation": sample_dataset.select([0]),
        "test": sample_dataset.select([1])
    }

    information = collect_dataset_info(dataset)

    assert set(information) == {
        "train",
        "validation",
        "test"
    }

    assert information["train"]["sequences"] == 2

    assert information["validation"]["sequences"] == 1

    assert information["test"]["sequences"] == 1

    assert (
        information["train"]["blocks_sha256"]
        == dataset_fingerprint(sample_dataset)
    )


def test_tokenizer_fingerprint_is_repeatable(
    tiny_tokenizer
):

    first = tokenizer_fingerprint(tiny_tokenizer)

    second = tokenizer_fingerprint(tiny_tokenizer)

    assert first == second

    assert len(first) == 64


def test_tokenizer_fingerprint_changes(
    tiny_tokenizer
):

    original = tokenizer_fingerprint(
        tiny_tokenizer
    )

    tiny_tokenizer.add_tokens(["new_token"])

    modified = tokenizer_fingerprint(
        tiny_tokenizer
    )

    assert original != modified


def test_collect_tokenizer_info(tiny_tokenizer):

    information = collect_tokenizer_info(
        tiny_tokenizer
    )

    assert information["vocabulary_size"] == 4

    assert information["sha256"] == (
        tokenizer_fingerprint(tiny_tokenizer)
    )


def test_collect_cpu_environment():

    information = collect_environment("cpu")

    assert information["device"] == "cpu"

    assert information["gpu"] is None

    assert information["gpu_count"] == 0

    assert information["python"]

    assert information["torch"] == torch.__version__

    assert information["transformers"]

    assert information["datasets"]


@pytest.mark.parametrize(
    "status,expected_dirty",
    [
        ("", False),
        (" M training/train_ntp.py\n", True)
    ]
)
def test_collect_git_info(
    monkeypatch,
    tmp_path,
    status,
    expected_dirty
):

    responses = iter([
        "a" * 40 + "\n",
        status
    ])

    def fake_check_output(*args, **kwargs):

        return next(responses)

    monkeypatch.setattr(
        subprocess,
        "check_output",
        fake_check_output
    )

    information = collect_git_info(tmp_path)

    assert information["code_commit"] == "a" * 40

    assert (
        information["working_tree_dirty"]
        is expected_dirty
    )


def test_collect_git_info_unavailable(
    monkeypatch,
    tmp_path
):

    def unavailable(*args, **kwargs):

        raise FileNotFoundError("Git unavailable")

    monkeypatch.setattr(
        subprocess,
        "check_output",
        unavailable
    )

    information = collect_git_info(tmp_path)

    assert information["code_commit"] is None

    assert information["working_tree_dirty"] is None


def test_collect_checkpoint_info(tmp_path):

    path = tmp_path / "model.pt"

    path.write_bytes(b"checkpoint-data")

    information = collect_checkpoint_info(
        tmp_path,
        "model.pt"
    )

    assert information["filename"] == "model.pt"

    assert information["size_bytes"] == (
        len(b"checkpoint-data")
    )

    assert information["checkpoint_sha256"] == (
        sha256_file(path)
    )