"""Offline checks for the NTP/MTP comparison and its exported artifacts."""

import csv
import hashlib
import json
import math
from decimal import Decimal

import pytest
from PIL import Image

from evaluation import compare as comparison


def write_json(path, record):
    path.write_text(json.dumps(record), encoding="utf-8")


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


@pytest.fixture
def records(tmp_path):
    evaluation = {
        "schema_version": 1,
        "dataset": {"name": "synthetic", "configuration": "raw", "split": "validation",
                    "validation_blocks": 10, "sequence_length": 5, "blocks_sha256": "1" * 64},
        "evaluation": {"batch_size": 2, "precision": "float32"},
        "tokenizer": {"vocabulary_size": 3, "sha256": "2" * 64},
        "models": {
            "ntp": {"checkpoint": "/tmp/ntp", "checkpoint_sha256": "3" * 64, "evaluation_tokens": 40,
                    "validation_loss": 0.5, "perplexity": math.exp(0.5), "top1_accuracy": 0.75},
            "mtp": {"checkpoint": "/tmp/mtp", "checkpoint_sha256": "4" * 64, "evaluation_tokens": 40,
                    "validation_loss": 0.75, "perplexity": math.exp(0.75), "top1_accuracy": 0.625},
        },
    }
    shared = {
        "experiment": "final", "model_name": "synthetic-gpt2", "seed": 3, "batch_size": 2,
        "sequence_length": 5, "gradient_accumulation_steps": 2, "effective_batch_size": 4,
        "micro_steps": 8, "skipped_updates": 1, "training_input_tokens": 80, "learning_rate": 0.01,
        "optimizer": "AdamW", "fp16": True, "validation_sequences": 10, "evaluation_tokens": 40,
        "validation_loss": 9.0, "top1_accuracy": 0.0,
    }
    ntp = {**shared, "model": "Base NTP", "training_steps": 3,
           "training_time_seconds": 5, "peak_gpu_memory_gib": 1.5}
    mtp = {**shared, "model": "Standard MTP", "successful_optimizer_updates": 3,
           "training_time_seconds": 6, "peak_gpu_memory_gib": 2.25, "weight_decay": 0.01}

    paths = tuple(tmp_path / name for name in ("evaluation.json", "ntp.json", "mtp.json"))
    for path, record in zip(paths, (evaluation, ntp, mtp), strict=True):
        write_json(path, record)
    return paths


def test_metrics_use_shared_quality_and_final_training_costs(records):
    rows, unavailable = comparison.compare(*records)
    assert [(row.metric, row.unit, row.direction) for row in rows] == [
        ("validation_loss", "nats/token", "lower"),
        ("perplexity", "dimensionless", "lower"),
        ("top1_accuracy", "%", "higher"),
        ("training_time_seconds", "s", "lower"),
        ("peak_gpu_memory_gib", "GiB", "lower"),
    ]
    assert rows[0].ntp == Decimal("0.5")
    assert rows[0].mtp == Decimal("0.75")
    assert rows[0].difference == Decimal("0.25")
    assert rows[0].relative_percent == Decimal(50)
    assert rows[1].difference == Decimal(str(math.exp(0.75))) - Decimal(str(math.exp(0.5)))
    assert rows[2].ntp == Decimal(75) and rows[2].mtp == Decimal("62.5")
    assert rows[2].difference == Decimal("-12.5")
    assert float(rows[2].relative_percent) == pytest.approx(-100 / 6)
    assert rows[3].difference == 1 and rows[3].relative_percent == Decimal(20)
    assert rows[4].difference == Decimal("0.75") and rows[4].relative_percent == Decimal(50)
    assert rows[0].ntp_source.endswith("evaluation.json#models.ntp.validation_loss")
    assert rows[2].mtp_source.endswith("evaluation.json#models.mtp.top1_accuracy")
    assert rows[3].ntp_source.endswith("ntp.json#training_time_seconds")
    assert rows[4].mtp_source.endswith("mtp.json#peak_gpu_memory_gib")
    assert "weight_decay" in unavailable


def test_zero_accuracy_baseline_has_unavailable_relative_difference(records, tmp_path):
    payload = json.loads(records[0].read_bytes())
    payload["models"]["ntp"]["top1_accuracy"] = 0
    write_json(records[0], payload)
    rows, _ = comparison.compare(*records)
    assert rows[2].difference == Decimal("62.5")
    assert rows[2].relative_percent is None

    output = tmp_path / "zero.csv"
    comparison.write_csv(output, rows)
    with output.open(encoding="utf-8", newline="") as stream:
        accuracy = list(csv.DictReader(stream))[2]
    assert accuracy["delta_unit"] == "pp"
    assert accuracy["relative_delta_vs_ntp_pct"] == "NA"


@pytest.mark.parametrize("invalid", [None, "not json", "[]", '{"key": 1, "key": 2}'])
def test_rejects_missing_and_malformed_input(records, invalid):
    if invalid is None:
        records[0].unlink()
    else:
        records[0].write_text(invalid, encoding="utf-8")
    with pytest.raises(ValueError, match=r"evaluation\.json"):
        comparison.compare(*records)


@pytest.mark.parametrize(("key", "value", "message"), [
    ("validation_loss", float("nan"), "Non-finite JSON number"),
    ("perplexity", float("inf"), "Non-finite JSON number"),
    ("validation_loss", -0.01, "finite number"),
    ("top1_accuracy", 1.4, "invalid accuracy"),
    ("perplexity", 12, "inconsistent loss and perplexity"),
    ("top1_accuracy", True, "finite number"),
    ("evaluation_tokens", 39, "inconsistent next-token counts"),
])
def test_rejects_invalid_quality_metrics(records, key, value, message):
    payload = json.loads(records[0].read_bytes())
    payload["models"]["mtp"][key] = value
    write_json(records[0], payload)
    with pytest.raises(ValueError, match=message):
        comparison.compare(*records)


@pytest.mark.parametrize(("updates", "message"), [
    ({"experiment": "pilot"}, "final Standard MTP"),
    ({"peak_gpu_memory_gib": -1}, "peak_gpu_memory_gib"),
    ({"training_time_seconds": 0}, "must be positive"),
    ({"seed": 7}, "budgets differ: seed"),
    ({"validation_sequences": 11}, "validation counts"),
    ({"micro_steps": 9}, "inconsistent training counts"),
    ({"training_input_tokens": 81}, "inconsistent training counts"),
    ({"skipped_updates": 2, "micro_steps": 10, "training_input_tokens": 100}, "budgets differ"),
    ({"dataset_config": "different"}, "dataset_config differs"),
])
def test_rejects_incompatible_training_records(records, updates, message):
    mtp = json.loads(records[2].read_bytes())
    write_json(records[2], {**mtp, **updates})
    with pytest.raises(ValueError, match=message):
        comparison.compare(*records)


def test_requires_training_memory_in_gib(records):
    ntp = json.loads(records[1].read_bytes())
    ntp["peak_gpu_memory_mb"] = ntp.pop("peak_gpu_memory_gib") * 1024
    write_json(records[1], ntp)
    with pytest.raises(ValueError, match="peak_gpu_memory_gib"):
        comparison.compare(*records)


def test_cli_exports_stable_csv_and_valid_figures(records, tmp_path):
    original_hashes = [sha256(path) for path in records]
    output = tmp_path / "metrics.csv"
    figures = tmp_path / "figures"
    args = ["--evaluation", str(records[0]), "--ntp-metrics", str(records[1]),
            "--mtp-metrics", str(records[2]), "--csv", str(output), "--figures-dir", str(figures)]
    comparison.main(args)
    original_csv = output.read_bytes()
    comparison.main(args)

    assert original_csv == output.read_bytes()
    with output.open(encoding="utf-8", newline="") as stream:
        reader = csv.DictReader(stream)
        assert tuple(reader.fieldnames) == comparison.CSV_COLUMNS
        rows = list(reader)
    assert len(rows) == 5
    assert rows[2]["delta_unit"] == "pp" and Decimal(rows[2]["delta_mtp_minus_ntp"]) == Decimal("-12.5")
    assert {path.name for path in figures.iterdir()} == {"validation_metrics.png", "training_cost.png"}
    for path in figures.iterdir():
        with Image.open(path) as image:
            assert image.format == "PNG" and image.width > 1000 and image.height > 700
            image.load()
    assert [sha256(path) for path in records] == original_hashes


def test_conflicting_output_cannot_overwrite_input(records, tmp_path):
    original_hashes = [sha256(path) for path in records]
    with pytest.raises(ValueError, match="must not overwrite source files"):
        comparison.generate(*records, records[0], tmp_path / "figures")
    assert [sha256(path) for path in records] == original_hashes


def test_failed_validation_preserves_inputs_and_existing_outputs(records, tmp_path):
    output = tmp_path / "metrics.csv"
    output.write_bytes(b"previous output\n")
    figures = tmp_path / "figures"
    mtp = json.loads(records[2].read_bytes())
    write_json(records[2], {**mtp, "experiment": "pilot"})
    original_hashes = [sha256(path) for path in records]
    with pytest.raises(ValueError, match="final Standard MTP"):
        comparison.generate(*records, output, figures)
    assert output.read_bytes() == b"previous output\n"
    assert not figures.exists()
    assert [sha256(path) for path in records] == original_hashes


def test_failed_render_does_not_replace_existing_artifacts(records, tmp_path, monkeypatch):
    output = tmp_path / "metrics.csv"
    figures = tmp_path / "figures"
    figures.mkdir()
    artifacts = [output, figures / "validation_metrics.png", figures / "training_cost.png"]
    for path in artifacts:
        path.write_bytes(b"previous output")
    original_hashes = [sha256(path) for path in (*records, *artifacts)]

    def fail_render(path, *_args):
        if path.name == "training_cost.png":
            raise OSError("could not render training cost")
        path.write_bytes(b"partial output")

    monkeypatch.setattr(comparison, "write_figure", fail_render)
    with pytest.raises(OSError, match="could not render training cost"):
        comparison.generate(*records, output, figures)
    assert [sha256(path) for path in (*records, *artifacts)] == original_hashes
    assert not list(tmp_path.rglob(".comparison-*"))
