"""Offline checks for unified next-token evaluation."""

import json
import math
from types import SimpleNamespace

import pytest
import torch
import yaml
from datasets import Dataset
from safetensors.torch import load_file, save_file
from tokenizers import Tokenizer
from tokenizers.models import BPE
from transformers import GPT2Config, GPT2LMHeadModel, PreTrainedTokenizerFast

from evaluation import evaluate as evaluator
from models.mtp.mtp_model import MTPModel


class StubModel(torch.nn.Module):
    def __init__(self, logits, kind="ntp", auxiliary_value=0.0):
        super().__init__()
        self.register_buffer("logits", torch.tensor(logits, dtype=torch.float64))
        self.kind = kind
        self.auxiliary_value = auxiliary_value

    def forward(self, input_ids, attention_mask):
        assert not self.training
        assert torch.is_inference_mode_enabled()
        assert not torch.is_grad_enabled()
        assert not torch.is_autocast_enabled("cpu")
        assert self.logits.dtype == torch.float32
        logits = self.logits.expand(input_ids.shape[0], -1, -1)
        if self.kind == "ntp":
            return SimpleNamespace(logits=logits)
        return logits, torch.full_like(logits, self.auxiliary_value)


def row(labels, mask=None):
    return {
        "input_ids": [0] * len(labels),
        "attention_mask": [1] * len(labels) if mask is None else mask,
        "labels": labels,
    }


def test_next_token_metrics_and_model_output_equivalence():
    logits = [[math.log(3), 0], [math.log(3), 0], [0, 10]]
    validation = [row([1, 0, 1])]
    ntp_metrics = evaluator.evaluate(StubModel(logits), validation, "ntp", 1, "cpu")

    expected_loss = (math.log(4 / 3) + math.log(4)) / 2
    assert ntp_metrics == pytest.approx({
        "validation_loss": expected_loss,
        "perplexity": math.exp(expected_loss),
        "top1_accuracy": 0.5,
        "evaluation_tokens": 2,
    })
    for auxiliary_value in (-100.0, float("nan")):
        mtp = StubModel(logits, "mtp", auxiliary_value)
        assert evaluator.evaluate(mtp, validation, "mtp", 1, "cpu") == ntp_metrics


def test_padding_and_ignored_labels_do_not_reach_scoring():
    # Pairs at positions 0, 1, 3, and 4 are excluded by the source mask,
    # ignored label, target mask, and source mask respectively.
    validation = [row([0, 99, -100, 1, 99, 99], [0, 1, 1, 1, 0, 1])]
    invalid_logits = [float("nan"), float("inf")]
    logits = [invalid_logits] * 6
    logits[2] = [0, math.log(3)]

    metrics = evaluator.evaluate(StubModel(logits), validation, "ntp", 1, "cpu")

    assert metrics == pytest.approx({
        "validation_loss": math.log(4 / 3), "perplexity": 4 / 3,
        "top1_accuracy": 1.0, "evaluation_tokens": 1,
    })


def test_global_token_mean_keeps_partial_batch_and_skips_empty_batch():
    logits = [[math.log(3), 0]] * 4
    validation = [
        row([0, 1, 1, 1]), row([0, -100, -100, -100]),
        row([0, 0, 0, 0], [0, 0, 0, 0]), row([0, 0, 0, 0], [0, 0, 0, 0]),
        row([1, 0, -100, -100]),
    ]

    metrics = evaluator.evaluate(StubModel(logits), validation, "ntp", 2, "cpu")

    expected_loss = (3 * math.log(4) + math.log(4 / 3)) / 4
    assert metrics == pytest.approx({
        "validation_loss": expected_loss, "perplexity": math.exp(expected_loss),
        "top1_accuracy": 0.25, "evaluation_tokens": 4,
    })


@pytest.mark.parametrize(("validation", "message"), [
    ([], "dataset is empty"),
    ([row([0, -100])], "no valid next-token targets"),
    ([row([0, 1], [1])], "matching.*shapes"),
    ([row([0, 1], [1, 2])], "only 0 or 1"),
    ([row([0, 3])], "out-of-vocabulary scored target"),
])
def test_invalid_validation_data(validation, message):
    with pytest.raises(ValueError, match=message):
        evaluator.evaluate(StubModel([[0, 0]] * 2), validation, "ntp", 1, "cpu")


@pytest.mark.parametrize(("logits", "message"), [
    ([[0.0, 0.0]], "primary logits of shape"),
    ([[0.0, float("nan")], [0.0, 0.0]], "non-finite scored logits"),
    ([[3.0e38, -3.0e38], [0.0, 0.0]], "non-finite cross-entropy"),
    ([[0.0, -1000.0], [0.0, 0.0]], "perplexity overflowed"),
])
def test_invalid_primary_predictions(logits, message):
    with pytest.raises(ValueError, match=message):
        evaluator.evaluate(StubModel(logits), [row([0, 1])], "ntp", 1, "cpu")


def save_tokenizer(directory, vocab=None):
    vocab = {"<eos>": 0, "a": 1, "b": 2} if vocab is None else vocab
    tokenizer = PreTrainedTokenizerFast(
        tokenizer_object=Tokenizer(BPE(vocab=vocab, merges=[], unk_token="<eos>")),
        eos_token="<eos>", pad_token="<eos>", bos_token="<eos>", unk_token="<eos>",
    )
    tokenizer.save_pretrained(directory)


@pytest.fixture
def local_checkpoints(tmp_path):
    ntp_directory = tmp_path / "ntp"
    mtp_directory = tmp_path / "mtp"
    config = GPT2Config(
        vocab_size=3, n_positions=8, n_embd=8, n_layer=1, n_head=2,
        bos_token_id=0, eos_token_id=0, pad_token_id=0, use_cache=False,
    )
    project = {
        "model_name": "synthetic-gpt2", "dataset_name": "synthetic-wikitext",
        "dataset_config": "synthetic-raw", "seed": 42, "max_seq_length": 4,
        "mtp": {"num_heads": 2, "loss_weights": [1.0, 0.5]},
        "evaluation": {"split": "validation", "batch_size": 2},
    }
    torch.manual_seed(0)
    GPT2LMHeadModel(config).save_pretrained(ntp_directory, safe_serialization=True)
    save_tokenizer(ntp_directory)

    mtp_directory.mkdir()
    mtp = MTPModel({**project, "model_name": str(ntp_directory)})
    with torch.no_grad():
        mtp.base.transformer.wte.weight[1, 0] += 1.0
        mtp.head2.weight.fill_(0.125)
    mtp.base.config.save_pretrained(mtp_directory)
    save_tokenizer(mtp_directory)
    (mtp_directory / "shared_config.yaml").write_text(yaml.safe_dump(project), encoding="utf-8")
    torch.save(mtp.state_dict(), mtp_directory / "model.pt")
    return ntp_directory, mtp_directory, project


def test_local_ntp_and_strict_mtp_loading(local_checkpoints):
    ntp_directory, mtp_directory, project = local_checkpoints
    config = evaluator.load_backbone_config(ntp_directory)
    ntp = evaluator.load_ntp_checkpoint(ntp_directory, config)
    mtp = evaluator.load_mtp_checkpoint(mtp_directory, ntp_directory, project)
    state = torch.load(mtp_directory / "model.pt", map_location="cpu", weights_only=True)

    assert ntp.get_input_embeddings().weight is ntp.get_output_embeddings().weight
    assert mtp.base.transformer.wte.weight is mtp.base.lm_head.weight
    assert mtp.base.lm_head.weight[1, 0].item() != ntp.lm_head.weight[1, 0].item()
    for key, tensor in mtp.state_dict().items():
        torch.testing.assert_close(tensor, state[key], rtol=0, atol=0)


@pytest.mark.parametrize(("damage", "message"), [
    ("missing", "Missing key.*head2"),
    ("shape", "size mismatch.*head2"),
    ("tied", "inconsistent tied embedding"),
])
def test_strict_mtp_loader_rejects_damaged_weights(local_checkpoints, damage, message):
    ntp_directory, mtp_directory, project = local_checkpoints
    weights = mtp_directory / "model.pt"
    state = torch.load(weights, map_location="cpu", weights_only=True)
    if damage == "missing":
        del state["head2.weight"]
    elif damage == "shape":
        state["head2.weight"] = state["head2.weight"][:-1]
    else:
        state["base.lm_head.weight"] = state["base.lm_head.weight"] + 1
    torch.save(state, weights)

    with pytest.raises(ValueError, match=message):
        evaluator.load_mtp_checkpoint(mtp_directory, ntp_directory, project)


def test_checkpoint_configuration_mismatch_is_rejected(local_checkpoints):
    ntp_directory, mtp_directory, project = local_checkpoints
    with pytest.raises(ValueError, match="differs for 'max_seq_length'"):
        evaluator.load_mtp_checkpoint(mtp_directory, ntp_directory, {**project, "max_seq_length": 5})

    config = evaluator.load_backbone_config(mtp_directory)
    config.n_positions += 1
    config.save_pretrained(mtp_directory)
    with pytest.raises(ValueError, match="backbone configurations differ"):
        evaluator.load_mtp_checkpoint(mtp_directory, ntp_directory, project)


def test_missing_local_checkpoint_has_no_fallback(local_checkpoints):
    ntp_directory, mtp_directory, project = local_checkpoints
    (ntp_directory / "model.safetensors").unlink()
    config = evaluator.load_backbone_config(ntp_directory)
    with pytest.raises(FileNotFoundError, match="model.safetensors"):
        evaluator.load_ntp_checkpoint(ntp_directory, config)
    with pytest.raises(FileNotFoundError, match="model.safetensors"):
        evaluator.load_mtp_checkpoint(mtp_directory, ntp_directory, project)


def test_incomplete_ntp_checkpoint_cannot_use_random_weights(local_checkpoints):
    ntp_directory, _, _ = local_checkpoints
    weights = ntp_directory / "model.safetensors"
    state = load_file(weights)
    del state["transformer.h.0.attn.c_attn.weight"]
    save_file(state, weights)

    with pytest.raises(ValueError, match="Incompatible NTP checkpoint.*missing_keys"):
        evaluator.load_ntp_checkpoint(ntp_directory, evaluator.load_backbone_config(ntp_directory))


def test_tokenizer_equivalence_checks_token_ids(local_checkpoints):
    ntp_directory, mtp_directory, _ = local_checkpoints
    config = evaluator.load_backbone_config(ntp_directory)
    ntp_tokenizer = evaluator.load_tokenizer(ntp_directory, config)
    evaluator.verify_tokenizers(ntp_tokenizer, evaluator.load_tokenizer(mtp_directory, config))

    save_tokenizer(mtp_directory, {"<eos>": 0, "a": 2, "b": 1})
    with pytest.raises(ValueError, match="tokenizers are not equivalent"):
        evaluator.verify_tokenizers(ntp_tokenizer, evaluator.load_tokenizer(mtp_directory, config))


def test_validation_only_fingerprint_is_repeatable(local_checkpoints, monkeypatch):
    ntp_directory, _, project = local_checkpoints
    tokenizer = evaluator.load_tokenizer(ntp_directory, evaluator.load_backbone_config(ntp_directory))
    calls = []

    def load_validation(name, dataset_config, *, split, revision, streaming):
        calls.append((name, dataset_config, split, revision, streaming))
        return Dataset.from_dict({"text": ["abba", "baaaa"]})

    monkeypatch.setattr(evaluator.datasets, "load_dataset", load_validation)
    blocks, fingerprint = evaluator.prepare_validation(project, tokenizer, "test-revision")
    assert blocks[:]["input_ids"] == [[1, 2, 2, 1], [2, 1, 1, 1]]
    assert blocks[:]["labels"] == blocks[:]["input_ids"]
    assert len(fingerprint) == 64
    assert evaluator.prepare_validation(project, tokenizer, "test-revision")[1] == fingerprint
    assert calls == [("synthetic-wikitext", "synthetic-raw", "validation", "test-revision", True)] * 2


def test_both_models_cli_exports_consistent_json(local_checkpoints, monkeypatch, tmp_path):
    ntp_directory, mtp_directory, _ = local_checkpoints
    output = tmp_path / "evaluation.json"
    calls = []

    def load_validation(name, dataset_config, *, split, revision, streaming):
        assert streaming is True
        calls.append(split)
        return Dataset.from_dict({"text": ["abbaabbaabab"]})

    monkeypatch.setattr(evaluator.datasets, "load_dataset", load_validation)
    args = [
        "--ntp-checkpoint", str(ntp_directory), "--mtp-checkpoint", str(mtp_directory),
        "--config", str(mtp_directory / "shared_config.yaml"), "--output", str(output), "--device", "cpu",
    ]
    evaluator.main(args)

    payload = json.loads(output.read_text(encoding="utf-8"))
    assert calls == ["validation"]
    assert payload["schema_version"] == 1
    assert payload["dataset"]["validation_blocks"] == 3
    assert payload["evaluation"] == {"batch_size": 2, "precision": "float32", "device": "cpu"}
    assert set(payload["models"]) == {"ntp", "mtp"}
    for record in payload["models"].values():
        assert set(record) == {
            "checkpoint", "checkpoint_sha256", "validation_loss", "perplexity", "top1_accuracy", "evaluation_tokens",
        }
        assert len(record["checkpoint_sha256"]) == 64
        assert type(record["evaluation_tokens"]) is int and record["evaluation_tokens"] == 9
        assert all(type(record[key]) is float for key in ("validation_loss", "perplexity", "top1_accuracy"))

    # A failure loading the second model must preserve the previous result.
    previous_result = output.read_bytes()
    (mtp_directory / "model.pt").write_bytes(b"not a state dictionary")
    with pytest.raises(SystemExit) as failure:
        evaluator.main(args)
    assert failure.value.code == 1
    assert output.read_bytes() == previous_result


def test_single_model_cannot_write_paired_output(monkeypatch, tmp_path, capsys):
    paired_output = tmp_path / "paired.json"
    monkeypatch.setattr(evaluator, "DEFAULT_OUTPUT", paired_output)
    for output_args in ([], ["--output", str(paired_output)]):
        with pytest.raises(SystemExit) as failure:
            evaluator.main(["--model", "ntp", "--ntp-checkpoint", str(tmp_path), *output_args])
        assert failure.value.code == 2
        assert "Single-model evaluation requires" in capsys.readouterr().err
        assert not paired_output.exists()


def test_atomic_output_keeps_existing_file_and_cleans_scratch(tmp_path, monkeypatch):
    output = tmp_path / "evaluation.json"
    output.write_text('{"previous": true}', encoding="utf-8")

    def fail_replace(source, destination):
        assert json.loads(source.read_text(encoding="utf-8")) == {"metric": 1.0}
        assert destination == output
        raise OSError("replacement failed")

    monkeypatch.setattr(evaluator.os, "replace", fail_replace)
    with pytest.raises(OSError, match="replacement failed"):
        evaluator.write_metrics(output, {"metric": 1.0})
    with pytest.raises(ValueError):
        evaluator.write_metrics(output, {"metric": float("nan")})
    assert json.loads(output.read_text(encoding="utf-8")) == {"previous": True}
    assert list(tmp_path.iterdir()) == [output]
