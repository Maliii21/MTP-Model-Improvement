
"""Evaluate trained NTP and MTP checkpoints on the shared validation split."""

import argparse
import hashlib
import json
import math
import os
import pickle
import platform
import tempfile
from pathlib import Path

import datasets
import torch
import torch.nn.functional as F
import transformers
import yaml
from safetensors import SafetensorError, safe_open
from torch.utils.data import DataLoader
from transformers import (
    AutoConfig, AutoModelForCausalLM, AutoTokenizer, GPT2Config, default_data_collator,
)

from data.data_pipeline import CONFIG_PATH, PROJECT_ROOT, load_config
from data.tokenization import tokenize_dataset
from models.mtp.mtp_model import MTPModel


DEFAULT_OUTPUT = PROJECT_ROOT / "results" / "evaluation_metrics.json"
VALIDATION_SPLIT = "validation"
TIED_WEIGHT_KEYS = ("transformer.wte.weight", "lm_head.weight")


def checkpoint_file(directory, name):
    path = Path(directory) / name
    if not path.is_file():
        raise FileNotFoundError(f"Required checkpoint file is missing: {path}")
    return path


def load_backbone_config(directory):
    checkpoint_file(directory, "config.json")
    config = AutoConfig.from_pretrained(directory, local_files_only=True, trust_remote_code=False)
    if not isinstance(config, GPT2Config) or not config.tie_word_embeddings:
        raise ValueError(f"Expected a GPT-2 checkpoint with tied word embeddings: {directory}")
    return config


def backbone_settings(config):
    settings = config.to_dict()
    for field in ("_name_or_path", "transformers_version", "dtype"):
        settings.pop(field, None)
    return settings


def verify_tied_entries(first, second):
    if first.dtype != second.dtype or not torch.equal(first, second):
        raise ValueError("Checkpoint contains inconsistent tied embedding and output weights.")


def verify_loaded_backbone(model, config):
    embeddings = model.get_input_embeddings().weight
    projection = model.get_output_embeddings().weight
    if embeddings is not projection or embeddings.shape != (config.vocab_size, config.n_embd):
        raise ValueError("Loaded GPT-2 model has incompatible tied embeddings or vocabulary.")


def load_ntp_checkpoint(directory, config):
    weights = checkpoint_file(directory, "model.safetensors")
    try:
        with safe_open(weights, framework="pt", device="cpu") as archive:
            saved_tied_keys = [key for key in TIED_WEIGHT_KEYS if key in archive.keys()]
            if not saved_tied_keys:
                raise ValueError("NTP checkpoint is missing its tied embedding and output weight.")
            if len(saved_tied_keys) == 2:
                verify_tied_entries(*(archive.get_tensor(key) for key in saved_tied_keys))
    except SafetensorError as error:
        raise ValueError(f"Could not read NTP checkpoint {weights}: {error}") from error

    model, loading_info = AutoModelForCausalLM.from_pretrained(
        directory, config=config, local_files_only=True, trust_remote_code=False,
        use_safetensors=True, output_loading_info=True, dtype=torch.float32,
    )
    issues = {
        key: loading_info[key]
        for key in ("missing_keys", "unexpected_keys", "mismatched_keys", "error_msgs", "conversion_errors")
        if loading_info.get(key)
    }
    if issues:
        raise ValueError(f"Incompatible NTP checkpoint {directory}: {issues}")
    verify_loaded_backbone(model, config)
    return model


def load_mtp_checkpoint(directory, bootstrap_directory, project_config):
    weights = checkpoint_file(directory, "model.pt")
    saved_project = load_config(checkpoint_file(directory, "shared_config.yaml"))
    if not isinstance(saved_project, dict):
        raise ValueError("MTP shared_config.yaml must contain a configuration mapping.")
    for key in ("model_name", "dataset_name", "dataset_config", "seed", "max_seq_length", "mtp"):
        if saved_project.get(key) != project_config[key]:
            raise ValueError(f"MTP checkpoint project config differs for {key!r}.")
    if project_config["mtp"]["num_heads"] != 2:
        raise ValueError("The Standard MTP checkpoint requires exactly two heads.")

    mtp_config = load_backbone_config(directory)
    bootstrap_config = load_backbone_config(bootstrap_directory)
    if backbone_settings(mtp_config) != backbone_settings(bootstrap_config):
        raise ValueError("NTP and MTP backbone configurations differ.")
    checkpoint_file(bootstrap_directory, "model.safetensors")

    try:
        state = torch.load(weights, map_location="cpu", weights_only=True)
    except (OSError, RuntimeError, ValueError, pickle.UnpicklingError, EOFError) as error:
        raise ValueError(f"Could not read MTP checkpoint {weights}: {error}") from error
    if not isinstance(state, dict) or not all(isinstance(value, torch.Tensor) for value in state.values()):
        raise ValueError(f"MTP checkpoint must be a tensor state dictionary: {weights}")
    embedding_key, projection_key = (f"base.{key}" for key in TIED_WEIGHT_KEYS)
    if embedding_key not in state or projection_key not in state:
        raise ValueError("MTP checkpoint is missing tied embedding or output weights.")
    verify_tied_entries(state[embedding_key], state[projection_key])

    # The existing constructor accepts a project config and initializes GPT-2
    # from model_name. Use the local directory, then replace every weight.
    bootstrap = {
    **project_config,
    "model_name": str(Path(bootstrap_directory).resolve()),
    "model_revision": None
    }
    model = MTPModel(bootstrap)
    try:
        model.load_state_dict(state, strict=True)
    except RuntimeError as error:
        raise ValueError(f"Incompatible MTP checkpoint {weights}: {error}") from error
    verify_loaded_backbone(model.base, mtp_config)
    if model.head2.weight.shape != (mtp_config.vocab_size, mtp_config.n_embd):
        raise ValueError("MTP auxiliary projection is incompatible with its backbone.")
    model.eval()
    with torch.inference_mode():
        sample = torch.tensor([[mtp_config.eos_token_id]], dtype=torch.long)
        outputs = model(sample, attention_mask=torch.ones_like(sample))
        expected_shape = (1, 1, mtp_config.vocab_size)
        if any(output.shape != expected_shape or not torch.isfinite(output).all() for output in outputs):
            raise ValueError("MTP checkpoint failed its two-head forward verification.")
    return model


def load_tokenizer(directory, config):
    for name in ("tokenizer.json", "tokenizer_config.json"):
        checkpoint_file(directory, name)
    tokenizer = AutoTokenizer.from_pretrained(
        directory, local_files_only=True, trust_remote_code=False, use_fast=True,
    )
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    if not tokenizer.is_fast or len(tokenizer) != config.vocab_size:
        raise ValueError(f"Tokenizer vocabulary is incompatible with the checkpoint: {directory}")
    if (tokenizer.eos_token_id, tokenizer.pad_token_id) != (config.eos_token_id, config.pad_token_id):
        raise ValueError(f"Tokenizer special token IDs differ from the checkpoint config: {directory}")
    return tokenizer


def tokenizer_signature(tokenizer):
    return {
        "backend": json.loads(tokenizer.backend_tokenizer.to_str()),
        "special_tokens": tokenizer.special_tokens_map,
        "special_ids": tokenizer.all_special_ids,
    }


def verify_tokenizers(first, second):
    if tokenizer_signature(first) != tokenizer_signature(second):
        raise ValueError("NTP and MTP tokenizers are not equivalent.")


def prepare_validation(config, tokenizer, revision=None):
    if config["evaluation"]["split"] != VALIDATION_SPLIT:
        raise ValueError("Unified evaluation requires the validation split.")
    stream = datasets.load_dataset(
        config["dataset_name"], config["dataset_config"],
        split=VALIDATION_SPLIT, revision=revision, streaming=True,
    )
    raw = datasets.Dataset.from_dict({"text": [row["text"] for row in stream]})
    if len(raw) == 0:
        raise ValueError("Validation dataset is empty.")
    blocks = tokenize_dataset({VALIDATION_SPLIT: raw}, tokenizer, config)[VALIDATION_SPLIT]
    if len(blocks) == 0:
        raise ValueError("Validation dataset contains no complete token blocks.")
    fingerprint = hashlib.sha256()
    for row in blocks:
        block = [row[key] for key in ("input_ids", "attention_mask", "labels")]
        fingerprint.update(json.dumps(block, separators=(",", ":")).encode("utf-8") + b"\n")
    return blocks, fingerprint.hexdigest()


def primary_logits(outputs, model_kind):
    if model_kind == "ntp":
        return getattr(outputs, "logits", None)
    if not isinstance(outputs, (tuple, list)) or len(outputs) != 2:
        raise ValueError("MTP must return two prediction-head outputs.")
    return outputs[0]


def evaluate(model, validation, model_kind, batch_size, device):
    """Calculate +1 metrics over all valid tokens in a validation dataset."""
    if model_kind not in ("ntp", "mtp"):
        raise ValueError(f"Unsupported model kind: {model_kind}")
    if type(batch_size) is not int or batch_size < 1:
        raise ValueError("Evaluation batch size must be a positive integer.")
    if len(validation) == 0:
        raise ValueError("Validation dataset is empty.")

    device = torch.device(device)
    model.to(device=device, dtype=torch.float32).eval()
    loader = DataLoader(validation, batch_size=batch_size, shuffle=False, collate_fn=default_data_collator)
    total_loss = 0.0
    total_correct = 0
    total_tokens = 0

    with torch.inference_mode(), torch.autocast(device_type=device.type, enabled=False):
        for index, batch in enumerate(loader, start=1):
            columns = ("input_ids", "attention_mask", "labels")
            if not all(name in batch for name in columns):
                raise ValueError(f"Validation batch {index} requires input_ids, attention_mask, and labels.")
            input_ids, mask, labels = (batch[name].to(device) for name in columns)
            if input_ids.ndim != 2 or mask.shape != input_ids.shape or labels.shape != input_ids.shape:
                raise ValueError(f"Validation batch {index} tensors must have matching [batch, sequence] shapes.")
            if input_ids.dtype not in (torch.int32, torch.int64) or labels.dtype not in (torch.int32, torch.int64):
                raise ValueError(f"Validation batch {index} token IDs and labels must be integers.")
            if not ((mask == 0) | (mask == 1)).all():
                raise ValueError(f"Validation batch {index} attention mask must contain only 0 or 1.")

            shifted_labels = labels[:, 1:]
            valid = mask[:, :-1].bool() & mask[:, 1:].bool() & (shifted_labels != -100)
            targets = shifted_labels[valid].long()
            if targets.numel() == 0:
                continue

            outputs = model(input_ids=input_ids, attention_mask=mask)
            logits = primary_logits(outputs, model_kind)
            if (not isinstance(logits, torch.Tensor) or logits.ndim != 3 or not logits.is_floating_point()
                    or logits.shape[:2] != input_ids.shape or logits.size(-1) == 0):
                raise ValueError(f"Validation batch {index} requires primary logits of shape [batch, sequence, vocab].")
            if ((targets < 0) | (targets >= logits.size(-1))).any():
                raise ValueError(f"Validation batch {index} contains an out-of-vocabulary scored target.")

            scored = logits[:, :-1, :][valid].float()
            if not torch.isfinite(scored).all():
                raise ValueError(f"Validation batch {index} contains non-finite scored logits.")
            loss = F.cross_entropy(scored, targets, reduction="sum").item()
            if not math.isfinite(loss):
                raise ValueError(f"Validation batch {index} has non-finite cross-entropy.")
            total_loss += loss
            total_correct += (scored.argmax(dim=-1) == targets).sum().item()
            total_tokens += targets.numel()

    if total_tokens == 0:
        raise ValueError("Validation dataset contains no valid next-token targets.")
    mean_loss = total_loss / total_tokens
    if not math.isfinite(mean_loss):
        raise ValueError("Mean validation loss is non-finite.")
    try:
        perplexity = math.exp(mean_loss)
    except OverflowError as error:
        raise ValueError("Validation perplexity overflowed.") from error
    return {
        "validation_loss": mean_loss,
        "perplexity": perplexity,
        "top1_accuracy": total_correct / total_tokens,
        "evaluation_tokens": total_tokens,
    }


def resolve_device(requested):
    if requested == "auto":
        requested = "cuda" if torch.cuda.is_available() else "cpu"
    device = torch.device(requested)
    if device.type not in ("cpu", "cuda"):
        raise ValueError("Evaluation supports CPU and CUDA devices.")
    if device.type == "cuda":
        index = device.index if device.index is not None else 0
        if not torch.cuda.is_available() or index >= torch.cuda.device_count():
            raise ValueError(f"Requested CUDA device is unavailable: {device}")
    return device


def checkpoint_identity(directory, filename):
    path = directory / filename
    with path.open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    return {"checkpoint": str(path), "checkpoint_sha256": digest}


def evaluate_checkpoints(args):
    config = load_config(args.config)
    if not isinstance(config, dict) or not isinstance(config.get("evaluation"), dict):
        raise ValueError("The shared YAML must contain an evaluation configuration mapping.")
    batch_size = config["evaluation"]["batch_size"]
    if type(batch_size) is not int or batch_size < 1:
        raise ValueError("Evaluation batch size must be a positive integer.")
    device = resolve_device(args.device)
    ntp_directory = args.ntp_checkpoint.resolve()
    ntp_config = load_backbone_config(ntp_directory)
    sequence_length = config["max_seq_length"]
    if type(sequence_length) is not int or not 2 <= sequence_length <= ntp_config.n_positions:
        raise ValueError("Validation sequence length must be at least two and fit the checkpoint context.")
    tokenizer = load_tokenizer(ntp_directory, ntp_config)
    tokenizer_data = json.dumps(tokenizer_signature(tokenizer), sort_keys=True).encode("utf-8")
    mtp_directory = None
    if args.model in ("mtp", "both"):
        mtp_directory = args.mtp_checkpoint.resolve()
        mtp_config = load_backbone_config(mtp_directory)
        verify_tokenizers(tokenizer, load_tokenizer(mtp_directory, mtp_config))
        checkpoint_file(mtp_directory, "model.pt")
        checkpoint_file(mtp_directory, "shared_config.yaml")
    # Verify the bootstrap artifact even when only the MTP metrics are requested.
    ntp = load_ntp_checkpoint(ntp_directory, ntp_config)
    validation, fingerprint = prepare_validation(config, tokenizer, args.dataset_revision)
    metrics = {}
    if args.model in ("ntp", "both"):
        metrics["ntp"] = {
            **checkpoint_identity(ntp_directory, "model.safetensors"),
            **evaluate(ntp, validation, "ntp", batch_size, device),
        }
    del ntp
    if mtp_directory is not None:
        mtp = load_mtp_checkpoint(mtp_directory, ntp_directory, config)
        metrics["mtp"] = {
            **checkpoint_identity(mtp_directory, "model.pt"),
            **evaluate(mtp, validation, "mtp", batch_size, device),
        }

    return {
        "schema_version": 1,
        "dataset": {
            "name": config["dataset_name"], "configuration": config["dataset_config"],
            "revision": args.dataset_revision, "split": VALIDATION_SPLIT,
            "sequence_length": sequence_length, "validation_blocks": len(validation),
            "blocks_sha256": fingerprint,
        },
        "tokenizer": {
            "source": str(ntp_directory), "vocabulary_size": len(tokenizer),
            "sha256": hashlib.sha256(tokenizer_data).hexdigest(),
        },
        "evaluation": {"batch_size": batch_size, "precision": "float32", "device": str(device)},
        "environment": {
            "python": platform.python_version(), "torch": torch.__version__,
            "transformers": transformers.__version__, "datasets": datasets.__version__,
            "cuda": torch.version.cuda, "gpu": torch.cuda.get_device_name(device) if device.type == "cuda" else None,
        },
        "models": metrics,
    }


def write_metrics(path, payload):
    contents = json.dumps(payload, indent=2, allow_nan=False) + "\n"
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", newline="\n", dir=path.parent,
                                         prefix=f".{path.name}.", suffix=".tmp", delete=False) as stream:
            temporary = Path(stream.name)
            stream.write(contents)
        os.replace(temporary, path)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=("both", "ntp", "mtp"), default="both")
    parser.add_argument("--ntp-checkpoint", type=Path, required=True, help="Local Base NTP directory.")
    parser.add_argument("--mtp-checkpoint", type=Path, help="Local Standard MTP directory.")
    parser.add_argument("--config", type=Path, default=CONFIG_PATH, help="Shared project YAML.")
    parser.add_argument("--device", default="auto", help="auto, cpu, cuda, or a CUDA device such as cuda:0.")
    parser.add_argument("--dataset-revision", help="WikiText dataset revision to load.")
    parser.add_argument("--output", type=Path, help="JSON output path. Required for single-model runs.")
    args = parser.parse_args(argv)
    if args.model in ("both", "mtp") and args.mtp_checkpoint is None:
        parser.error("--mtp-checkpoint is required for MTP evaluation.")
    if args.model != "both" and (args.output is None or args.output.resolve() == DEFAULT_OUTPUT.resolve()):
        parser.error("Single-model evaluation requires an explicit --output other than the paired results file.")
    output = args.output or DEFAULT_OUTPUT
    try:
        metrics = evaluate_checkpoints(args)
        write_metrics(output, metrics)
    except (OSError, RuntimeError, ValueError, KeyError, yaml.YAMLError) as error:
        parser.exit(1, f"Evaluation failed: {error}\n")
    print(f"Wrote evaluation metrics to {output}")


if __name__ == "__main__":
    main()
