"""Unified evaluation engine for Phase 2 experiments."""

import math

import torch
import torch.nn.functional as F

from torch.utils.data import DataLoader
from transformers import default_data_collator

import argparse
import json

from pathlib import Path

from data.data_pipeline import load_config
from data.tokenization import prepare_dataset

from evaluation.evaluate import (
    load_backbone_config,
    load_ntp_checkpoint,
    load_mtp_checkpoint,
    load_tokenizer,
    resolve_device,
    write_metrics
)

from training.provenance import (
    collect_checkpoint_info,
    collect_dataset_info,
    collect_tokenizer_info
)

def score_head(logits, labels, mask, offset):
    """Calculate summed metrics for one prediction head."""

    if type(offset) is not int or offset < 1:
        raise ValueError(
            "Prediction offset must be a positive integer."
        )

    if (
        not isinstance(logits, torch.Tensor)
        or logits.ndim != 3
        or not logits.is_floating_point()
        or logits.shape[:2] != labels.shape
        or logits.size(-1) == 0
    ):
        raise ValueError(
            "Invalid prediction logits shape or dtype."
        )

    if offset >= labels.size(1):
        return 0.0, 0, 0

    shifted_labels = labels[:, offset:]

    valid = (
        mask[:, :-offset].bool()
        & mask[:, offset:].bool()
        & (shifted_labels != -100)
    )

    targets = shifted_labels[valid].long()

    if targets.numel() == 0:
        return 0.0, 0, 0

    if (
        (targets < 0)
        | (targets >= logits.size(-1))
    ).any():
        raise ValueError(
            "Out-of-vocabulary scored target."
        )

    scored = logits[:, :-offset, :][valid].float()

    if not torch.isfinite(scored).all():
        raise ValueError(
            "Non-finite scored logits."
        )

    loss_sum = F.cross_entropy(
        scored,
        targets,
        reduction="sum"
    ).item()

    if not math.isfinite(loss_sum):
        raise ValueError(
            "Non-finite cross-entropy."
        )

    correct = (
        scored.argmax(dim=-1) == targets
    ).sum().item()

    return loss_sum, correct, targets.numel()


def finalize_metrics(loss_sum, correct, tokens):
    """Convert accumulated totals into token-level metrics."""

    if tokens <= 0:
        raise ValueError(
            "No valid evaluation targets."
        )

    mean_loss = loss_sum / tokens

    if not math.isfinite(mean_loss):
        raise ValueError(
            "Non-finite mean evaluation loss."
        )

    try:
        perplexity = math.exp(mean_loss)

    except OverflowError as error:
        raise ValueError(
            "Evaluation perplexity overflowed."
        ) from error

    return {
        "loss": mean_loss,
        "perplexity": perplexity,
        "top1_accuracy": correct / tokens,
        "evaluation_tokens": tokens
    }


def evaluate_split(
    model,
    dataset,
    model_kind,
    batch_size,
    device
):
    """Evaluate all applicable prediction heads in FP32."""

    if model_kind not in ("ntp", "mtp"):
        raise ValueError(
            f"Unsupported model kind: {model_kind}"
        )

    if type(batch_size) is not int or batch_size < 1:
        raise ValueError(
            "Evaluation batch size must be a positive integer."
        )

    if len(dataset) == 0:
        raise ValueError(
            "Evaluation dataset is empty."
        )

    device = torch.device(device)

    model.to(
        device=device,
        dtype=torch.float32
    ).eval()

    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False,
        drop_last=False,
        collate_fn=default_data_collator
    )

    head_count = 1 if model_kind == "ntp" else 2

    totals = {
        offset: {
            "loss_sum": 0.0,
            "correct": 0,
            "tokens": 0
        }
        for offset in range(1, head_count + 1)
    }

    with (
        torch.inference_mode(),
        torch.autocast(
            device_type=device.type,
            enabled=False
        )
    ):

        for batch in loader:

            required_columns = (
                "input_ids",
                "attention_mask",
                "labels"
            )

            if not all(
                column in batch
                for column in required_columns
            ):
                raise ValueError(
                    "Evaluation batch is missing required columns."
                )

            input_ids = batch["input_ids"].to(device)
            mask = batch["attention_mask"].to(device)
            labels = batch["labels"].to(device)

            if (
                input_ids.ndim != 2
                or labels.shape != input_ids.shape
                or mask.shape != input_ids.shape
            ):
                raise ValueError(
                    "Evaluation tensors must have matching shapes."
                )

            if (
                input_ids.dtype not in (
                    torch.int32,
                    torch.int64
                )
                or labels.dtype not in (
                    torch.int32,
                    torch.int64
                )
            ):
                raise ValueError(
                    "Token IDs and labels must be integers."
                )

            if not (
                (mask == 0) | (mask == 1)
            ).all():
                raise ValueError(
                    "Attention mask must contain only 0 or 1."
                )

            # Skip batches without valid targets for any head.
            has_targets = any(
                (
                    mask[:, :-offset].bool()
                    & mask[:, offset:].bool()
                    & (labels[:, offset:] != -100)
                ).any().item()
                for offset in totals
            )

            if not has_targets:
                continue

            outputs = model(
                input_ids=input_ids,
                attention_mask=mask
            )

            if model_kind == "ntp":

                head_outputs = (
                    getattr(outputs, "logits", None),
                )

            else:

                if (
                    not isinstance(outputs, (tuple, list))
                    or len(outputs) != 2
                ):
                    raise ValueError(
                        "MTP must return exactly two heads."
                    )

                head_outputs = outputs

                if (
                    not all(
                        isinstance(head, torch.Tensor)
                        for head in head_outputs
                    )
                    or head_outputs[0].shape
                    != head_outputs[1].shape
                ):
                    raise ValueError(
                        "MTP head shapes must match."
                    )

            for offset, logits in enumerate(
                head_outputs,
                start=1
            ):

                loss_sum, correct, tokens = score_head(
                    logits=logits,
                    labels=labels,
                    mask=mask,
                    offset=offset
                )

                totals[offset]["loss_sum"] += loss_sum
                totals[offset]["correct"] += correct
                totals[offset]["tokens"] += tokens

    return {
        f"head{offset}": finalize_metrics(
            **statistics
        )
        for offset, statistics in totals.items()
    }

def evaluate_run(
    run_dir,
    ntp_checkpoint=None,
    device="auto"
):
    """Evaluate a saved Phase 2 experiment."""

    run_dir = Path(run_dir)

    config = load_config(
        run_dir / "shared_config.yaml"
    )

    with (run_dir / "provenance.json").open(
        encoding="utf-8"
    ) as file:
        provenance = json.load(file)

    experiment = provenance["experiment_name"]

    model_kind = config["phase2"]["experiments"][
        experiment
    ]["model_type"]

    if provenance["seed"] != config["seed"]:
        raise ValueError("Seed mismatch.")

    checkpoint_filename = (
        "model.safetensors"
        if model_kind == "ntp"
        else "model.pt"
    )

    checkpoint = collect_checkpoint_info(
        run_dir,
        checkpoint_filename
    )

    if checkpoint != provenance["checkpoint"]:
        raise ValueError("Checkpoint identity mismatch.")

    device = resolve_device(device)

    backbone_config = load_backbone_config(run_dir)

    saved_tokenizer = load_tokenizer(
        run_dir,
        backbone_config
    )

    dataset, tokenizer = prepare_dataset(config)

    if collect_tokenizer_info(tokenizer) != provenance["tokenizer"]:
        raise ValueError("Tokenizer fingerprint mismatch.")

    if collect_tokenizer_info(saved_tokenizer) != provenance["tokenizer"]:
        raise ValueError("Saved tokenizer fingerprint mismatch.")

    if collect_dataset_info(dataset) != provenance["dataset"]["splits"]:
        raise ValueError("Dataset fingerprint mismatch.")

    if model_kind == "ntp":

        model = load_ntp_checkpoint(
            run_dir,
            backbone_config
        )

    else:

        if ntp_checkpoint is None:
            raise ValueError(
                "MTP evaluation requires an NTP bootstrap checkpoint."
            )

        model = load_mtp_checkpoint(
            run_dir,
            ntp_checkpoint,
            config
        )

    results = {
        "schema_version": 1,
        "experiment_name": experiment,
        "seed": config["seed"],
        "run_type": provenance["run_type"],
        "checkpoint_sha256": checkpoint["checkpoint_sha256"],
        "evaluation_precision": "float32",
        "evaluation_device": str(device),
        "evaluation_batch_size": config["evaluation"]["batch_size"],
        "splits": {}
    }

    for split in config["phase2"]["evaluation_splits"]:

        print(f"Evaluating {experiment}: {split}")

        results["splits"][split] = evaluate_split(
            model=model,
            dataset=dataset[split],
            model_kind=model_kind,
            batch_size=config["evaluation"]["batch_size"],
            device=device
        )

    output_path = run_dir / "evaluation.json"

    write_metrics(
        output_path,
        results
    )

    print(json.dumps(results, indent=4))
    print("\nEvaluation saved to:", output_path)

    return results


def main():

    parser = argparse.ArgumentParser(
        description="Evaluate a Phase 2 experiment."
    )

    parser.add_argument(
        "--run_dir",
        required=True
    )

    parser.add_argument(
        "--ntp_checkpoint",
        default=None
    )

    parser.add_argument(
        "--device",
        default="auto"
    )

    args = parser.parse_args()

    evaluate_run(
        run_dir=args.run_dir,
        ntp_checkpoint=args.ntp_checkpoint,
        device=args.device
    )


if __name__ == "__main__":
    main()