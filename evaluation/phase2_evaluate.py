"""Unified evaluation engine for Phase 2 experiments."""

import math

import torch
import torch.nn.functional as F

from torch.utils.data import DataLoader
from transformers import default_data_collator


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