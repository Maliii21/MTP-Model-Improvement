
"""Shifting, masking, and weighted loss for standard and scheduled MTP."""

import math

import torch
import torch.nn.functional as F


def shifted(logits, ids, mask, k):
    """Align predictions with targets k positions ahead.

    For k = 1:
        logits[:, t] predicts ids[:, t + 1]

    For k = 2:
        logits[:, t] predicts ids[:, t + 2]

    Args:
        logits: [B, T, V]
        ids:    [B, T]
        mask:   [B, T]
        k:      Positive prediction offset.

    Returns:
        predictions: [N, V]
        targets:     [N]
    """

    if isinstance(k, bool) or not isinstance(k, int) or k < 1:
        raise ValueError("k must be a positive integer.")

    if logits.ndim != 3:
        raise ValueError("logits must have shape [B, T, V].")

    if ids.ndim != 2 or mask.ndim != 2:
        raise ValueError("ids and mask must have shape [B, T].")

    if ids.shape != mask.shape:
        raise ValueError("ids and mask must have identical shapes.")

    if logits.shape[:2] != ids.shape:
        raise ValueError(
            "Batch and sequence dimensions must match."
        )

    batch_size, seq_len = ids.shape
    vocab_size = logits.size(-1)

    # No valid prediction exists if k >= sequence length.
    if k >= seq_len:
        return (
            logits.new_empty((0, vocab_size)),
            ids.new_empty((0,), dtype=torch.long)
        )

    # A prediction is valid only if both its input position
    # and its target position are valid.
    valid_mask = (
        mask[:, :-k].bool()
        & mask[:, k:].bool()
    )

    # Position t predicts the token at position t + k.
    predictions = logits[:, :-k, :][valid_mask]

    targets = ids[:, k:][valid_mask].long()

    return predictions, targets


def head_loss(logits, ids, mask, k):
    """Calculate cross-entropy loss for one prediction head."""

    predictions, targets = shifted(
        logits=logits,
        ids=ids,
        mask=mask,
        k=k
    )

    # Return a differentiable zero if no valid targets exist.
    if targets.numel() == 0:
        if not torch.isfinite(logits).all():
            raise ValueError(
                "Logits contain NaN or infinity; cannot compute "
                "an empty-target loss."
            )
        return logits.reshape(-1)[:0].float().sum()

    return F.cross_entropy(
        predictions.float(),
        targets
    )


def mtp_loss(
    outputs,
    ids,
    mask,
    loss_weights=(1.0, 0.5),
    return_components=False
):
    """Calculate the weighted two-head MTP loss.

    L_MTP = weight_1 * L_1 + weight_2 * L_2

    By default, return the total loss tensor.

    When return_components=True, return the total loss
    and detached per-head loss components for logging.
    """

    if not isinstance(outputs, (tuple, list)) or len(outputs) != 2:
        raise ValueError(
            "outputs must contain exactly (logits1, logits2)."
        )

    if (
        not isinstance(loss_weights, (tuple, list))
        or len(loss_weights) != 2
    ):
        raise ValueError(
            "loss_weights must contain exactly two values."
        )

    for weight in loss_weights:
        if (
            isinstance(weight, bool)
            or not isinstance(weight, (int, float))
            or not math.isfinite(weight)
            or weight < 0
        ):
            raise ValueError(
                "Loss weights must be finite and non-negative numbers."
            )

    weight1, weight2 = loss_weights

    logits1, logits2 = outputs

    if logits1.shape != logits2.shape:
        raise ValueError(
            "Both prediction heads must have identical output shapes."
        )

    # Head 1 predicts one token ahead.
    loss1 = head_loss(
        logits=logits1,
        ids=ids,
        mask=mask,
        k=1
    )

    # Head 2 predicts two tokens ahead.
    loss2 = head_loss(
        logits=logits2,
        ids=ids,
        mask=mask,
        k=2
    )

    weighted_auxiliary_loss = weight2 * loss2

    total_loss = (
        weight1 * loss1
        + weighted_auxiliary_loss
    )

    if return_components:
        components = {
            "head1_loss": loss1.detach(),
            "head2_loss": loss2.detach(),
            "head1_weight": float(weight1),
            "auxiliary_weight": float(weight2),
            "weighted_auxiliary_loss": (
                weighted_auxiliary_loss.detach()
            ),
            "total_loss": total_loss.detach()
        }

        return total_loss, components

    return total_loss
