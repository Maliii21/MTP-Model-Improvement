"""Tests for Phase 2 MTP loss components and scheduled weights."""

import pytest
import torch

from data.data_pipeline import load_config
from models.mtp.loss import head_loss, mtp_loss
from models.mtp.schedules import get_experiment_weights


def make_batch():
    generator = torch.Generator().manual_seed(42)

    ids = torch.randint(
        0, 16, (2, 8), generator=generator
    )

    mask = torch.ones_like(ids)

    logits1 = torch.randn(
        2, 8, 16,
        generator=generator,
        requires_grad=True
    )

    logits2 = torch.randn(
        2, 8, 16,
        generator=generator,
        requires_grad=True
    )

    return (logits1, logits2), ids, mask


def test_default_return_is_scalar_tensor():
    outputs, ids, mask = make_batch()

    loss = mtp_loss(outputs, ids, mask)

    assert isinstance(loss, torch.Tensor)
    assert loss.ndim == 0
    assert loss.requires_grad


def test_components_match_individual_head_losses():
    outputs, ids, mask = make_batch()

    total, components = mtp_loss(
        outputs,
        ids,
        mask,
        loss_weights=(1.0, 0.3),
        return_components=True
    )

    expected1 = head_loss(outputs[0], ids, mask, 1)
    expected2 = head_loss(outputs[1], ids, mask, 2)

    torch.testing.assert_close(
        components["head1_loss"], expected1
    )

    torch.testing.assert_close(
        components["head2_loss"], expected2
    )

    torch.testing.assert_close(
        components["weighted_auxiliary_loss"],
        0.3 * expected2
    )

    torch.testing.assert_close(
        total,
        expected1 + 0.3 * expected2
    )

    torch.testing.assert_close(
        components["total_loss"], total
    )

    assert components["head1_weight"] == 1.0
    assert components["auxiliary_weight"] == 0.3


def test_logging_components_are_detached():
    outputs, ids, mask = make_batch()

    total, components = mtp_loss(
        outputs,
        ids,
        mask,
        return_components=True
    )

    assert total.requires_grad

    for key in [
        "head1_loss",
        "head2_loss",
        "weighted_auxiliary_loss",
        "total_loss"
    ]:
        assert not components[key].requires_grad
        assert components[key].grad_fn is None


def test_components_do_not_change_total_loss():
    outputs, ids, mask = make_batch()

    original = mtp_loss(outputs, ids, mask)

    updated, _ = mtp_loss(
        outputs,
        ids,
        mask,
        return_components=True
    )

    torch.testing.assert_close(original, updated)


@pytest.mark.parametrize(
    "weight", [0.1, 0.5, 0.9]
)
def test_auxiliary_gradient_scales_with_weight(weight):
    outputs, ids, mask = make_batch()

    loss2 = head_loss(outputs[1], ids, mask, 2)

    reference_gradient = torch.autograd.grad(
        loss2, outputs[1]
    )[0]

    total, _ = mtp_loss(
        outputs,
        ids,
        mask,
        loss_weights=(1.0, weight),
        return_components=True
    )

    total.backward()

    torch.testing.assert_close(
        outputs[1].grad,
        weight * reference_gradient
    )

    assert outputs[0].grad.abs().sum() > 0


@pytest.mark.parametrize(
    "weights",
    [
        (-1.0, 0.5),
        (1.0, -0.5),
        (float("nan"), 0.5),
        (1.0, float("nan")),
        (float("inf"), 0.5),
        (1.0, float("inf")),
        (1.0,),
        (1.0, 0.5, 0.2),
        (True, 0.5),
        (1.0, "0.5"),
        None
    ]
)
def test_invalid_loss_weights(weights):
    outputs, ids, mask = make_batch()

    with pytest.raises(ValueError):
        mtp_loss(
            outputs,
            ids,
            mask,
            loss_weights=weights
        )


def test_zero_auxiliary_weight():
    outputs, ids, mask = make_batch()

    total, components = mtp_loss(
        outputs,
        ids,
        mask,
        loss_weights=(1.0, 0.0),
        return_components=True
    )

    torch.testing.assert_close(
        total, components["head1_loss"]
    )

    total.backward()

    torch.testing.assert_close(
        outputs[1].grad,
        torch.zeros_like(outputs[1])
    )


def test_empty_target_loss_avoids_overflow():
    logits = torch.full(
        (1, 1, 16),
        torch.finfo(torch.float32).max,
        requires_grad=True
    )

    ids = torch.tensor([[1]])
    mask = torch.ones_like(ids)

    loss = head_loss(logits, ids, mask, 2)

    assert torch.isfinite(loss)
    assert loss.item() == 0.0

    loss.backward()

    torch.testing.assert_close(
        logits.grad,
        torch.zeros_like(logits)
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
@pytest.mark.parametrize("step", [0, 250, 499])
def test_schedule_loss_integration(experiment, step):
    config = load_config()

    weights = get_experiment_weights(
        config,
        experiment,
        step,
        500
    )

    outputs, ids, mask = make_batch()

    total, components = mtp_loss(
        outputs,
        ids,
        mask,
        loss_weights=weights,
        return_components=True
    )

    expected = (
        components["head1_loss"]
        + weights[1] * components["head2_loss"]
    )

    torch.testing.assert_close(total, expected)

    assert components["auxiliary_weight"] == weights[1]

    total.backward()

    for logits in outputs:
        assert logits.grad is not None
        assert torch.isfinite(logits.grad).all()
        assert logits.grad.abs().sum() > 0