"""Offline tests for Phase 2 evaluation metrics."""

import math

from types import SimpleNamespace

import pytest
import torch

from evaluation.phase2_evaluate import (
    score_head,
    finalize_metrics,
    evaluate_split
)


class StubModel(torch.nn.Module):

    def __init__(
        self,
        logits,
        kind="ntp",
        auxiliary_logits=None
    ):
        super().__init__()

        self.kind = kind

        self.register_buffer(
            "logits",
            torch.tensor(
                logits,
                dtype=torch.float64
            )
        )

        if auxiliary_logits is not None:

            self.register_buffer(
                "auxiliary_logits",
                torch.tensor(
                    auxiliary_logits,
                    dtype=torch.float64
                )
            )

        else:

            self.register_buffer(
                "auxiliary_logits",
                torch.zeros_like(self.logits)
            )

    def forward(self, input_ids, attention_mask):

        assert not self.training
        assert torch.is_inference_mode_enabled()
        assert not torch.is_grad_enabled()
        assert not torch.is_autocast_enabled("cpu")
        assert self.logits.dtype == torch.float32

        logits = self.logits.expand(
            input_ids.shape[0],
            -1,
            -1
        )

        if self.kind == "ntp":
            return SimpleNamespace(logits=logits)

        auxiliary = self.auxiliary_logits.expand(
            input_ids.shape[0],
            -1,
            -1
        )

        return logits, auxiliary


def row(labels, mask=None):

    return {
        "input_ids": [0] * len(labels),

        "attention_mask": (
            [1] * len(labels)
            if mask is None
            else mask
        ),

        "labels": labels
    }


def test_ntp_head1_metrics():

    logits = [
        [math.log(3), 0],
        [math.log(3), 0],
        [0, 10]
    ]

    dataset = [
        row([1, 0, 1])
    ]

    metrics = evaluate_split(
        StubModel(logits),
        dataset,
        "ntp",
        1,
        "cpu"
    )

    expected_loss = (
        math.log(4 / 3)
        + math.log(4)
    ) / 2

    assert set(metrics) == {"head1"}

    assert metrics["head1"] == pytest.approx({
        "loss": expected_loss,
        "perplexity": math.exp(expected_loss),
        "top1_accuracy": 0.5,
        "evaluation_tokens": 2
    })


def test_mtp_head1_matches_ntp():

    logits = [
        [math.log(3), 0],
        [math.log(3), 0],
        [0, 10]
    ]

    dataset = [
        row([1, 0, 1])
    ]

    ntp = evaluate_split(
        StubModel(logits),
        dataset,
        "ntp",
        1,
        "cpu"
    )

    mtp = evaluate_split(
        StubModel(logits, kind="mtp"),
        dataset,
        "mtp",
        1,
        "cpu"
    )

    assert mtp["head1"] == ntp["head1"]

    assert set(mtp) == {
        "head1",
        "head2"
    }


def test_mtp_head2_offset_and_metrics():

    primary = [[0, 0]] * 4

    auxiliary = [
        [math.log(3), 0],
        [0, math.log(3)],
        [0, 100],
        [100, 0]
    ]

    dataset = [
        row([1, 0, 0, 1])
    ]

    model = StubModel(
        primary,
        kind="mtp",
        auxiliary_logits=auxiliary
    )

    metrics = evaluate_split(
        model,
        dataset,
        "mtp",
        1,
        "cpu"
    )

    assert metrics["head1"]["evaluation_tokens"] == 3

    assert metrics["head2"] == pytest.approx({
        "loss": math.log(4 / 3),
        "perplexity": 4 / 3,
        "top1_accuracy": 1.0,
        "evaluation_tokens": 2
    })


@pytest.mark.parametrize(
    "offset,expected_tokens",
    [
        (1, 127),
        (2, 126)
    ]
)
def test_full_block_token_counts(
    offset,
    expected_tokens
):

    logits = torch.zeros(1, 128, 2)

    labels = torch.zeros(
        1, 128,
        dtype=torch.long
    )

    mask = torch.ones_like(labels)

    loss_sum, correct, tokens = score_head(
        logits,
        labels,
        mask,
        offset
    )

    assert tokens == expected_tokens

    assert correct == expected_tokens

    assert loss_sum == pytest.approx(
        expected_tokens * math.log(2)
    )


def test_head2_masking_and_ignored_labels():

    labels = torch.tensor([
        [0, 1, 0, -100, 1, 99]
    ])

    mask = torch.tensor([
        [1, 1, 1, 1, 0, 1]
    ])

    logits = torch.full(
        (1, 6, 2),
        float("nan")
    )

    logits[0, 0] = torch.tensor([
        math.log(3), 0
    ])

    logits[0, 3] = torch.tensor([
        0, 0
    ])

    # Exclude the last target using the target mask.
    mask[0, 5] = 0

    loss_sum, correct, tokens = score_head(
        logits,
        labels,
        mask,
        offset=2
    )

    assert tokens == 1

    assert correct == 1

    assert loss_sum == pytest.approx(
        math.log(4 / 3)
    )


def test_global_token_weighted_metrics():

    logits = [
        [math.log(3), 0]
    ] * 4

    dataset = [
        row([0, 1, 1, 1]),
        row([0, -100, -100, -100]),
        row([0, 0, 0, 0], [0, 0, 0, 0]),
        row([0, 0, 0, 0], [0, 0, 0, 0]),
        row([1, 0, -100, -100])
    ]

    metrics = evaluate_split(
        StubModel(logits),
        dataset,
        "ntp",
        2,
        "cpu"
    )

    expected_loss = (
        3 * math.log(4)
        + math.log(4 / 3)
    ) / 4

    assert metrics["head1"] == pytest.approx({
        "loss": expected_loss,
        "perplexity": math.exp(expected_loss),
        "top1_accuracy": 0.25,
        "evaluation_tokens": 4
    })


@pytest.mark.parametrize(
    "batch_size",
    [1, 2, 3]
)
def test_batch_size_independence(batch_size):

    logits = [
        [math.log(3), 0]
    ] * 4

    dataset = [
        row([0, 0, 1, 0]),
        row([0, 1, 1, 0]),
        row([0, 1, 0, 1])
    ]

    reference = evaluate_split(
        StubModel(logits, kind="mtp"),
        dataset,
        "mtp",
        1,
        "cpu"
    )

    actual = evaluate_split(
        StubModel(logits, kind="mtp"),
        dataset,
        "mtp",
        batch_size,
        "cpu"
    )

    for head in reference:

        assert actual[head] == pytest.approx(
            reference[head],
            rel=1e-6
        )


@pytest.mark.parametrize(
    "dataset,message",
    [
        (
            [],
            "dataset is empty"
        ),
        (
            [row([0, -100])],
            "No valid evaluation targets"
        ),
        (
            [row([0, 1], [1])],
            "matching shapes"
        ),
        (
            [row([0, 1], [1, 2])],
            "only 0 or 1"
        ),
        (
            [row([0, 3])],
            "Out-of-vocabulary"
        )
    ]
)
def test_invalid_evaluation_data(
    dataset,
    message
):

    model = StubModel([
        [0, 0],
        [0, 0]
    ])

    with pytest.raises(
        ValueError,
        match=message
    ):

        evaluate_split(
            model,
            dataset,
            "ntp",
            1,
            "cpu"
        )


def test_nonfinite_auxiliary_logits_are_rejected():

    model = StubModel(
        [[0, 0]] * 3,
        kind="mtp",
        auxiliary_logits=[
            [float("nan"), 0],
            [0, 0],
            [0, 0]
        ]
    )

    with pytest.raises(
        ValueError,
        match="Non-finite scored logits"
    ):

        evaluate_split(
            model,
            [row([0, 1, 0])],
            "mtp",
            1,
            "cpu"
        )


def test_mtp_without_head2_targets_is_rejected():

    model = StubModel(
        [[0, 0]] * 2,
        kind="mtp"
    )

    with pytest.raises(
        ValueError,
        match="No valid evaluation targets"
    ):

        evaluate_split(
            model,
            [row([0, 1])],
            "mtp",
            1,
            "cpu"
        )


@pytest.mark.parametrize(
    "offset",
    [0, -1, True, 1.5]
)
def test_invalid_prediction_offset(offset):

    logits = torch.zeros(1, 3, 2)

    labels = torch.zeros(
        1, 3,
        dtype=torch.long
    )

    mask = torch.ones_like(labels)

    with pytest.raises(
        ValueError,
        match="positive integer"
    ):

        score_head(
            logits,
            labels,
            mask,
            offset
        )


def test_empty_head_returns_zero_totals():

    logits = torch.zeros(1, 2, 2)

    labels = torch.zeros(
        1, 2,
        dtype=torch.long
    )

    mask = torch.ones_like(labels)

    assert score_head(
        logits,
        labels,
        mask,
        offset=2
    ) == (0.0, 0, 0)


def test_perplexity_overflow_is_rejected():

    with pytest.raises(
        ValueError,
        match="perplexity overflowed"
    ):

        finalize_metrics(
            loss_sum=1000.0,
            correct=0,
            tokens=1
        )