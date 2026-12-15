import pytest

from data.data_pipeline import load_config
from models.mtp.schedules import (
    auxiliary_weight,
    get_experiment_weights
)


@pytest.mark.parametrize("step", [0, 100, 250, 499])
def test_constant_schedule(step):
    assert auxiliary_weight(
        step, 500, "constant", 0.5, 0.5
    ) == pytest.approx(0.5)


@pytest.mark.parametrize(
    "start,end",
    [(0.1, 0.9), (0.9, 0.1)]
)
def test_linear_endpoints(start, end):
    assert auxiliary_weight(
        0, 500, "linear", start, end
    ) == pytest.approx(start)

    assert auxiliary_weight(
        499, 500, "linear", start, end
    ) == pytest.approx(end)


def test_increasing_schedule():
    weights = [
        auxiliary_weight(i, 500, "linear", 0.1, 0.9)
        for i in range(500)
    ]

    assert all(
        a < b for a, b in zip(weights, weights[1:])
    )


def test_decreasing_schedule():
    weights = [
        auxiliary_weight(i, 500, "linear", 0.9, 0.1)
        for i in range(500)
    ]

    assert all(
        a > b for a, b in zip(weights, weights[1:])
    )


@pytest.mark.parametrize(
    "start,end",
    [(0.1, 0.9), (0.9, 0.1)]
)
def test_mean_weight_matches_standard(start, end):
    weights = [
        auxiliary_weight(i, 500, "linear", start, end)
        for i in range(500)
    ]

    assert sum(weights) / len(weights) == pytest.approx(0.5)


def test_reverse_schedule_is_exact_reversal():
    increasing = [
        auxiliary_weight(i, 500, "linear", 0.1, 0.9)
        for i in range(500)
    ]

    decreasing = [
        auxiliary_weight(i, 500, "linear", 0.9, 0.1)
        for i in range(500)
    ]

    assert decreasing == pytest.approx(increasing[::-1])


@pytest.mark.parametrize(
    "args",
    [
        (-1, 500, "linear", 0.1, 0.9),
        (500, 500, "linear", 0.1, 0.9),
        (0, 0, "linear", 0.1, 0.9),
        (0, 1, "linear", 0.1, 0.9),
        (0, 500, "unknown", 0.1, 0.9),
        (0, 500, "linear", -0.1, 0.9),
        (0, 500, "linear", 0.1, float("nan")),
        (0, 500, "linear", 0.1, float("inf")),
        (0, 500, "constant", 0.1, 0.9),
        (True, 500, "linear", 0.1, 0.9),
        (0, True, "constant", 0.5, 0.5),
        (0.5, 500, "linear", 0.1, 0.9),
    ]
)
def test_invalid_schedule_inputs(args):
    with pytest.raises(ValueError):
        auxiliary_weight(*args)


def test_single_update_constant_schedule():
    assert auxiliary_weight(
        0, 1, "constant", 0.5, 0.5
    ) == pytest.approx(0.5)


@pytest.mark.parametrize(
    "experiment,start,end",
    [
        ("standard_mtp", 0.5, 0.5),
        ("improved_mtp", 0.1, 0.9),
        ("reverse_mtp", 0.9, 0.1),
        ("constant_low_mtp", 0.1, 0.1),
    ]
)
def test_configured_experiments(experiment, start, end):
    config = load_config()

    assert get_experiment_weights(
        config, experiment, 0, 500
    ) == pytest.approx((1.0, start))

    assert get_experiment_weights(
        config, experiment, 499, 500
    ) == pytest.approx((1.0, end))


def test_unknown_experiment():
    with pytest.raises(ValueError):
        get_experiment_weights(
            load_config(), "unknown", 0, 500
        )


def test_ntp_rejects_auxiliary_schedule():
    with pytest.raises(ValueError):
        get_experiment_weights(
            load_config(), "base_ntp", 0, 500
        )