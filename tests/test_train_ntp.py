import pytest

from training.train_ntp import resolve_training_steps


TRAIN_CONFIG = {"max_steps": 500}


def test_default_training_steps():
    assert resolve_training_steps(TRAIN_CONFIG) == 500


def test_default_pilot_steps():
    assert resolve_training_steps(
        TRAIN_CONFIG,
        pilot=True
    ) == 20


def test_explicit_max_steps():
    assert resolve_training_steps(
        TRAIN_CONFIG,
        max_steps=10
    ) == 10


def test_explicit_max_steps_overrides_pilot():
    assert resolve_training_steps(
        TRAIN_CONFIG,
        max_steps=30,
        pilot=True
    ) == 30


@pytest.mark.parametrize("max_steps", [0, -1])
def test_invalid_max_steps(max_steps):
    with pytest.raises(
        ValueError,
        match="max_steps must be positive"
    ):
        resolve_training_steps(
            TRAIN_CONFIG,
            max_steps=max_steps
        )