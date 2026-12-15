"""Auxiliary loss weight schedules for Phase 2 MTP experiments."""

import math


def auxiliary_weight(
    step,
    total_steps,
    schedule,
    start_weight,
    end_weight
):
    """Return the auxiliary loss weight for an optimizer update.

    Args:
        step: Number of completed successful optimizer updates.
        total_steps: Planned number of successful optimizer updates.
        schedule: Either "constant" or "linear".
        start_weight: Auxiliary weight at the first update.
        end_weight: Auxiliary weight at the final update.

    Returns:
        Auxiliary loss weight for the current update.
    """

    if (
        not isinstance(total_steps, int)
        or isinstance(total_steps, bool)
        or total_steps < 1
    ):
        raise ValueError("total_steps must be a positive integer.")

    if (
        not isinstance(step, int)
        or isinstance(step, bool)
        or not 0 <= step < total_steps
    ):
        raise ValueError("step must be in [0, total_steps - 1].")

    if schedule not in ("constant", "linear"):
        raise ValueError(f"Unsupported schedule: {schedule}")

    for weight in (start_weight, end_weight):
        if not math.isfinite(weight) or weight < 0:
            raise ValueError(
                "Loss weights must be finite and non-negative."
            )

    if schedule == "constant":
        if start_weight != end_weight:
            raise ValueError(
                "Constant schedules require equal start and end weights."
            )

        return float(start_weight)

    if total_steps < 2:
        raise ValueError(
            "Linear schedules require at least two optimizer updates."
        )

    if step == 0:
        return float(start_weight)

    if step == total_steps - 1:
        return float(end_weight)

    progress = step / (total_steps - 1)

    return float(
        start_weight
        + (end_weight - start_weight) * progress
    )


def get_experiment_weights(
    config,
    experiment,
    step,
    total_steps
):
    """Return the two MTP loss weights for a configured experiment."""

    experiments = config["phase2"]["experiments"]

    if experiment not in experiments:
        raise ValueError(f"Unknown experiment: {experiment}")

    settings = experiments[experiment]

    if settings["model_type"] != "mtp":
        raise ValueError(
            "Auxiliary loss schedules are only supported for MTP."
        )

    weight = auxiliary_weight(
        step=step,
        total_steps=total_steps,
        schedule=settings["schedule"],
        start_weight=settings["start_weight"],
        end_weight=settings["end_weight"]
    )

    return (1.0, weight)