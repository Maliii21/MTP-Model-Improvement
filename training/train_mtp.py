"""Train and validate the standard two-head MTP model.

Run from the repository root:

    python -m training.train_mtp --pilot

    python -m training.train_mtp

    python -m training.train_mtp --output_dir checkpoints/standard_mtp
"""

import argparse
import json
import math
import time

from pathlib import Path

import torch
import torch.nn.functional as F
import yaml

from torch.utils.data import DataLoader
from transformers import default_data_collator

from data.data_pipeline import load_config, set_seed
from data.tokenization import prepare_dataset

from models.mtp.schedules import get_experiment_weights
from models.base_ntp import count_parameters
from models.mtp.loss import mtp_loss
from models.mtp.mtp_model import MTPModel

from training.provenance import (
    collect_run_provenance,
    save_run_provenance
)

# ============================================================
# 1. Evaluation
# ============================================================

def evaluate(model, dataset, batch_size, device):
    """Evaluate MTP using Head 1 only.

    This follows the same next-token evaluation procedure
    used by the Base NTP implementation.
    """

    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False,
        drop_last=False,
        collate_fn=default_data_collator
    )

    model.eval()

    total_loss = 0.0
    total_tokens = 0
    total_correct = 0

    with torch.no_grad():

        for batch in loader:

            input_ids = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            labels = batch["labels"].to(device)

            # Get predictions from both heads.
            logits1, _ = model(
                input_ids=input_ids,
                attention_mask=attention_mask
            )

            # Evaluation uses Head 1 only.
            logits = logits1[:, :-1, :]
            targets = labels[:, 1:].clone()

            # Ignore padding or invalid target positions.
            valid = (
                (targets != -100)
                & attention_mask[:, 1:].bool()
                & attention_mask[:, :-1].bool()
            )

            targets = targets.masked_fill(
                ~valid,
                -100
            )

            loss_sum = F.cross_entropy(
                logits.float().reshape(
                    -1,
                    logits.size(-1)
                ),
                targets.reshape(-1),
                ignore_index=-100,
                reduction="sum"
            )

            predictions = logits.argmax(dim=-1)

            total_loss += loss_sum.item()
            total_tokens += valid.sum().item()

            total_correct += (
                (predictions == targets) & valid
            ).sum().item()

    if total_tokens == 0:
        raise RuntimeError(
            "No valid evaluation tokens."
        )

    average_loss = total_loss / total_tokens

    return {
        "validation_loss": average_loss,
        "perplexity": math.exp(average_loss),
        "top1_accuracy": total_correct / total_tokens,
        "evaluation_tokens": total_tokens
    }


# ============================================================
# 2. Checkpoint Verification
# ============================================================

def verify_checkpoint(model, checkpoint_path, dataset, device):
    """Reload the saved checkpoint and verify its outputs."""

    print("\nVerifying saved checkpoint...")

    # Load the saved weights into the model.
    state_dict = torch.load(
        checkpoint_path,
        map_location=device
    )

    # Strict loading detects missing or unexpected parameters.
    model.load_state_dict(
        state_dict,
        strict=True
    )

    model.eval()

    # Use one validation sequence for a forward-pass check.
    sample = dataset[0]

    input_ids = torch.tensor(
        [sample["input_ids"]],
        dtype=torch.long,
        device=device
    )

    attention_mask = torch.tensor(
        [sample["attention_mask"]],
        dtype=torch.long,
        device=device
    )

    with torch.no_grad():

        logits1, logits2 = model(
            input_ids=input_ids,
            attention_mask=attention_mask
        )

    # Check the output shapes.
    expected_shape = (
        input_ids.size(0),
        input_ids.size(1),
        model.base.config.vocab_size
    )

    if tuple(logits1.shape) != expected_shape:
        raise RuntimeError(
            "Checkpoint verification failed: invalid Head 1 shape."
        )

    if tuple(logits2.shape) != expected_shape:
        raise RuntimeError(
            "Checkpoint verification failed: invalid Head 2 shape."
        )

    # Check that both heads produce finite values.
    if not torch.isfinite(logits1).all():
        raise RuntimeError(
            "Checkpoint verification failed: non-finite Head 1 output."
        )

    if not torch.isfinite(logits2).all():
        raise RuntimeError(
            "Checkpoint verification failed: non-finite Head 2 output."
        )

    print("Checkpoint loaded successfully.")
    print("Strict state_dict verification: PASSED")
    print("Head 1 output verification: PASSED")
    print("Head 2 output verification: PASSED")

    return True


# ============================================================
# 3. Training
# ============================================================

def train(
    max_steps=None,
    output_dir=None,
    pilot=False,
    experiment="standard_mtp",
    seed=None
):

    # --------------------------------------------------------
    # Configuration and reproducibility
    # --------------------------------------------------------

    config = load_config()
    if seed is not None:
        config["seed"] = seed

    experiments = config["phase2"]["experiments"]

    if experiment not in experiments:
        raise ValueError(f"Unknown experiment: {experiment}")

    experiment_config = experiments[experiment]

    if experiment_config["model_type"] != "mtp":
        raise ValueError("This trainer supports MTP experiments only.")

    set_seed(config["seed"])

    train_config = config["training"]
    evaluation_config = config["evaluation"]

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    use_fp16 = (
        bool(train_config["fp16"])
        and device.type == "cuda"
    )

    # Pilot defaults to 20 updates.
    # An explicitly supplied max_steps overrides this default.
    if max_steps is not None:
        steps = max_steps
    elif pilot:
        steps = 20
    else:
        steps = train_config["max_steps"]

    if steps <= 0:
        raise ValueError(
            "max_steps must be a positive integer."
        )

    accumulation_steps = (
        train_config["gradient_accumulation_steps"]
    )

    if accumulation_steps <= 0:
        raise ValueError(
            "gradient_accumulation_steps must be positive."
        )

    initial_weights = get_experiment_weights(
        config, experiment, 0, steps
    )

    final_weights = get_experiment_weights(
        config, experiment, steps - 1, steps
    )

    run_type = "pilot" if pilot else "final"

    if output_dir is None:
        output_dir = (
            Path(config["phase2"]["output_root"])
            / experiment
            / f"seed_{config['seed']}"
            / run_type
        )

    save_dir = Path(output_dir)

    if save_dir.exists() and any(save_dir.iterdir()):
        raise FileExistsError(
            f"Run directory is not empty: {save_dir}"
        )

    save_dir.mkdir(parents=True, exist_ok=True)
    # --------------------------------------------------------
    # Dataset and tokenizer
    # --------------------------------------------------------

    dataset, tokenizer = prepare_dataset(config)

    provenance = collect_run_provenance(
        config=config,
        dataset=dataset,
        tokenizer=tokenizer,
        device=device,
        experiment=experiment,
        pilot=pilot
    )

    train_dataset = dataset["train"]

    val_dataset = dataset[
        evaluation_config["split"]
    ]

    # --------------------------------------------------------
    # Training DataLoader
    # --------------------------------------------------------

    generator = torch.Generator()

    generator.manual_seed(
        config["seed"]
    )

    train_loader = DataLoader(
        train_dataset,
        batch_size=train_config["batch_size"],
        shuffle=True,
        drop_last=True,
        generator=generator,
        collate_fn=default_data_collator
    )

    if len(train_loader) == 0:
        raise RuntimeError(
            "Training dataset is too small."
        )

    # --------------------------------------------------------
    # Model initialization
    # --------------------------------------------------------

    # Always start from the original pretrained DistilGPT2.
    model = MTPModel(config).to(device)

    # --------------------------------------------------------
    # Optimizer
    # --------------------------------------------------------

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=train_config["learning_rate"],
        weight_decay=train_config["weight_decay"]
    )

    # --------------------------------------------------------
    # Mixed precision
    # --------------------------------------------------------

    scaler = torch.amp.GradScaler(
        "cuda",
        enabled=use_fp16
    )

    model.train()

    optimizer.zero_grad(
        set_to_none=True
    )

    # --------------------------------------------------------
    # GPU memory measurement
    # --------------------------------------------------------

    if device.type == "cuda":

        torch.cuda.synchronize()

        torch.cuda.reset_peak_memory_stats()

    # --------------------------------------------------------
    # Training counters
    # --------------------------------------------------------

    start_time = time.perf_counter()

    successful_updates = 0
    micro_steps = 0
    skipped_updates = 0

    running_loss = 0.0
    running_head1_loss = 0.0
    running_head2_loss = 0.0

    total_training_loss = 0.0
    total_head1_loss = 0.0
    total_head2_loss = 0.0

    successful_auxiliary_weights = []

    total_input_tokens = 0

    logs = []

    # --------------------------------------------------------
    # Training information
    # --------------------------------------------------------

    print(f"\nStarting {experiment} Training")
    print("Seed:", config["seed"])
    print("Schedule:", experiment_config["schedule"])

    print("Device:", device)
    print("FP16:", use_fp16)
    print("Optimizer updates:", steps)

    print(
        "Gradient accumulation:",
        accumulation_steps
    )

    print(
        "Effective batch size:",
        train_config["batch_size"] * accumulation_steps
    )

    print("Initial loss weights:", initial_weights)
    print("Final loss weights:", final_weights)
    print("Output directory:", save_dir)

    print("-" * 60)

    # ========================================================
    # Training Loop
    # ========================================================

    while successful_updates < steps:

        for batch in train_loader:

            input_ids = batch["input_ids"].to(device)

            attention_mask = batch[
                "attention_mask"
            ].to(device)
            loss_weights = get_experiment_weights(
                config=config,
                experiment=experiment,
                step=successful_updates,
                total_steps=steps
            )
            # ------------------------------------------------
            # Forward pass
            # ------------------------------------------------

            with torch.autocast(
                device_type=device.type,
                dtype=torch.float16,
                enabled=use_fp16
            ):

                outputs = model(
                    input_ids=input_ids,
                    attention_mask=attention_mask
                )

                raw_loss, components = mtp_loss(
                    outputs=outputs,
                    ids=input_ids,
                    mask=attention_mask,
                    loss_weights=loss_weights,
                    return_components=True
                )

                # Gradient accumulation.
                loss = raw_loss / accumulation_steps

            # ------------------------------------------------
            # Loss validation
            # ------------------------------------------------

            if not torch.isfinite(raw_loss):
                raise RuntimeError(
                    "Non-finite MTP training loss."
                )

            # ------------------------------------------------
            # Backward pass
            # ------------------------------------------------

            scaler.scale(loss).backward()

            raw_loss_value = raw_loss.detach().item()

            head1_value = components["head1_loss"].item()
            head2_value = components["head2_loss"].item()

            running_loss += raw_loss_value
            running_head1_loss += head1_value
            running_head2_loss += head2_value

            total_training_loss += raw_loss_value
            total_head1_loss += head1_value
            total_head2_loss += head2_value

            total_input_tokens += input_ids.numel()

            micro_steps += 1

            # ------------------------------------------------
            # Gradient accumulation condition
            # ------------------------------------------------

            if micro_steps % accumulation_steps != 0:
                continue

            # ------------------------------------------------
            # Optimizer update
            # ------------------------------------------------

            old_scale = scaler.get_scale()

            scaler.step(optimizer)

            scaler.update()

            optimizer.zero_grad(
                set_to_none=True
            )

            # ------------------------------------------------
            # Detect skipped FP16 updates
            # ------------------------------------------------

            if scaler.is_enabled() and scaler.get_scale() < old_scale:

                skipped_updates += 1

                running_loss = 0.0
                running_head1_loss = 0.0
                running_head2_loss = 0.0

                print(
                    "Warning: FP16 optimizer update skipped.",
                    "Total skipped:",
                    skipped_updates
                )

                if skipped_updates > 20:
                    raise RuntimeError(
                        "Too many skipped FP16 updates."
                    )

                continue

            # ------------------------------------------------
            # Successful optimizer update
            # ------------------------------------------------

            successful_updates += 1

            successful_auxiliary_weights.append(
                loss_weights[1]
            )

            step_loss = running_loss / accumulation_steps

            step_head1_loss = (
                running_head1_loss / accumulation_steps
            )

            step_head2_loss = (
                running_head2_loss / accumulation_steps
            )

            running_loss = 0.0
            running_head1_loss = 0.0
            running_head2_loss = 0.0

            # ------------------------------------------------
            # Logging
            # ------------------------------------------------

            logging_steps = train_config["logging_steps"]

            should_log = (
                successful_updates == 1
                or successful_updates % logging_steps == 0
                or successful_updates == steps
            )

            if should_log:

                elapsed = (
                    time.perf_counter() - start_time
                )

                entry = {
                    "step": successful_updates,
                    "schedule_index": successful_updates - 1,
                    "training_loss": step_loss,
                    "head1_loss": step_head1_loss,
                    "head2_loss": step_head2_loss,
                    "auxiliary_weight": loss_weights[1],
                    "weighted_auxiliary_loss": (
                        loss_weights[1] * step_head2_loss
                    ),
                    "elapsed_seconds": elapsed,
                    "micro_steps": micro_steps,
                    "skipped_updates": skipped_updates
                }

                logs.append(entry)

                print(
                    f"Step {successful_updates}/{steps} | "
                    f"Loss: {step_loss:.4f} | "
                    f"L1: {step_head1_loss:.4f} | "
                    f"L2: {step_head2_loss:.4f} | "
                    f"Lambda: {loss_weights[1]:.4f} | "
                    f"Time: {elapsed:.2f}s",
                    flush=True
                )

            # ------------------------------------------------
            # Stop after the required successful updates
            # ------------------------------------------------

            if successful_updates >= steps:
                break

    # ========================================================
    # End of Training
    # ========================================================

    if device.type == "cuda":
        torch.cuda.synchronize()

    training_time = (
        time.perf_counter() - start_time
    )

    peak_gpu_memory = (
        torch.cuda.max_memory_allocated() / (1024 ** 3)
        if device.type == "cuda"
        else None
    )

    print("\nTraining completed.")

    print(
        "Successful optimizer updates:",
        successful_updates
    )

    print(
        "Skipped updates:",
        skipped_updates
    )

    print(
        "Training time:",
        f"{training_time:.2f} seconds"
    )

    print(
        "Peak GPU memory (GiB):",
        peak_gpu_memory
    )

    # ========================================================
    # Pilot Validation Subset
    # ========================================================

    if pilot:

        val_dataset = val_dataset.select(
            range(min(64, len(val_dataset)))
        )

    # ========================================================
    # Evaluation
    # ========================================================

    print("\nRunning validation using Head 1...")

    metrics = evaluate(
        model=model,
        dataset=val_dataset,
        batch_size=evaluation_config["batch_size"],
        device=device
    )

    # ========================================================
    # Model Parameters
    # ========================================================

    params = count_parameters(model)

    # ========================================================
    # Experiment Results
    # ========================================================

    results = {
        "model": experiment,
        "experiment_name": experiment,
        "model_revision": config.get("model_revision"),
        "dataset_name": config["dataset_name"],
        "dataset_config": config["dataset_config"],
        "dataset_revision": config.get("dataset_revision"),
        "planned_optimizer_updates": steps,
        "model_name": config["model_name"],
        "experiment": "pilot" if pilot else "final",

        "seed": config["seed"],

        "sequence_length": config["max_seq_length"],

        "batch_size": train_config["batch_size"],

        "gradient_accumulation_steps": accumulation_steps,

        "effective_batch_size": (
            train_config["batch_size"] * accumulation_steps
        ),

        "learning_rate": train_config["learning_rate"],

        "optimizer": "AdamW",

        "weight_decay": train_config["weight_decay"],

        "fp16": use_fp16,

        "loss_schedule": experiment_config["schedule"],

        "initial_loss_weights": list(initial_weights),

        "final_loss_weights": list(final_weights),

        "mean_auxiliary_weight": (
            sum(successful_auxiliary_weights)
            / len(successful_auxiliary_weights)
        ),

        "successful_auxiliary_weights": (
            successful_auxiliary_weights
        ),

        "average_head1_training_loss": (
            total_head1_loss / micro_steps
        ),

        "average_head2_training_loss": (
            total_head2_loss / micro_steps
        ),

        "successful_optimizer_updates": successful_updates,

        "micro_steps": micro_steps,

        "skipped_updates": skipped_updates,

        "training_input_tokens": total_input_tokens,

        "average_training_loss": (
            total_training_loss / micro_steps
            if micro_steps > 0
            else None
        ),

        "training_time_seconds": training_time,

        "peak_gpu_memory_gib": peak_gpu_memory,

        "validation_sequences": len(val_dataset),

        **params,

        **metrics
    }

    # ========================================================
    # Save Checkpoint
    # ========================================================

    # Save the checkpoint whenever output_dir is provided.
    # This supports both pilot and final training runs.
    if output_dir is not None:

        save_dir = Path(output_dir)

        save_dir.mkdir(
            parents=True,
            exist_ok=True
        )

        checkpoint_path = save_dir / "model.pt"

        # Save the complete MTP state dictionary.
        torch.save(
            model.state_dict(),
            checkpoint_path
        )

        # Save the pretrained backbone configuration.
        model.base.config.save_pretrained(
            save_dir
        )

        # Save the tokenizer.
        tokenizer.save_pretrained(
            save_dir
        )

        # Save experiment metrics.
        with open(
            save_dir / "metrics.json",
            "w"
        ) as file:

            json.dump(
                results,
                file,
                indent=4
            )

        # Save training logs.
        with open(
            save_dir / "training_logs.json",
            "w"
        ) as file:

            json.dump(
                logs,
                file,
                indent=4
            )

        # Save the exact shared project configuration.
        with open(
            save_dir / "shared_config.yaml",
            "w"
        ) as file:

            yaml.safe_dump(
                config,
                file,
                sort_keys=False
            )

        print(
            "\nCheckpoint saved to:",
            checkpoint_path
        )

        # Reload and verify the saved checkpoint.
        verify_checkpoint(
            model=model,
            checkpoint_path=checkpoint_path,
            dataset=val_dataset,
            device=device
        )

        # Save the complete experiment provenance.
        save_run_provenance(
            directory=save_dir,
            provenance=provenance,
            checkpoint_filename="model.pt"
        )

        print(
            "Experiment provenance saved to:",
            save_dir / "provenance.json"
        )


    # ========================================================
    # Final Results
    # ========================================================

    print("\nFinal Results:")

    print(
        json.dumps(
            results,
            indent=4
        )
    )

    return results


# ============================================================
# 4. Command Line Interface
# ============================================================

def main():

    parser = argparse.ArgumentParser(
        description="Train standard or scheduled two-head MTP models."
    )

    parser.add_argument(
        "--max_steps",
        type=int,
        default=None,
        help="Override the number of successful optimizer updates."
    )

    parser.add_argument(
        "--output_dir",
        type=str,
        default=None,
        help="Directory used to save the final checkpoint."
    )

    parser.add_argument(
        "--pilot",
        action="store_true",
        help="Run a 20-update pilot experiment."
    )

    parser.add_argument(
        "--experiment",
        type=str,
        default="standard_mtp",
        choices=[
            "standard_mtp",
            "improved_mtp",
            "reverse_mtp",
            "constant_low_mtp"
        ],
        help="Select the Phase 2 MTP experiment."
    )

    parser.add_argument(
        "--seed",
        type=int,
        default=None,
        help="Override the random seed."
    )

    args = parser.parse_args()

    train(
        max_steps=args.max_steps,
        output_dir=args.output_dir,
        pilot=args.pilot,
        experiment=args.experiment,
        seed=args.seed
    )


if __name__ == "__main__":
    main()
