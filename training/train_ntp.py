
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
from models.base_ntp import build_base_ntp, count_parameters

from training.provenance import (
    collect_run_provenance,
    save_run_provenance
)

def evaluate(model, dataset, batch_size, device):

    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False,
        collate_fn=default_data_collator
    )

    model.eval()

    total_loss = 0.0
    total_tokens = 0
    total_correct = 0

    with torch.no_grad():

        for batch in loader:

            batch = {
                k: v.to(device)
                for k, v in batch.items()
            }

            outputs = model(
                input_ids=batch["input_ids"],
                attention_mask=batch["attention_mask"]
            )

            logits = outputs.logits[:, :-1, :]
            targets = batch["labels"][:, 1:].clone()

            valid = (
                (targets != -100)
                & batch["attention_mask"][:, 1:].bool()
                & batch["attention_mask"][:, :-1].bool()
            )

            targets = targets.masked_fill(~valid, -100)

            loss = F.cross_entropy(
                logits.float().reshape(-1, logits.size(-1)),
                targets.reshape(-1),
                ignore_index=-100,
                reduction="sum"
            )

            predictions = logits.argmax(dim=-1)

            total_loss += loss.item()
            total_tokens += valid.sum().item()

            total_correct += (
                (predictions == targets) & valid
            ).sum().item()

    if total_tokens == 0:
        raise RuntimeError("No valid evaluation tokens.")

    avg_loss = total_loss / total_tokens

    return {
        "validation_loss": avg_loss,
        "perplexity": math.exp(avg_loss),
        "top1_accuracy": total_correct / total_tokens,
        "evaluation_tokens": total_tokens
    }

def resolve_training_steps(train_config, max_steps=None, pilot=False):
    """Resolve and validate the successful optimizer-update budget."""

    steps = (
        max_steps if max_steps is not None
        else (20 if pilot else train_config["max_steps"])
    )

    if steps <= 0:
        raise ValueError("max_steps must be positive.")

    return steps

def train(
    max_steps=None,
    output_dir=None,
    pilot=False,
    seed=None
):

    config = load_config()

    if seed is not None:
        config["seed"] = seed

    set_seed(config["seed"])

    train_config = config["training"]

    steps = resolve_training_steps(
        train_config,
        max_steps=max_steps,
        pilot=pilot
    )

    experiment = "base_ntp"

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

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    use_fp16 = (
        train_config["fp16"]
        and device.type == "cuda"
    )

    dataset, tokenizer = prepare_dataset(config)

    provenance = collect_run_provenance(
        config=config,
        dataset=dataset,
        tokenizer=tokenizer,
        device=device,
        experiment="base_ntp",
        pilot=pilot
    )

    train_dataset = dataset["train"]
    val_dataset = dataset[config["evaluation"]["split"]]

    accumulation_steps = (
        train_config["gradient_accumulation_steps"]
    )

    if accumulation_steps <= 0:
        raise ValueError(
            "gradient_accumulation_steps must be positive."
        )

    generator = torch.Generator()
    generator.manual_seed(config["seed"])

    train_loader = DataLoader(
        train_dataset,
        batch_size=train_config["batch_size"],
        shuffle=True,
        drop_last=True,
        generator=generator,
        collate_fn=default_data_collator
    )

    if len(train_loader) == 0:
        raise RuntimeError("Training dataset is too small.")

    model = build_base_ntp(config).to(device)

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=train_config["learning_rate"],
        weight_decay=train_config["weight_decay"]
    )

    scaler = torch.amp.GradScaler(
        "cuda",
        enabled=use_fp16
    )

    model.train()
    optimizer.zero_grad(set_to_none=True)

    if device.type == "cuda":
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()

    start_time = time.perf_counter()

    global_step = 0
    micro_step = 0
    running_loss = 0.0
    total_training_loss = 0.0
    total_input_tokens = 0
    skipped_updates = 0

    logs = []

    print("Starting Base NTP Training")
    print("Seed:", config["seed"])
    print("Device:", device)
    print("FP16:", use_fp16)
    print("Optimizer steps:", steps)
    print("Gradient accumulation:", accumulation_steps)

    print(
        "Effective batch size:",
        train_config["batch_size"] * accumulation_steps
    )

    print("Output directory:", save_dir)
    print("-" * 50)

    while global_step < steps:

        for batch in train_loader:

            batch = {
                k: v.to(device)
                for k, v in batch.items()
            }

            with torch.autocast(
                device_type=device.type,
                dtype=torch.float16,
                enabled=use_fp16
            ):

                outputs = model(**batch)

                raw_loss = outputs.loss

                loss = raw_loss / accumulation_steps

            if not torch.isfinite(raw_loss):
                raise RuntimeError("Non-finite training loss.")

            scaler.scale(loss).backward()

            raw_loss_value = raw_loss.detach().item()

            running_loss += raw_loss_value
            total_training_loss += raw_loss_value
            total_input_tokens += batch["input_ids"].numel()
            micro_step += 1

            if micro_step % accumulation_steps == 0:

                old_scale = scaler.get_scale()

                scaler.step(optimizer)
                scaler.update()

                optimizer.zero_grad(set_to_none=True)

                if scaler.is_enabled() and scaler.get_scale() < old_scale:
                    skipped_updates += 1
                    running_loss = 0.0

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

                global_step += 1

                step_loss = (
                    running_loss / accumulation_steps
                )

                running_loss = 0.0

                if (
                    global_step == 1
                    or global_step % train_config["logging_steps"] == 0
                    or global_step == steps
                ):

                    elapsed = (
                        time.perf_counter() - start_time
                    )

                    entry = {
                        "step": global_step,
                        "training_loss": step_loss,
                        "head1_loss": step_loss,
                        "elapsed_seconds": elapsed,
                        "micro_steps": micro_step,
                        "skipped_updates": skipped_updates
                    }

                    logs.append(entry)

                    print(
                        f"Step {global_step}/{steps} | "
                        f"Loss: {step_loss:.4f} | "
                        f"Time: {elapsed:.2f}s",
                        flush=True
                    )

                if global_step >= steps:
                    break

    if device.type == "cuda":
        torch.cuda.synchronize()

    training_time = time.perf_counter() - start_time

    peak_gpu_memory = (
        torch.cuda.max_memory_allocated() / 1024**3
        if device.type == "cuda"
        else None
    )

    print("\nTraining completed!")
    print("Training time:", training_time)
    print("Peak GPU memory (GiB):", peak_gpu_memory)

    if pilot:
        val_dataset = val_dataset.select(
            range(min(64, len(val_dataset)))
        )

    print("\nRunning validation...")

    metrics = evaluate(
        model,
        val_dataset,
        config["evaluation"]["batch_size"],
        device
    )

    parameter_counts = count_parameters(model)

    total_params = parameter_counts["total_parameters"]

    trainable_params = parameter_counts[
        "trainable_parameters"
    ]

    results = {
        "model": "base_ntp",
        "experiment_name": "base_ntp",
        "model_name": config["model_name"],
        "model_revision": config.get("model_revision"),

        "dataset_name": config["dataset_name"],
        "dataset_config": config["dataset_config"],
        "dataset_revision": config.get("dataset_revision"),

        "experiment": run_type,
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

        "planned_optimizer_updates": steps,
        "successful_optimizer_updates": global_step,
        "training_steps": global_step,

        "micro_steps": micro_step,
        "skipped_updates": skipped_updates,
        "training_input_tokens": total_input_tokens,

        "average_training_loss": (
            total_training_loss / micro_step
        ),

        "average_head1_training_loss": (
            total_training_loss / micro_step
        ),

        "training_time_seconds": training_time,
        "peak_gpu_memory_gib": peak_gpu_memory,

        "validation_sequences": len(val_dataset),

        "total_parameters": total_params,
        "trainable_parameters": trainable_params,

        **metrics
    }

    print("\nFinal Results:")
    print(json.dumps(results, indent=4))

    model.save_pretrained(save_dir)
    tokenizer.save_pretrained(save_dir)

    with open(
        save_dir / "metrics.json",
        "w",
        encoding="utf-8"
    ) as file:
        json.dump(results, file, indent=4)

    with open(
        save_dir / "training_logs.json",
        "w",
        encoding="utf-8"
    ) as file:
        json.dump(logs, file, indent=4)

    with open(
        save_dir / "shared_config.yaml",
        "w",
        encoding="utf-8"
    ) as file:
        yaml.safe_dump(
            config,
            file,
            sort_keys=False
        )
    save_run_provenance(
        directory=save_dir,
        provenance=provenance,
        checkpoint_filename="model.safetensors"
    )

    print("\nModel saved to:", save_dir)

    return results


if __name__ == "__main__":

    parser = argparse.ArgumentParser(
        description="Train the Phase 2 NTP baseline."
    )

    parser.add_argument(
        "--max_steps",
        type=int,
        default=None,
        help="Override successful optimizer updates."
    )

    parser.add_argument(
        "--output_dir",
        type=str,
        default=None,
        help="Directory used to save the run."
    )

    parser.add_argument(
        "--pilot",
        action="store_true",
        help="Run a 20-update pilot experiment."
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
        seed=args.seed
    )
