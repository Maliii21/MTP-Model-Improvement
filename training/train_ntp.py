
import argparse
import json
import math
import time
from pathlib import Path

import torch
import torch.nn.functional as F

from torch.utils.data import DataLoader
from transformers import default_data_collator

from data.data_pipeline import load_config, set_seed
from data.tokenization import prepare_dataset
from models.base_ntp import build_base_ntp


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

def train(max_steps=None, output_dir=None, pilot=False):

    config = load_config()
    set_seed(config["seed"])

    train_config = config["training"]

    steps = resolve_training_steps(
        train_config,
        max_steps=max_steps,
        pilot=pilot
    )

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    use_fp16 = (
        train_config["fp16"]
        and device.type == "cuda"
    )

    dataset, tokenizer = prepare_dataset()

    train_dataset = dataset["train"]
    val_dataset = dataset[config["evaluation"]["split"]]

    accumulation_steps = (
        train_config["gradient_accumulation_steps"]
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
    print("Device:", device)
    print("FP16:", use_fp16)
    print("Optimizer steps:", steps)
    print("Gradient accumulation:", accumulation_steps)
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

            running_loss += raw_loss.item()
            total_training_loss += raw_loss.item()
            total_input_tokens += batch["input_ids"].numel()
            micro_step += 1

            if micro_step % accumulation_steps == 0:

                old_scale = scaler.get_scale()

                scaler.step(optimizer)
                scaler.update()

                optimizer.zero_grad(set_to_none=True)

                if scaler.get_scale() < old_scale:
                    skipped_updates += 1
                    running_loss = 0.0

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
                        "elapsed_seconds": elapsed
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

    results = {
        "model": "Base NTP",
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
        "fp16": use_fp16,
        "training_steps": global_step,
        "micro_steps": micro_step,
        "skipped_updates": skipped_updates,
        "training_input_tokens": total_input_tokens,
        "average_training_loss": (
            total_training_loss / micro_step
        ),
        "training_time_seconds": training_time,
        "peak_gpu_memory_gib": peak_gpu_memory,
        "validation_sequences": len(val_dataset),
        **metrics
    }

    results_dir = Path("results")
    results_dir.mkdir(exist_ok=True)

    experiment_name = (
        "base_ntp_pilot" if pilot else "base_ntp"
    )

    with open(
        results_dir / f"{experiment_name}_metrics.json",
        "w"
    ) as file:
        json.dump(results, file, indent=4)

    with open(
        results_dir / f"{experiment_name}_training_logs.json",
        "w"
    ) as file:
        json.dump(logs, file, indent=4)

    print("\nFinal Results:")
    print(json.dumps(results, indent=4))

    if output_dir and not pilot:

        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)

        model.save_pretrained(output_dir)
        tokenizer.save_pretrained(output_dir)

        with open(output_dir / "metrics.json", "w") as file:
            json.dump(results, file, indent=4)

        with open(output_dir / "training_logs.json", "w") as file:
            json.dump(logs, file, indent=4)

        print("\nModel saved to:", output_dir)

    return results


if __name__ == "__main__":

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--max_steps",
        type=int,
        default=None
    )

    parser.add_argument(
        "--output_dir",
        type=str,
        default=None
    )

    parser.add_argument(
        "--pilot",
        action="store_true"
    )

    args = parser.parse_args()

    train(
        max_steps=args.max_steps,
        output_dir=args.output_dir,
        pilot=args.pilot
    )
