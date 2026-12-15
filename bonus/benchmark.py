import argparse
import csv
import json
import statistics
import time
from pathlib import Path

import torch

from transformers import AutoModelForCausalLM, AutoTokenizer

from bonus.kv_cache import (
    generate_without_cache,
    generate_with_cache,
)


PROMPTS = [
    "Artificial intelligence is transforming the way",
    "The history of science demonstrates that",
    "Machine learning models are trained using",
    "Climate change affects many aspects of",
    "The development of modern technology has",
]

GENERATION_LENGTHS = [32, 64, 128]

WARMUP_RUNS = 2
REPETITIONS = 3


def measure_generation(
    generate,
    model,
    input_ids,
    max_new_tokens,
    device,
):
    torch.cuda.synchronize(device)
    torch.cuda.reset_peak_memory_stats(device)

    start = time.perf_counter()

    output = generate(
        model,
        input_ids,
        max_new_tokens,
    )

    torch.cuda.synchronize(device)

    latency = time.perf_counter() - start

    peak_memory = (
        torch.cuda.max_memory_allocated(device)
        / 1024**3
    )

    return {
        "latency_seconds": latency,
        "throughput_tokens_per_second": (
            max_new_tokens / latency
        ),
        "peak_memory_gib": peak_memory,
        "output": output.cpu(),
    }


def benchmark(checkpoint, output_dir):
    if not torch.cuda.is_available():
        raise RuntimeError(
            "A CUDA GPU is required for this benchmark."
        )

    device = torch.device("cuda:0")

    output_dir = Path(output_dir)

    if output_dir.exists() and any(output_dir.iterdir()):
        raise FileExistsError(
            f"Output directory is not empty: {output_dir}"
        )

    output_dir.mkdir(parents=True, exist_ok=True)

    tokenizer = AutoTokenizer.from_pretrained(
        checkpoint,
        local_files_only=True,
    )

    model = AutoModelForCausalLM.from_pretrained(
        checkpoint,
        local_files_only=True,
        torch_dtype=torch.float32,
    ).to(device)

    model.eval()

    print("GPU:", torch.cuda.get_device_name(device))
    print("Checkpoint:", checkpoint)
    print("Precision: FP32")

    records = []

    methods = {
        "without_cache": generate_without_cache,
        "with_cache": generate_with_cache,
    }

    for prompt_id, prompt in enumerate(PROMPTS, start=1):

        input_ids = tokenizer(
            prompt,
            return_tensors="pt",
        )["input_ids"].to(device)

        prompt_tokens = input_ids.shape[1]

        for length in GENERATION_LENGTHS:

            print(
                f"Prompt {prompt_id} | "
                f"Generated tokens: {length}",
                flush=True,
            )

            if (
                prompt_tokens + length
                > model.config.max_position_embeddings
            ):
                raise ValueError(
                    "Requested sequence exceeds context length."
                )

            # Warm-up both methods.
            for generate in methods.values():
                for _ in range(WARMUP_RUNS):
                    generate(model, input_ids, length)

            torch.cuda.synchronize(device)

            for repetition in range(1, REPETITIONS + 1):

                # Alternate execution order to reduce order bias.
                order = (
                    ["without_cache", "with_cache"]
                    if repetition % 2 == 1
                    else ["with_cache", "without_cache"]
                )

                measurements = {}

                for method in order:
                    measurements[method] = measure_generation(
                        methods[method],
                        model,
                        input_ids,
                        length,
                        device,
                    )

                baseline = measurements["without_cache"]
                cached = measurements["with_cache"]

                baseline_tokens = baseline["output"][
                    :, prompt_tokens:
                ]

                cached_tokens = cached["output"][
                    :, prompt_tokens:
                ]

                exact_match = torch.equal(
                    baseline_tokens,
                    cached_tokens,
                )

                token_agreement = (
                    (baseline_tokens == cached_tokens)
                    .float()
                    .mean()
                    .item()
                )

                speedup = (
                    baseline["latency_seconds"]
                    / cached["latency_seconds"]
                )

                records.append({
                    "prompt_id": prompt_id,
                    "prompt": prompt,
                    "prompt_tokens": prompt_tokens,
                    "generated_tokens": length,
                    "repetition": repetition,

                    "baseline_latency_seconds":
                        baseline["latency_seconds"],

                    "cached_latency_seconds":
                        cached["latency_seconds"],

                    "baseline_throughput":
                        baseline["throughput_tokens_per_second"],

                    "cached_throughput":
                        cached["throughput_tokens_per_second"],

                    "baseline_peak_memory_gib":
                        baseline["peak_memory_gib"],

                    "cached_peak_memory_gib":
                        cached["peak_memory_gib"],

                    "speedup": speedup,
                    "exact_match": exact_match,
                    "token_agreement": token_agreement,

                    "baseline_generated_text":
                        tokenizer.decode(
                            baseline_tokens[0],
                            skip_special_tokens=True,
                        ),

                    "cached_generated_text":
                        tokenizer.decode(
                            cached_tokens[0],
                            skip_special_tokens=True,
                        ),
                })

    # Save raw measurements.
    with (output_dir / "raw_results.csv").open(
        "w",
        newline="",
        encoding="utf-8",
    ) as file:

        writer = csv.DictWriter(
            file,
            fieldnames=list(records[0].keys()),
        )

        writer.writeheader()
        writer.writerows(records)

    # Aggregate measurements by generation length.
    summary = []

    metric_names = [
        "baseline_latency_seconds",
        "cached_latency_seconds",
        "baseline_throughput",
        "cached_throughput",
        "baseline_peak_memory_gib",
        "cached_peak_memory_gib",
        "speedup",
        "token_agreement",
    ]

    for length in GENERATION_LENGTHS:

        subset = [
            row for row in records
            if row["generated_tokens"] == length
        ]

        result = {
            "generated_tokens": length,
            "measurements": len(subset),
            "exact_matches": sum(
                row["exact_match"] for row in subset
            ),
            "exact_match_rate": statistics.mean(
                row["exact_match"] for row in subset
            ),
        }

        for metric in metric_names:

            values = [row[metric] for row in subset]

            result[f"{metric}_mean"] = (
                statistics.mean(values)
            )

            result[f"{metric}_std"] = (
                statistics.stdev(values)
            )

        summary.append(result)

    with (output_dir / "summary_results.csv").open(
        "w",
        newline="",
        encoding="utf-8",
    ) as file:

        writer = csv.DictWriter(
            file,
            fieldnames=list(summary[0].keys()),
        )

        writer.writeheader()
        writer.writerows(summary)

    metadata = {
        "checkpoint": str(checkpoint),
        "gpu": torch.cuda.get_device_name(device),
        "torch_version": torch.__version__,
        "cuda_version": torch.version.cuda,
        "precision": "float32",
        "batch_size": 1,
        "decoding": "greedy",
        "stop_at_eos": False,
        "prompts": PROMPTS,
        "generation_lengths": GENERATION_LENGTHS,
        "warmup_runs": WARMUP_RUNS,
        "repetitions": REPETITIONS,
        "total_paired_measurements": len(records),
    }

    with (output_dir / "benchmark_config.json").open(
        "w",
        encoding="utf-8",
    ) as file:

        json.dump(metadata, file, indent=4)

    print("\nBenchmark completed.")

    for row in summary:
        print(
            f"Tokens: {row['generated_tokens']} | "
            f"Speedup: {row['speedup_mean']:.3f}x | "
            f"Exact matches: "
            f"{row['exact_matches']}/{row['measurements']}"
        )

    print("Results saved to:", output_dir)


if __name__ == "__main__":

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--checkpoint",
        required=True,
    )

    parser.add_argument(
        "--output_dir",
        required=True,
    )

    args = parser.parse_args()

    benchmark(
        checkpoint=args.checkpoint,
        output_dir=args.output_dir,
    )