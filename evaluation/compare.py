
"""Compare shared NTP/MTP validation results and final training costs."""

import argparse
import csv
import json
import math
from contextlib import ExitStack
from dataclasses import dataclass
from decimal import Decimal
from pathlib import Path
from tempfile import TemporaryDirectory


PROJECT_ROOT = Path(__file__).resolve().parents[1]
RESULTS = PROJECT_ROOT / "results"
METRICS = (
    ("validation_loss", "Validation loss", "nats/token", "lower", 4),
    ("perplexity", "Perplexity", "dimensionless", "lower", 2),
    ("top1_accuracy", "Top-1 accuracy", "%", "higher", 3),
    ("training_time_seconds", "Training time", "s", "lower", 2),
    ("peak_gpu_memory_gib", "Peak allocated GPU memory", "GiB", "lower", 3),
)
COST_FIELDS = {"training_time_seconds", "peak_gpu_memory_gib"}
CSV_COLUMNS = (
    "metric", "unit", "better_direction", "ntp_value", "mtp_value",
    "delta_mtp_minus_ntp", "delta_unit", "relative_delta_vs_ntp_pct", "ntp_source", "mtp_source",
)


@dataclass(frozen=True)
class ComparisonRow:
    metric: str
    title: str
    unit: str
    direction: str
    precision: int
    ntp: Decimal
    mtp: Decimal
    ntp_source: str
    mtp_source: str

    @property
    def difference(self):
        return self.mtp - self.ntp

    @property
    def relative_percent(self):
        if self.ntp == 0:
            return None
        return 100 * self.difference / self.ntp


def reject_constant(value):
    raise ValueError(f"Non-finite JSON number: {value}.")


def unique_keys(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"Duplicate JSON key: {key}.")
        result[key] = value
    return result


def read_record(path):
    try:
        data = json.loads(path.read_text(encoding="utf-8"), parse_float=Decimal,
                          parse_constant=reject_constant, object_pairs_hook=unique_keys)
    except (OSError, ValueError) as error:
        raise ValueError(f"Cannot read metrics from {path}: {error}") from error
    if not isinstance(data, dict):
        raise ValueError(f"Expected an object in {path}.")
    return data


def object_field(record, key, label):
    value = record.get(key)
    if not isinstance(value, dict):
        raise ValueError(f"{label}.{key} must be an object.")
    return value


def text_field(record, key, label):
    value = record.get(key)
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{label}.{key} must be a nonempty string.")
    return value


def count(record, key, label, minimum=1):
    value = record.get(key)
    if type(value) is not int or value < minimum:
        raise ValueError(f"{label}.{key} must be an integer >= {minimum}.")
    return value


def number(record, key, label, minimum=0):
    value = record.get(key)
    if type(value) not in (int, Decimal) or not math.isfinite(float(Decimal(value))) or value < minimum:
        raise ValueError(f"{label}.{key} must be a finite number >= {minimum}.")
    return Decimal(value)


def hash_field(record, key, label):
    value = text_field(record, key, label)
    if len(value) != 64 or any(char not in "0123456789abcdef" for char in value):
        raise ValueError(f"{label}.{key} must be a SHA-256 digest.")


def validate_evaluation(data):
    if type(data.get("schema_version")) is not int or data["schema_version"] != 1:
        raise ValueError("Shared evaluation must use schema version 1.")
    dataset = object_field(data, "dataset", "evaluation")
    text_field(dataset, "name", "dataset")
    text_field(dataset, "configuration", "dataset")
    hash_field(dataset, "blocks_sha256", "dataset")
    if dataset.get("split") != "validation":
        raise ValueError("Shared evaluation must use the validation split.")
    blocks = count(dataset, "validation_blocks", "dataset")
    length = count(dataset, "sequence_length", "dataset", minimum=2)
    settings = object_field(data, "evaluation", "evaluation")
    count(settings, "batch_size", "evaluation settings")
    if settings.get("precision") != "float32":
        raise ValueError("Shared evaluation must use FP32.")
    tokenizer = object_field(data, "tokenizer", "evaluation")
    count(tokenizer, "vocabulary_size", "tokenizer")
    hash_field(tokenizer, "sha256", "tokenizer")
    models = object_field(data, "models", "evaluation")
    if set(models) != {"ntp", "mtp"}:
        raise ValueError("Shared evaluation must contain both NTP and MTP model records.")
    expected_tokens = None
    quality = {}
    for model in ("ntp", "mtp"):
        label = f"evaluation.models.{model}"
        row = object_field(models, model, "evaluation.models")
        text_field(row, "checkpoint", label)
        hash_field(row, "checkpoint_sha256", label)
        loss = number(row, "validation_loss", label)
        perplexity = number(row, "perplexity", label, minimum=1)
        accuracy = number(row, "top1_accuracy", label)
        tokens = count(row, "evaluation_tokens", label)
        if accuracy > 1 or not math.isclose(math.log(perplexity), float(loss), rel_tol=1e-10, abs_tol=1e-12):
            raise ValueError(f"{label} has invalid accuracy or inconsistent loss and perplexity.")
        if tokens > blocks * (length - 1) or (expected_tokens is not None and tokens != expected_tokens):
            raise ValueError("Shared evaluation has inconsistent next-token counts.")
        expected_tokens = tokens
        quality[model] = {"validation_loss": loss, "perplexity": perplexity, "top1_accuracy": accuracy}
    return quality, (blocks, length, expected_tokens)


def validate_training(record, model, evaluation_counts):
    label, update_key = ("Base NTP", "training_steps") if model == "ntp" else (
        "Standard MTP", "successful_optimizer_updates",
    )
    if record.get("model") != label or record.get("experiment") != "final":
        raise ValueError(f"Expected the final {label} training record.")

    cost = {key: number(record, key, label) for key in sorted(COST_FIELDS)}
    if any(value <= 0 for value in cost.values()):
        raise ValueError(f"{label} training time (seconds) and peak allocated GPU memory (GiB) must be positive.")
    settings = {key: text_field(record, key, label) for key in ("model_name", "optimizer")}
    settings["learning_rate"] = number(record, "learning_rate", label)
    if settings["learning_rate"] == 0 or type(record.get("fp16")) is not bool:
        raise ValueError(f"{label} must record a positive learning rate and a boolean fp16 setting.")
    settings["fp16"] = record["fp16"]
    for key in ("batch_size", "gradient_accumulation_steps", "effective_batch_size", "micro_steps",
                "training_input_tokens", "sequence_length"):
        settings[key] = count(record, key, label)
    for key in ("seed", "skipped_updates"):
        settings[key] = count(record, key, label, minimum=0)
    settings["successful_updates"] = count(record, update_key, label)

    batch = settings["batch_size"]
    accumulation = settings["gradient_accumulation_steps"]
    attempted = settings["successful_updates"] + settings["skipped_updates"]
    if (settings["effective_batch_size"] != batch * accumulation
            or settings["micro_steps"] != attempted * accumulation
            or settings["training_input_tokens"] != settings["micro_steps"] * batch * settings["sequence_length"]):
        raise ValueError(f"{label} has inconsistent training counts or effective batch size.")
    observed_counts = (count(record, "validation_sequences", label), settings["sequence_length"],
                       count(record, "evaluation_tokens", label))
    if observed_counts != evaluation_counts:
        raise ValueError(f"{label} validation counts or sequence length differ from the shared evaluation.")
    return cost, settings


def source(path, field):
    resolved = path.resolve()
    if resolved.is_relative_to(PROJECT_ROOT):
        resolved = resolved.relative_to(PROJECT_ROOT)
    return f"{resolved.as_posix()}#{field}"


def compare(evaluation_path, ntp_path, mtp_path):
    evaluation = read_record(evaluation_path)
    quality, counts = validate_evaluation(evaluation)
    ntp_record = read_record(ntp_path)
    mtp_record = read_record(mtp_path)
    ntp_cost, ntp_settings = validate_training(ntp_record, "ntp", counts)
    mtp_cost, mtp_settings = validate_training(mtp_record, "mtp", counts)
    differences = [key for key in ntp_settings if ntp_settings[key] != mtp_settings[key]]
    if differences:
        raise ValueError(f"Final training settings or budgets differ: {', '.join(differences)}.")

    optional_settings = ("weight_decay", "dataset_name", "dataset_config", "tokenizer", "gpu",
                         "train_split", "validation_split", "pretrained_revision", "training_data_sha256")
    expected_data = {
        "dataset_name": evaluation["dataset"]["name"],
        "dataset_config": evaluation["dataset"]["configuration"],
        "validation_split": evaluation["dataset"]["split"],
    }
    unavailable = []
    for key in optional_settings:
        known = []
        for record, label in ((ntp_record, "Base NTP"), (mtp_record, "Standard MTP")):
            if record.get(key) is not None:
                validate = number if key == "weight_decay" else text_field
                value = validate(record, key, label)
                if key in expected_data and value != expected_data[key]:
                    raise ValueError(f"{label} {key} differs from the shared evaluation.")
                known.append(value)
        if len(known) < 2:
            unavailable.append(key)
        elif known[0] != known[1]:
            raise ValueError(f"Final training records disagree on {key}.")

    rows = []
    for key, title, unit, direction, precision in METRICS:
        if key in COST_FIELDS:
            ntp, mtp = ntp_cost[key], mtp_cost[key]
            ntp_source, mtp_source = source(ntp_path, key), source(mtp_path, key)
        else:
            scale = 100 if unit == "%" else 1
            ntp, mtp = quality["ntp"][key] * scale, quality["mtp"][key] * scale
            ntp_source = source(evaluation_path, f"models.ntp.{key}")
            mtp_source = source(evaluation_path, f"models.mtp.{key}")
        rows.append(ComparisonRow(key, title, unit, direction, precision, ntp, mtp, ntp_source, mtp_source))
    return rows, unavailable


def write_csv(path, rows):
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(CSV_COLUMNS)
        for row in rows:
            relative = row.relative_percent
            writer.writerow((
                row.metric, row.unit, row.direction, format(row.ntp, "f"), format(row.mtp, "f"),
                format(row.difference, "+f"), "pp" if row.unit == "%" else row.unit,
                "NA" if relative is None else format(relative, "f"), row.ntp_source, row.mtp_source,
            ))


def write_figure(path, rows, title, subtitle):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    with plt.rc_context({"font.size": 11, "axes.spines.top": False, "axes.spines.right": False,
                         "axes.labelcolor": "#273142", "text.color": "#172338"}):
        fig, axes = plt.subplots(1, len(rows), figsize=(3.7 * len(rows), 4.5), layout="constrained")
        try:
            fig.suptitle(f"{title}\n{subtitle}", fontsize=16, fontweight=700, linespacing=1.4)
            for ax, row in zip(axes, rows, strict=True):
                values = [float(row.ntp), float(row.mtp)]
                bars = ax.bar(["Base NTP", "Standard MTP"], values, width=0.58, color=["#225C96", "#A65733"])
                ax.set_title(f"{row.title}\n{row.direction.capitalize()} is better", loc="left", pad=10)
                ax.set_ylabel(row.unit)
                ax.set_ylim(0, (max(values) or 1) * 1.23)
                ax.ticklabel_format(style="plain", axis="y")
                ax.set_axisbelow(True)
                ax.yaxis.grid(color="#DCE2E9", linewidth=0.7)
                suffix = "%" if row.unit == "%" else ""
                ax.bar_label(bars, labels=[f"{value:.{row.precision}f}{suffix}" for value in values], padding=4)
            fig.savefig(path, dpi=180, facecolor="white")
        finally:
            plt.close(fig)


def generate(evaluation_path, ntp_path, mtp_path, csv_path, figures_dir):
    inputs = {path.resolve() for path in (evaluation_path, ntp_path, mtp_path)}
    if len(inputs) != 3:
        raise ValueError("Shared evaluation and final training records must be distinct files.")
    plots = (figures_dir / "validation_metrics.png", figures_dir / "training_cost.png")
    output_paths = (csv_path, *plots)
    resolved_outputs = {path.resolve() for path in output_paths}
    protected = inputs | {(RESULTS / "figures" / "base_ntp_training_loss.png").resolve()}
    if len(resolved_outputs) != len(output_paths) or resolved_outputs & protected:
        raise ValueError("Output paths must be distinct and must not overwrite source files or the NTP loss figure.")
    if csv_path.suffix.lower() != ".csv":
        raise ValueError("The comparison table output must use the .csv extension.")
    rows, unavailable = compare(evaluation_path, ntp_path, mtp_path)

    # Render every output first so a validation or rendering error cannot replace any existing result.
    with ExitStack() as stack:
        staged = []
        for path in output_paths:
            path.parent.mkdir(parents=True, exist_ok=True)
            directory = stack.enter_context(TemporaryDirectory(prefix=".comparison-", dir=path.parent))
            staged.append(Path(directory) / path.name)
        write_csv(staged[0], rows)
        write_figure(staged[1], rows[:3], "Validation quality", "Shared next-token evaluation")
        write_figure(staged[2], rows[3:], "Training cost", "Original final training records")
        for temporary, path in zip(staged, output_paths, strict=True):
            temporary.replace(path)
    return unavailable


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--evaluation", type=Path, default=RESULTS / "evaluation_metrics.json")
    parser.add_argument("--ntp-metrics", type=Path, default=RESULTS / "base_ntp_metrics.json")
    parser.add_argument("--mtp-metrics", type=Path, default=RESULTS / "standard_mtp_metrics.json")
    parser.add_argument("--csv", type=Path, default=RESULTS / "metrics.csv")
    parser.add_argument("--figures-dir", type=Path, default=RESULTS / "figures")
    args = parser.parse_args(argv)
    try:
        unavailable = generate(args.evaluation, args.ntp_metrics, args.mtp_metrics, args.csv, args.figures_dir)
    except (OSError, ValueError) as error:
        parser.exit(1, f"Comparison failed: {error}\n")
    print(f"Wrote {args.csv} and comparison figures in {args.figures_dir}.")
    if unavailable:
        print("Unavailable in one or both training metrics files: " + ", ".join(unavailable) + ".")


if __name__ == "__main__":
    main()
