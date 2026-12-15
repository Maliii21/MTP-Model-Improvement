
import torch
from transformers import AutoModelForCausalLM

from data.data_pipeline import load_config, set_seed


def build_base_ntp(config=None):
    """Initialize the pretrained next-token prediction model."""

    if config is None:
        config = load_config()

    set_seed(config["seed"])

    model = AutoModelForCausalLM.from_pretrained(
        config["model_name"],
        revision=config.get("model_revision")
    )

    model.config.pad_token_id = model.config.eos_token_id
    model.config.use_cache = False

    return model


def count_parameters(model):
    """Count total and trainable model parameters."""

    total = sum(
        p.numel() for p in model.parameters()
    )

    trainable = sum(
        p.numel()
        for p in model.parameters()
        if p.requires_grad
    )

    return {
        "total_parameters": total,
        "trainable_parameters": trainable
    }


def print_model_info(model):
    """Display model architecture information."""

    params = count_parameters(model)

    print("Base NTP Model")
    print("-" * 40)

    print("Model type:", model.config.model_type)
    print("Hidden size:", model.config.n_embd)
    print("Transformer layers:", model.config.n_layer)
    print("Attention heads:", model.config.n_head)
    print("Vocabulary size:", model.config.vocab_size)
    print("Prediction heads: 1")

    print(
        "Total parameters:",
        f"{params['total_parameters']:,}"
    )

    print(
        "Trainable parameters:",
        f"{params['trainable_parameters']:,}"
    )


if __name__ == "__main__":

    model = build_base_ntp()

    print_model_info(model)
