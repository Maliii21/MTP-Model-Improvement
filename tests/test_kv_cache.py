import pytest
import torch

from transformers import GPT2Config, GPT2LMHeadModel

from bonus.kv_cache import (
    generate_without_cache,
    generate_with_cache,
)


@pytest.fixture
def tiny_model():
    torch.manual_seed(42)

    config = GPT2Config(
        vocab_size=64,
        n_positions=64,
        n_embd=32,
        n_layer=2,
        n_head=4,
        bos_token_id=0,
        eos_token_id=1,
        pad_token_id=1,
        use_cache=False,
    )

    model = GPT2LMHeadModel(config)
    model.eval()

    return model


def test_cached_generation_matches_baseline(tiny_model):
    input_ids = torch.tensor([[2, 5, 8, 11]])

    baseline = generate_without_cache(
        tiny_model, input_ids, 10
    )

    optimized = generate_with_cache(
        tiny_model, input_ids, 10
    )

    assert torch.equal(baseline, optimized)


def test_generation_length_and_prompt(tiny_model):
    input_ids = torch.tensor([[2, 5, 8, 11]])
    original = input_ids.clone()

    for generate in [
        generate_without_cache,
        generate_with_cache,
    ]:
        output = generate(tiny_model, input_ids, 8)

        assert output.shape == (1, 12)
        assert torch.equal(output[:, :4], original)
        assert torch.equal(input_ids, original)


def test_cache_reduces_processed_sequence_length(tiny_model):
    input_ids = torch.tensor([[2, 5, 8, 11]])
    processed_lengths = []

    def record_input(module, args, kwargs):
        processed_lengths.append(
            kwargs["input_ids"].shape[1]
        )

    handle = tiny_model.register_forward_pre_hook(
        record_input,
        with_kwargs=True,
    )

    try:
        generate_without_cache(tiny_model, input_ids, 5)

        assert processed_lengths == [4, 5, 6, 7, 8]

        processed_lengths.clear()

        generate_with_cache(tiny_model, input_ids, 5)

        assert processed_lengths == [4, 1, 1, 1, 1]

    finally:
        handle.remove()


def test_invalid_generation_length(tiny_model):
    input_ids = torch.tensor([[2, 5, 8, 11]])

    for generate in [
        generate_without_cache,
        generate_with_cache,
    ]:
        with pytest.raises(ValueError):
            generate(tiny_model, input_ids, 0)