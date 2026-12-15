import torch


@torch.inference_mode()
def generate_without_cache(model, input_ids, max_new_tokens):
    """Greedy generation using full-sequence recomputation."""

    if max_new_tokens <= 0:
        raise ValueError("max_new_tokens must be positive.")

    model.eval()
    generated = input_ids.clone()

    for _ in range(max_new_tokens):
        outputs = model(
            input_ids=generated,
            use_cache=False,
        )

        next_token = outputs.logits[:, -1, :].argmax(
            dim=-1,
            keepdim=True,
        )

        generated = torch.cat(
            [generated, next_token],
            dim=1,
        )

    return generated


@torch.inference_mode()
def generate_with_cache(model, input_ids, max_new_tokens):
    """Greedy generation using cached key-value states."""

    if max_new_tokens <= 0:
        raise ValueError("max_new_tokens must be positive.")

    model.eval()
    generated = input_ids.clone()

    current_input = input_ids
    past_key_values = None

    for _ in range(max_new_tokens):
        outputs = model(
            input_ids=current_input,
            past_key_values=past_key_values,
            use_cache=True,
        )

        past_key_values = outputs.past_key_values

        if past_key_values is None:
            raise RuntimeError("Model did not return KV cache.")

        next_token = outputs.logits[:, -1, :].argmax(
            dim=-1,
            keepdim=True,
        )

        generated = torch.cat(
            [generated, next_token],
            dim=1,
        )

        current_input = next_token

    return generated