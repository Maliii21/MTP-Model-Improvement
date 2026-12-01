
"""Standard two-head Multi-Token Prediction model."""

import torch.nn as nn

from models.base_ntp import build_base_ntp


class MTPModel(nn.Module):
    """Shared DistilGPT2 backbone with two prediction heads."""

    def __init__(self, config=None):
        super().__init__()

        # Always initialize from the original pretrained checkpoint.
        self.base = build_base_ntp(config)

        model_config = self.base.config

        self.head2 = nn.Linear(
            model_config.n_embd,
            model_config.vocab_size,
            bias=False
        )

        nn.init.normal_(
            self.head2.weight,
            mean=0.0,
            std=model_config.initializer_range
        )

    def forward(self, input_ids, attention_mask=None):
        transformer_outputs = self.base.transformer(
            input_ids=input_ids,
            attention_mask=attention_mask,
            use_cache=False
        )

        hidden_states = transformer_outputs.last_hidden_state

        # Reuse the original pretrained language modeling head.
        logits1 = self.base.lm_head(hidden_states)

        # Use the newly initialized second prediction head.
        logits2 = self.head2(hidden_states)

        return logits1, logits2
