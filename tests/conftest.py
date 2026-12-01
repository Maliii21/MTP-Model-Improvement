"""Shared fixtures. Lets `pytest tests/` run from the repository root."""

import sys
from pathlib import Path

import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


@pytest.fixture
def tiny_mtp(monkeypatch):
    """Real MTPModel on a tiny random GPT-2 (no download, CPU-fast)."""
    from transformers import GPT2Config, GPT2LMHeadModel

    import models.mtp.mtp_model as mtp_module

    def fake_build(config=None):
        torch.manual_seed(0)
        cfg = GPT2Config(
            vocab_size=64, n_positions=32, n_embd=32, n_layer=2, n_head=2,
            resid_pdrop=0.0, embd_pdrop=0.0, attn_pdrop=0.0,
        )
        model = GPT2LMHeadModel(cfg)
        model.config.use_cache = False
        return model

    monkeypatch.setattr(mtp_module, "build_base_ntp", fake_build)
    torch.manual_seed(0)
    return mtp_module.MTPModel()
