"""Issue 5 + gradient checks: two heads, causality, gradient flow."""

import pytest
import torch

from models.mtp.loss import head_loss, mtp_loss, shifted


def _batch(vocab=64, b=2, t=12):
    torch.manual_seed(3)
    ids = torch.randint(0, vocab, (b, t))
    return ids, torch.ones_like(ids)


def check_grad(tensor):
    g = tensor.grad
    assert g is not None
    assert torch.isfinite(g).all()
    assert g.abs().sum().item() > 0


def test_output_shapes_and_finite(tiny_mtp):
    ids, mask = _batch()
    l1, l2 = tiny_mtp(input_ids=ids, attention_mask=mask)
    V = tiny_mtp.base.config.vocab_size
    assert l1.shape == l2.shape == (2, 12, V)
    assert torch.isfinite(l1).all() and torch.isfinite(l2).all()


def test_head2_is_separate_and_head1_is_tied(tiny_mtp):
    base = tiny_mtp.base
    assert tiny_mtp.head2.weight is not base.lm_head.weight
    assert base.lm_head.weight is base.transformer.wte.weight   # tied +1 head
    assert tiny_mtp.head2.bias is None
    std = tiny_mtp.head2.weight.std().item()
    assert 0.5 * base.config.initializer_range < std < 2 * base.config.initializer_range


def test_head2_extra_parameters(tiny_mtp):
    h = tiny_mtp.base.config
    assert tiny_mtp.head2.weight.numel() == h.n_embd * h.vocab_size


def test_causality_eval_mode(tiny_mtp):
    tiny_mtp.eval()
    ids, mask = _batch()
    changed = ids.clone()
    changed[:, 8:] = (changed[:, 8:] + 5) % 64
    with torch.no_grad():
        a1, a2 = tiny_mtp(ids, mask)
        b1, b2 = tiny_mtp(changed, mask)
    assert torch.allclose(a1[:, :8], b1[:, :8], atol=1e-5)
    assert torch.allclose(a2[:, :8], b2[:, :8], atol=1e-5)
    assert not torch.allclose(a1[:, 8:], b1[:, 8:], atol=1e-5)


def test_full_loss_gradients(tiny_mtp):
    tiny_mtp.train()
    ids, mask = _batch()
    tiny_mtp.zero_grad()
    loss = mtp_loss(tiny_mtp(ids, mask), ids, mask)
    assert torch.isfinite(loss)
    loss.backward()
    for block in tiny_mtp.base.transformer.h:
        check_grad(block.attn.c_attn.weight)
    check_grad(tiny_mtp.base.lm_head.weight)
    check_grad(tiny_mtp.head2.weight)


def test_aux_loss_alone_reaches_backbone_and_head2(tiny_mtp):
    """Head 2 loss must not be detached from the shared backbone."""
    tiny_mtp.train()
    ids, mask = _batch()
    tiny_mtp.zero_grad()
    logits1, logits2 = tiny_mtp(ids, mask)
    logits1.retain_grad()
    logits2.retain_grad()
    head_loss(logits2, ids, mask, 2).backward()
    assert logits1.grad is None
    check_grad(logits2)
    check_grad(tiny_mtp.head2.weight)
    check_grad(tiny_mtp.base.transformer.h[0].attn.c_attn.weight)


def test_head1_loss_does_not_touch_head2(tiny_mtp):
    tiny_mtp.train()
    ids, mask = _batch()
    tiny_mtp.zero_grad(set_to_none=True)
    logits1, logits2 = tiny_mtp(ids, mask)
    logits1.retain_grad()
    logits2.retain_grad()
    head_loss(logits1, ids, mask, 1).backward()
    check_grad(logits1)
    assert logits2.grad is None
    assert tiny_mtp.head2.weight.grad is None
    check_grad(tiny_mtp.base.transformer.h[0].attn.c_attn.weight)


def test_two_token_batch_backpropagates_with_no_aux_targets(tiny_mtp):
    ids = torch.tensor([[1, 2]])
    mask = torch.ones_like(ids)
    logits1, logits2 = tiny_mtp(ids, mask)
    logits1.retain_grad()

    assert torch.isfinite(logits1).all() and torch.isfinite(logits2).all()
    assert shifted(logits1, ids, mask, 1)[1].tolist() == [2]
    assert shifted(logits2, ids, mask, 2)[1].numel() == 0
    loss = mtp_loss((logits1, logits2), ids, mask)
    assert torch.isfinite(loss)
    loss.backward()

    check_grad(logits1)
    check_grad(tiny_mtp.base.lm_head.weight)
    check_grad(tiny_mtp.base.transformer.h[0].attn.c_attn.weight)
    aux_grad = tiny_mtp.head2.weight.grad
    if aux_grad is not None:
        torch.testing.assert_close(aux_grad, torch.zeros_like(aux_grad), rtol=0, atol=0)


def test_strict_state_dict_roundtrip(tiny_mtp, tmp_path):
    ids, mask = _batch()
    tiny_mtp.eval()
    with torch.no_grad():
        ref = tiny_mtp(ids, mask)
    torch.save(tiny_mtp.state_dict(), tmp_path / "model.pt")

    from models.mtp.mtp_model import MTPModel
    other = MTPModel()
    with torch.no_grad():
        other.head2.weight.add_(1.0)           # make it differ
    other.load_state_dict(torch.load(tmp_path / "model.pt"), strict=True)
    other.eval()
    with torch.no_grad():
        out = other(ids, mask)
    assert torch.allclose(ref[0], out[0]) and torch.allclose(ref[1], out[1])


def test_loss_decreases_on_tiny_overfit(tiny_mtp):
    tiny_mtp.train()
    ids, mask = _batch()
    opt = torch.optim.AdamW(tiny_mtp.parameters(), lr=1e-2)
    first = None
    for _ in range(30):
        opt.zero_grad()
        loss = mtp_loss(tiny_mtp(ids, mask), ids, mask)
        first = first if first is not None else loss.item()
        loss.backward()
        opt.step()
    assert loss.item() < first * 0.8
