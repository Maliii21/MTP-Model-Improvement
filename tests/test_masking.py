"""Issue 7: masking and weighted cross-entropy."""

import pytest
import torch
import torch.nn.functional as F

from models.mtp.loss import head_loss, mtp_loss, shifted


def test_masked_tail_removed():
    ids = torch.tensor([[10, 20, 30, 40]])
    logits = torch.zeros(1, 4, 50)
    mask = torch.ones_like(ids)
    mask[0, -1] = 0
    assert shifted(logits, ids, mask, 1)[1].tolist() == [20, 30]
    assert shifted(logits, ids, mask, 2)[1].tolist() == [30]


def test_both_input_and_target_position_must_be_valid():
    ids = torch.tensor([[1, 2, 3, 4, 5]])
    logits = torch.zeros(1, 5, 9)
    mask = torch.tensor([[1, 0, 1, 1, 1]])   # hole in the middle
    # k=1: pairs (0->1)x, (1->2)x, (2->3)ok, (3->4)ok
    assert shifted(logits, ids, mask, 1)[1].tolist() == [4, 5]
    # k=2: pairs (0->2)ok, (1->3)x, (2->4)ok
    assert shifted(logits, ids, mask, 2)[1].tolist() == [3, 5]


def test_padded_positions_do_not_change_loss():
    torch.manual_seed(0)
    ids = torch.randint(0, 20, (2, 8))
    mask = torch.ones_like(ids)
    mask[:, 6:] = 0
    logits = torch.randn(2, 8, 20)

    base = head_loss(logits, ids, mask, 2)

    ids2, logits2 = ids.clone(), logits.clone()
    ids2[:, 6:] = (ids2[:, 6:] + 7) % 20
    logits2[:, 6:] = torch.randn(2, 2, 20) * 100
    assert torch.allclose(base, head_loss(logits2, ids2, mask, 2))


def test_correct_future_token_has_lower_loss():
    ids = torch.tensor([[1, 2, 3, 4]])
    mask = torch.ones_like(ids)
    good = torch.full((1, 4, 10), -5.0)
    bad = good.clone()
    for t in range(3):
        good[0, t, ids[0, t + 1]] = 5.0
        bad[0, t, (ids[0, t + 1] + 1) % 10] = 5.0
    assert head_loss(good, ids, mask, 1) < 0.1
    assert head_loss(bad, ids, mask, 1) > 5.0


def test_head_loss_matches_manual_cross_entropy():
    torch.manual_seed(1)
    ids = torch.randint(0, 12, (3, 6))
    mask = torch.ones_like(ids)
    logits = torch.randn(3, 6, 12)
    for k in (1, 2):
        manual = F.cross_entropy(
            logits[:, :-k].reshape(-1, 12), ids[:, k:].reshape(-1)
        )
        assert torch.allclose(head_loss(logits, ids, mask, k), manual, atol=1e-6)


@pytest.mark.parametrize("k, first_count, second_count", [(1, 4, 2), (2, 3, 1)])
def test_head_loss_averages_valid_pairs_across_uneven_rows(k, first_count, second_count):
    ids = torch.tensor([[1, 1, 1, 1, 1], [0, 0, 0, 8, 9]])
    mask = torch.tensor([[1, 1, 1, 1, 1], [1, 1, 1, 0, 0]])
    logits = torch.zeros(2, 5, 2)
    logits[:, :, 1] = 4.0

    # The first row has more valid pairs and a lower loss per pair.
    # The out-of-vocabulary IDs 8 and 9 are excluded by the mask.
    first_sum = F.cross_entropy(
        logits[0, :first_count], torch.ones(first_count, dtype=torch.long), reduction="sum"
    )
    second_sum = F.cross_entropy(
        logits[1, :second_count], torch.zeros(second_count, dtype=torch.long), reduction="sum"
    )
    expected = (first_sum + second_sum) / (first_count + second_count)

    torch.testing.assert_close(head_loss(logits, ids, mask, k), expected)


@pytest.mark.parametrize("k", [1, 2])
def test_fully_masked_sequence_has_empty_pairs_and_zero_loss(k):
    ids = torch.tensor([[0, 1, 2]])
    mask = torch.zeros_like(ids)
    logits = torch.ones(1, 3, 3)

    predictions, targets = shifted(logits, ids, mask, k)

    assert predictions.shape == (0, 3)
    assert targets.shape == (0,)
    assert head_loss(logits, ids, mask, k).item() == 0.0


def test_uniform_logits_give_log_vocab():
    ids = torch.randint(0, 50, (2, 10))
    loss = head_loss(torch.zeros(2, 10, 50), ids, torch.ones_like(ids), 1)
    assert loss.item() == pytest.approx(torch.log(torch.tensor(50.0)).item(), rel=1e-5)


def test_empty_head_is_zero_with_finite_grad():
    ids = torch.tensor([[10]])
    logits = torch.randn(1, 1, 50, requires_grad=True)
    loss = head_loss(logits, ids, torch.ones_like(ids), 2)
    assert loss.item() == 0
    loss.backward()
    assert torch.isfinite(logits.grad).all()


def test_weighted_loss_default_and_custom():
    torch.manual_seed(2)
    ids = torch.randint(0, 15, (2, 9))
    mask = torch.ones_like(ids)
    a, b = torch.randn(2, 9, 15), torch.randn(2, 9, 15)
    l1, l2 = head_loss(a, ids, mask, 1), head_loss(b, ids, mask, 2)

    assert torch.allclose(mtp_loss((a, b), ids, mask), l1 + 0.5 * l2)
    assert torch.allclose(
        mtp_loss((a, b), ids, mask, loss_weights=(1.0, 0.0)), l1
    )
    assert torch.allclose(
        mtp_loss((a, b), ids, mask, loss_weights=(0.3, 2.0)), 0.3 * l1 + 2.0 * l2
    )


def test_mtp_loss_validation():
    ids = torch.tensor([[1, 2, 3]])
    mask = torch.ones_like(ids)
    x = torch.zeros(1, 3, 5)
    with pytest.raises(ValueError):
        mtp_loss((x,), ids, mask)
    with pytest.raises(ValueError):
        mtp_loss((x, x), ids, mask, loss_weights=(1.0,))
    with pytest.raises(ValueError):
        mtp_loss((x, x), ids, mask, loss_weights=(1.0, -0.5))
    with pytest.raises(ValueError):
        mtp_loss((x, torch.zeros(1, 3, 6)), ids, mask)


@pytest.mark.parametrize("bad", [float("nan"), float("inf"), float("-inf")])
def test_empty_targets_reject_nonfinite_logits(bad):
    ids = torch.tensor([[10]])
    mask = torch.ones_like(ids)
    logits = torch.zeros(1, 1, 50)
    logits[0, 0, 0] = bad
    with pytest.raises(ValueError):
        head_loss(logits, ids, mask, 2)


def test_empty_targets_finite_logits_still_zero_with_grad():
    ids = torch.tensor([[10]])
    mask = torch.ones_like(ids)
    logits = torch.randn(1, 1, 50, requires_grad=True)
    loss = head_loss(logits, ids, mask, 2)
    assert loss.item() == 0.0
    loss.backward()
    assert torch.isfinite(logits.grad).all()


def test_valid_targets_with_nan_logits_are_not_silently_zero():
    ids = torch.tensor([[1, 2, 3]])
    mask = torch.ones_like(ids)
    logits = torch.full((1, 3, 10), float("nan"))
    assert not torch.isfinite(head_loss(logits, ids, mask, 1))
