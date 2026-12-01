
"""Issue 6: target alignment for head 1 (t+1) and head 2 (t+2)."""

import pytest
import torch

from models.mtp.loss import shifted


def test_targets_k1_k2():
    ids = torch.tensor([[10, 20, 30, 40]])
    logits = torch.zeros(1, 4, 50)
    mask = torch.ones_like(ids)

    p1, t1 = shifted(logits, ids, mask, 1)
    p2, t2 = shifted(logits, ids, mask, 2)

    assert t1.tolist() == [20, 30, 40]
    assert t2.tolist() == [30, 40]
    assert p1.shape == (3, 50)
    assert p2.shape == (2, 50)


def test_predictions_come_from_correct_positions():
    # logits[0, t, 0] == t, so we can see which position was selected.
    logits = torch.zeros(1, 5, 3)
    logits[0, :, 0] = torch.arange(5).float()
    ids = torch.tensor([[1, 2, 0, 1, 2]])
    mask = torch.ones_like(ids)

    p, t = shifted(logits, ids, mask, 2)
    assert p[:, 0].tolist() == [0.0, 1.0, 2.0]   # positions 0,1,2
    assert t.tolist() == [0, 1, 2]               # ids at 2,3,4


def test_batch_rows_stay_separate():
    ids = torch.tensor([[1, 2, 3, 4], [5, 6, 7, 8]])
    logits = torch.zeros(2, 4, 10)
    mask = torch.ones_like(ids)
    _, t = shifted(logits, ids, mask, 1)
    assert t.tolist() == [2, 3, 4, 6, 7, 8]


def test_k_at_or_beyond_sequence_length_is_empty():
    ids = torch.tensor([[1, 2, 3]])
    logits = torch.zeros(1, 3, 7)
    mask = torch.ones_like(ids)
    for k in (3, 4, 10):
        p, t = shifted(logits, ids, mask, k)
        assert p.shape == (0, 7)
        assert t.shape == (0,)
        assert t.dtype == torch.long


def test_two_tokens_leave_only_one_next_token_target():
    ids = torch.tensor([[1, 2]])
    logits = torch.tensor([[[0.0, 0.0, 4.0], [0.0, 3.0, 0.0]]])
    mask = torch.ones_like(ids)

    predictions1, targets1 = shifted(logits, ids, mask, 1)
    predictions2, targets2 = shifted(logits, ids, mask, 2)

    torch.testing.assert_close(predictions1, logits[:, 0, :])
    assert targets1.tolist() == [2]
    assert predictions2.shape == (0, 3)
    assert targets2.shape == (0,)


@pytest.mark.parametrize("bad_k", [0, -1, 1.0, True, "1", None])
def test_invalid_k_rejected(bad_k):
    ids = torch.tensor([[1, 2, 3]])
    with pytest.raises(ValueError):
        shifted(torch.zeros(1, 3, 5), ids, torch.ones_like(ids), bad_k)


def test_shape_validation():
    ids = torch.tensor([[1, 2, 3]])
    mask = torch.ones_like(ids)
    with pytest.raises(ValueError):
        shifted(torch.zeros(3, 5), ids, mask, 1)            # logits not 3-D
    with pytest.raises(ValueError, match="ids and mask must have shape"):
        shifted(torch.zeros(1, 3, 5), ids.squeeze(0), mask, 1)
    with pytest.raises(ValueError, match="ids and mask must have shape"):
        shifted(torch.zeros(1, 3, 5), ids, mask.unsqueeze(0), 1)
    with pytest.raises(ValueError):
        shifted(torch.zeros(1, 3, 5), ids, mask[:, :2], 1)  # ids/mask differ
    with pytest.raises(ValueError):
        shifted(torch.zeros(1, 4, 5), ids, mask, 1)         # T mismatch
