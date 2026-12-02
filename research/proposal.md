# Proposal and Experiment Design (Issues 14–15)

**Branch:** `feature/research-s4` | **Prepared:** 2 December 2026 | **Status:** draft for team review

The proposed schedule is a **team design choice, not a proven result**. Nothing in this document reports an Improved MTP measurement. Items that still need code or runs are marked *Pending*.

---

## 1. Proposal in one paragraph

Standard MTP trains with a fixed loss `L = L1 + 0.5·L2`. We propose **scheduled auxiliary loss weighting**: the weight on the +2 head rises linearly with training progress, so the model prioritizes next-token learning early and increases auxiliary supervision later. The schedule depends only on the update index (open-loop). It is **not** gradient-adaptive and uses no extra backward pass.

## 2. Motivation from our Phase 1 results

Measured on the shared evaluator (validation split, 1,931 blocks, 245,237 target tokens, one run per model, seed 42):

| Metric | Base NTP | Standard MTP | Difference |
|---|---:|---:|---:|
| Validation perplexity | 40.46 | 42.57 | +2.10 (+5.2%) |
| Validation loss (nats/token) | 3.7004 | 3.7511 | +0.0507 |
| Top-1 accuracy | 35.46% | 35.11% | −0.35 pp |
| Training time | 104.3 s | 158.7 s | +54.4 s |
| Peak allocated GPU memory | 1.93 GiB | 2.73 GiB | +0.80 GiB |
| Parameters | 81.9M | 120.5M | +38.6M |

Standard MTP is slightly worse on next-token quality in this single pair of runs. This is a descriptive observation only, since there is no seed variance estimate.

One observation motivates the schedule. The +2 head is newly initialized, while head 1 is the pretrained language-model head. Early in training the new head's loss can be much larger than the head-1 loss. The recorded average training loss (8.09 for MTP against 3.88 for NTP) is consistent with a large head-2 term for much of the run, but **per-head losses were not logged, so this cannot be confirmed from the existing records**. If the large early head-2 gradient disturbs the pretrained backbone, a small early weight would protect it. This is a hypothesis to test, not an established mechanism.

## 3. Method

### 3.1 Definition

```
Standard MTP :  L = L1 + 0.5 · L2
Improved MTP :  L = L1 + λ(t) · L2
λ(t) = 0.1 + 0.8 · t / (N − 1),   t = 0, 1, …, N − 1,   N = 500
```

- `λ(0) = 0.1` and `λ(499) = 0.9`.
- The mean of λ over the 500 updates is exactly 0.5, the same average auxiliary weight as the standard setting. The schedule changes *when* the weight is applied, not the average amount. (Verified numerically.)
- Head 1 weight stays 1.0. Architecture, parameters and per-step compute are identical to Standard MTP.

### 3.2 Implementation rules

1. **`t` is the successful optimizer-update index.** It starts at 0 and advances only after an optimizer update that was not skipped by the FP16 grad scaler. A skipped update retries the same `t` and the same λ.
2. **λ is constant within one accumulation window.** Compute it once when a window of 4 micro-batches begins and reuse it for all 4. Keep the existing division by the accumulation step count.
3. **Evaluation is unchanged:** head 1 only, same evaluator, no weighting involved.
4. **Log λ(t)** with every logged step, and log `L1` and `L2` separately.

### 3.3 Implementation sketch (not yet added to the repository)

```python
def aux_weight(update_idx, total_updates=500, start=0.1, end=0.9):
    """lambda(t) = start + (end - start) * t / (N - 1); t = successful update index."""
    if total_updates < 2:
        raise ValueError("total_updates must be at least 2")
    t = min(max(update_idx, 0), total_updates - 1)
    return start + (end - start) * t / (total_updates - 1)

# in the training loop, at the start of each accumulation window
# (micro_steps % accumulation_steps == 0):
#     lam = aux_weight(successful_updates)
# and for every micro-batch in that window:
#     loss = mtp_loss(outputs, ids, mask, loss_weights=(1.0, lam))
```

The existing `mtp_loss(..., loss_weights=(w1, w2))` already accepts per-call weights, so no change to `models/mtp/loss.py` is required.

## 4. Hypothesis and declared target metric

- **Hypothesis (H1).** Increasing the auxiliary weight from 0.1 to 0.9 gives lower head-1 validation perplexity than the fixed 0.5 weight, under an identical 500-update budget.
- **Target metric, declared before any Phase 2 run:** validation perplexity of head 1 on the shared 1,931-block validation split (lower is better).
- **Decision rule, declared in advance:**
  - H1 is **supported** if the mean validation perplexity of Improved MTP is lower than that of Standard MTP *and* the gap is larger than the seed-to-seed spread measured for Standard MTP.
  - Otherwise H1 is reported as **not supported** (including when results are inconclusive).
  - Comparison with NTP is reported separately. A win over Standard MTP that still loses to NTP is described as "narrows the gap", not "beats the baseline".
- With a single seed, any difference is **indicative only**.

## 5. Phase 2 experiment design

### 5.1 Arms

| Arm | Model | Auxiliary weight on head 2 | Purpose |
|---|---|---|---|
| A | NTP | none | Baseline (existing seed-42 result) |
| B | Standard MTP | 0.5 constant | Reference (existing seed-42 result) |
| C | **Improved MTP** | 0.1 → 0.9 linear | Proposed method |
| D | Ablation 1: reverse schedule | 0.9 → 0.1 linear | Tests whether the *order* matters (same mean weight 0.5 as B and C) |
| E | Ablation 2: constant 0.1 | 0.1 constant | Tests whether a low weight alone explains any gain (mean weight 0.1, in addition to the standard 0.5 in arm B) |

Arms D and E are the two focused ablations. Arm D is mean-matched to C, so it isolates ordering. Arm E is **not** mean-matched (mean 0.1), so it can show that a small weight helps but cannot by itself separate ordering from amount; read E and D together.

### 5.2 What is held identical across all arms

Starting policy (the same pretrained `distilbert/distilgpt2` snapshot), data splits and block construction, tokenizer, evaluator (`evaluation/evaluate.py`, FP32), 500 successful updates, batch size 4 x 4 accumulation (effective 16), AdamW, learning rate 5e-5, weight decay 0.01, FP16, sequence length 128. For a given seed, the data order and the head-2 initialization are the same across arms B to E.

Only λ(t) differs between B, C, D and E.

### 5.3 Metrics

| Group | Metric | Notes |
|---|---|---|
| Primary (declared) | Head-1 validation perplexity | Also report validation loss |
| Secondary | Top-1 accuracy (head 1) | Already in the evaluator |
| **Additional, relevant to MTP** | **Head-2 (+2) validation cross-entropy and top-1 accuracy** | Shows whether the auxiliary objective was learned; *Pending: evaluator extension* |
| Test | Perplexity, loss, accuracy on the 2,213-block test split | Report once per final configuration; no model selection on test; *Pending: evaluator currently scores validation only* |
| Cost | Wall-clock training time, peak allocated GPU memory, parameter count | Same definitions as the existing comparison |
| Diagnostics | L1 and L2 curves, λ(t), skipped-update count | *Pending: not logged today* |

### 5.4 Seeds and budget

- **Plan:** 3 seeds (42, 43, 44) per arm, reported as mean ± standard deviation with per-seed values. Report single-seed results as indicative if fewer runs finish.
- **Estimated GPU time** from recorded Phase 1 times (a rough planning figure that excludes data loading and evaluation): NTP ≈ 104 s, each MTP-type arm ≈ 159 s, so one seed of all five arms ≈ 12 minutes and three seeds ≈ 37 minutes on a T4.
- The existing seed-42 runs for arms A and B can be reused because their training code is unchanged. One caveat: `results/comparison.md` lists the producing revision of the Standard MTP run as unconfirmed; if it cannot be confirmed, rerun arm B with the current code. Seeds 43 and 44 need a seed argument that the trainers do not have yet (the seed is currently read from the shared config).

### 5.5 Interpreting outcomes

| Outcome | Reading |
|---|---|
| C < B, and D ≥ C | Supports H1 and the ordering explanation |
| C < B, but D ≤ C | Gain is not explained by ordering; report honestly |
| E ≤ C | A small constant weight is as good or better; scheduling adds nothing |
| C ≈ B (within seed spread) | Inconclusive; report as a negative result |
| C > B | Schedule hurts; report and discuss (for example the 0.9 endpoint) |

## 6. Parameter and compute differences to discuss in the paper

- **Parameters.** NTP has 81.9M parameters. All MTP arms have 120.5M: the +2 head is an untied 768 x 50,257 matrix (38,597,376 parameters). The comparison with NTP is **not parameter-matched**, unlike the comparisons in Gloeckle et al.
- **Compute and memory.** In Phase 1, MTP took 52% longer and used 41% more peak allocated memory than NTP. Improved MTP changes only a scalar, so arms B to E should cost about the same; any difference between them is run-to-run noise to be reported, not an effect of the schedule.
- **Evaluation cost** is identical, since only head 1 is scored.

## 7. Risks and negative results to report

- The schedule ends at 0.9, above the standard 0.5. Late heavy auxiliary weight could hurt head-1 perplexity.
- Short budget (500 updates, constant learning rate, about 1.03M input tokens) and a small dataset. Effects may be within noise.
- Fine-tuning a pretrained model with a new head is the setting where Gloeckle et al. saw no significant gain (Llama 2, Table S6).
- FP16 skipped updates occurred once per run in Phase 1; they must be counted and reported.
- Perplexity is not the metric on which MTP gains are usually claimed. The +2 head metric and generation-style checks (if time allows) give a fuller picture.

All outcomes, including no improvement, will be reported.

## 8. Work still required (not done in this branch)

| Item | Suggested owner (per README roles) | Status |
|---|---|---|
| Add `aux_weight` and a `--schedule` option (standard / linear / reverse / constant) to `train_mtp.py`, with unit tests: endpoints, monotonic, constant within accumulation, unchanged on a skipped update | Student 2 | Pending |
| Add `--seed`; log λ(t), L1 and L2 | Students 1 and 2 | Pending |
| Extend evaluator: `--split test`, head-2 metrics | Student 3 | Pending |
| Run arms C, D, E (and seeds 43, 44 for A and B) on a T4 | Students 1 and 2 | Pending |
| Update `results/comparison.md` for all arms; insert numbers into the paper | Students 3 and 4 | Pending |

## 9. References

See `research/references.md` for the verified sources: Gloeckle et al. 2024, Chen et al. 2018 (GradNorm) and Kendall et al. 2018.
