# Base NTP and Standard MTP comparison

## Objective

Compare next-token validation quality and recorded training cost for the two final runs on a Tesla T4. The comparison uses the shared FP32 evaluator for both models and the original training records for time and memory. [Issue #12](https://github.com/Maliii21/MTP-Model-Improvement/issues/12)

## Setup and training budget

Both records identify `distilbert/distilgpt2`, seed 42, 128-token blocks, a microbatch of 4, four gradient accumulation steps, an effective batch size of 16, AdamW, a learning rate of `5e-5`, and CUDA FP16 training. The reported GPU was a Tesla T4 in both sessions. The NTP trainer and shared config set weight decay to `0.01`, and the MTP final metrics explicitly record that value. NTP's metrics file omits the weight-decay field. The saved backbone configs are byte-identical. The checked-in implementations load the original pretrained backbone, and Standard MTP adds a separately initialized `+2` head with loss weight `0.5`. [Shared config](../configs/shared_config.yaml) · [NTP trainer](../training/train_ntp.py) · [MTP trainer](../training/train_mtp.py) · [MTP environment](https://drive.google.com/file/d/1e891nYJhGOC2Wzk7iqwIb8BtKjHDW2VD/view)

| Recorded budget | Base NTP | Standard MTP |
|---|---:|---:|
| Successful optimizer updates | 500 | 500 |
| Skipped optimizer updates | 1 | 1 |
| Microsteps | 2,004 | 2,004 |
| Processed input tokens | 1,026,048 | 1,026,048 |

The microstep counts reconcile as `(500 + 1) × 4 = 2,004`, and the input token counts as `2,004 × 4 × 128 = 1,026,048`. These counts include the work performed before the skipped optimizer update. The two runs processed the same number of input tokens. MTP also supervises the `+2` prediction objective, so it has additional supervised target pairs. The independent evaluator verified tokenizer equivalence and scored the same 1,931 validation blocks and 245,237 valid next-token targets per model on the official WikiText-2 `wikitext-2-raw-v1` validation split. [Data pipeline](../data/data_pipeline.py) · [Tokenization](../data/tokenization.py) · [Paired evaluation](evaluation_metrics.json)

## Measurements and sources

- Validation loss is the mean next-token cross-entropy in nats per valid token. Perplexity is the exponential of that mean. Top-1 accuracy is the share of valid targets predicted correctly. The shared evaluator uses NTP logits and MTP Head 1 logits, and excludes masked source or target positions and ignored labels. [Evaluation JSON](evaluation_metrics.json)
- Training time is elapsed wall-clock time in seconds. The checked-in trainers start timing after model, data-loader, and optimizer setup and an initial CUDA synchronization. They stop after synchronizing the final training work, before validation and checkpoint saving. The measured interval includes training-loop data transfer and logging. [NTP timing code](../training/train_ntp.py#L149) · [MTP timing code](../training/train_mtp.py#L334)
- Peak GPU memory is the peak PyTorch-allocated tensor memory since the post-setup reset, reported in GiB using bytes divided by `1024³`. The measurement includes live allocations at reset. Reserved allocator memory and device-wide usage are outside this measurement. [NTP memory code](../training/train_ntp.py#L263) · [MTP memory code](../training/train_mtp.py#L557)
- The training cost values come from the original final summaries. The 921-byte MTP file was imported unchanged after matching the checkpoint-folder copy and the backup. Its SHA-256 is `c854502c1abe2a5db700d8b1ab45b84a054d8f6f16a829ebc14da0b493dfd67d`. [NTP final metrics](base_ntp_metrics.json) · [MTP final metrics](standard_mtp_metrics.json) · [Original MTP Drive record](https://drive.google.com/file/d/1t6mrfLC-465dS9EPK9LorAPhiAHLZ_iK/view)

## Results

Signed differences are MTP minus NTP. Relative differences divide that change by the NTP value. The table displays rounded differences calculated from the full source precision. [Full comparison CSV](metrics.csv) · [Validation figure](figures/validation_metrics.png) · [Training cost figure](figures/training_cost.png)

| Metric | Base NTP | Standard MTP | Difference (MTP − NTP) | Relative difference | Better |
|---|---:|---:|---:|---:|---|
| Validation loss (nats/token) | 3.700431005063151 | 3.751104602006331 | +0.050674 | +1.37% | Lower |
| Perplexity | 40.4647411104313 | 42.56807682306091 | +2.103336 | +5.20% | Lower |
| Top-1 accuracy | 35.457944763636806% | 35.11052573632853% | −0.347419 pp | −0.98% | Higher |
| Training time (s) | 104.33335588099999 | 158.7342786129998 | +54.400923 s | +52.14% | Lower |
| Peak allocated GPU memory (GiB) | 1.933581829071045 | 2.729666233062744 | +0.796084 GiB | +41.17% | Lower |

### Additional NTP training-budget verification

Six dedicated unit tests were added to verify the NTP
training-budget resolution, including the default training
budget, pilot mode, explicit overrides, and invalid values.

- Dedicated tests: 6 passed in 17.87 seconds.
- Full test suite: 97 passed in 12.84 seconds.
- Failed tests: 0.

These tests do not require dataset downloads, pretrained
model loading, or GPU training.

The original Phase 1 experimental results remain unchanged.

In this run, NTP's lower cross-entropy means it assigned a higher geometric mean probability to the observed next tokens. MTP's perplexity was 5.20% higher, consistent with the exponential mapping from loss. NTP also predicted the correct next token 0.3474 percentage points more often. MTP took 54.40 seconds longer and used 0.796 GiB more peak allocated memory at the same recorded input-token and optimizer budget. Its second vocabulary projection and auxiliary loss add work and parameters. The measurements establish the cost for the full training run. Per-operation costs were outside the measurement.

## Reproducibility and handover

### Team action items

- **Completed:** The pytest fixture integration is present in the current repository.
- **Completed:** The MTP empty-target loss now rejects non-finite logits explicitly. The corresponding unit tests pass.
- **Completed:** All 91 existing unit tests passed on Windows using Python 3.13.1 and PyTorch 2.14.1+cpu.
- **Completed:** The comparison CSV was reproduced with an identical SHA-256 hash, and both comparison figures were regenerated.
- **Pending:** Confirm the original Standard MTP producing revision and the supporting provenance records.
- **Pending:** Verify access to both original model checkpoints and compare their recorded SHA-256 hashes.

### Experimental limitations and operational notes

- The WikiText dataset revision was unpinned. The shared validation blocks have SHA-256 `1ecbc24fcfb8b65874c2e784624d02b31898685adfc6794b224970c7ad91f318`. The exact historical training fingerprint and sample order and the exact original pretrained snapshot remain unconfirmed.
- Drive-to-local checkpoint hashes matched during evaluation. Independent publisher hashes were unavailable for one or both weight files.
- There was one run per model. Variation across seeds is unknown. The two training sessions report the same GPU class, and GPU load and host conditions were not recorded. The timing boundaries are supported by the checked-in code and final records, with MTP's producing revision still open.
- Colab's built-in `venv` failed at `ensurepip`, so the successful evaluator run used `virtualenv`. [Student 3 evidence](logs/student3_tests.md)

## Conclusion

With the recorded budgets and shared evaluator, Base NTP had slightly better next-token quality and lower training cost in this pair of runs. The single-run design supports a descriptive comparison. It provides no statistical significance estimate or evidence of general superiority. A later experiment can test whether scheduled auxiliary loss weighting narrows the quality gap under the same budget. Retaining the validation protocol and reporting time and memory alongside perplexity would show whether a quality gain justifies the auxiliary head's cost.

## Reproducing the Student 3 workflow

### Windows CPU tests

The current repository was successfully tested on Windows using Python 3.13.1, PyTorch 2.14.1+cpu, Transformers 5.22.1, Datasets 4.8.5, and Pytest 9.2.0.

From the repository root, create an isolated environment and install the pinned dependencies:

```powershell
py -3.13 -m venv .venv
.\.venv\Scripts\Activate.ps1

python -m pip install --upgrade pip
python -m pip install torch==2.14.1 --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements.txt
python -m pip check

python -m pytest tests/ -v
```

Verification performed on 15 December 2026:

| Check | Result |
|---|---|
| Dependency consistency | No broken requirements found |
| Tests collected | 91 |
| Tests passed | 91 |
| Tests failed | 0 |
| Initial test duration | 18.15 seconds |
| Test duration after NTP pilot fix | 18.08 seconds |

The tests cover target shifting, masking, weighted cross-entropy, gradient flow, checkpoint loading, evaluation, and comparison.

The earlier Student 3 test run of 86 cases remains documented in `logs/student3_tests.md` as historical evidence.

### Final evaluation on a Colab T4

The completed evaluation used Python 3.13.16, PyTorch 2.14.1+cu130, Transformers 5.22.1, Datasets 4.8.5, CUDA 13.0, and FP32 scoring. In that session, the built-in `venv` failed at `ensurepip`. The run used `virtualenv`. If reproducing the run, install `virtualenv` in the Colab runtime, create the environment with `python -m virtualenv /content/student3-evaluation-env`, and install compatible CUDA dependencies into it. Confirm the actual GPU, driver, Python, and package versions before using the staged final checkpoints. [Completed Colab evaluation evidence](logs/student3_tests.md#final-colab-evaluation-evidence)

From the repository root in Colab, substitute the actual local staging directories for the two checkpoint paths. The explicit output path preserves the verified JSON in the repository.

```bash
/content/student3-evaluation-env/bin/python -m evaluation.evaluate --model both \
  --ntp-checkpoint /content/checkpoints/base_ntp \
  --mtp-checkpoint /content/checkpoints/standard_mtp \
  --config configs/shared_config.yaml --device cuda:0 \
  --output /content/student3-evaluation-output/evaluation_metrics.json
```

The command writes a paired JSON only after both evaluations succeed. Check for 1,931 validation blocks and 245,237 valid targets for each model. The actual artifact in `results/evaluation_metrics.json` retains the SHA-256 recorded in the log. The WikiText revision was unpinned, so a future run should also compare the ordered block fingerprint. Use `--dataset-revision` only when the historical revision is confirmed. The outstanding provenance and single-run limitations are listed above. [Verified evaluation artifact](evaluation_metrics.json)

### Rebuild the comparison from the recorded metrics

The comparison script reads the paired evaluation JSON and the original final training summaries. It does not require GPU access, model checkpoints, or retraining.

Run from the repository root:

```powershell
python -m evaluation.compare --csv reproduced/metrics.csv --figures-dir reproduced/figures
```

Verify the generated CSV:

```powershell
Get-FileHash results/metrics.csv -Algorithm SHA256
Get-FileHash reproduced/metrics.csv -Algorithm SHA256
```

On 15 December 2026, both files produced the same SHA-256:

```text
EC4CB3B4A27524E8F41CC613FE80D80DD0B4A69A45EDB7495A0A697C30111CF6
```

The reproduced CSV was byte-identical to the original. Both comparison figures were also regenerated successfully.

Generated artifacts:

- `reproduced/metrics.csv`
- `reproduced/figures/validation_metrics.png`
- `reproduced/figures/training_cost.png`

The `reproduced/` directory is excluded from Git to protect the original submitted results.

Some historical training metadata fields remain unavailable, including the exact pretrained revision and training data fingerprint. These limitations are retained rather than filled retrospectively.

This verification establishes reproducibility of the comparison artifacts from the recorded metrics, not reproducibility of the original model training.

### Shared documentation handover

The repository now includes pinned dependencies, restored research paper files, and an updated local verification workflow.

Phase 2 will extend the training and evaluation pipelines to support scheduled auxiliary loss weighting, multiple seeds, test-split evaluation, per-head metrics, and isolated experiment outputs.

Historical Phase 1 results are preserved unchanged.