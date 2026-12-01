# Student 3 test results for Issue #9

Ran on December 1, 2026, on `feature/evaluation-s3` at `b05308e`, with the local test changes applied for the final runs. The Windows CPU environment used Python 3.13.2, pytest 9.2.0, and PyTorch 2.14.1+cpu.

## Commands

```powershell
$env:PYTHONDONTWRITEBYTECODE = '1'
$env:HF_HUB_OFFLINE = '1'
$env:HF_DATASETS_OFFLINE = '1'

# Initial baseline, before the test changes
$env:PYTEST_ADDOPTS = '-p no:cacheprovider'
.\.venv\Scripts\python.exe -m pytest tests/test_shifting.py tests/test_masking.py -v --tb=short

# Final Issue #9 run
Remove-Item Env:PYTEST_ADDOPTS -ErrorAction SilentlyContinue
.\.venv\Scripts\python.exe -m pytest tests/test_shifting.py tests/test_masking.py -v --tb=short -p no:cacheprovider

# Repository suite with the optimizer-based case deselected
$pytestScratch = '.venv/pytest-student3-' + [guid]::NewGuid().ToString('N')
$env:PYTEST_ADDOPTS = "--basetemp=$pytestScratch --deselect=tests/test_gradients.py::test_loss_decreases_on_tiny_overfit"
.\.venv\Scripts\python.exe -m pytest tests/ -v --tb=short -p no:cacheprovider
```

## Results

| Run | Collected | Executed | Passed | Failed | Skipped | Errors | Deselected | Warnings | Pytest time |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Initial Issue #9 baseline | 20 | 20 | 20 | 0 | 0 | 0 | 0 | 0 | 0.17 s |
| Final Issue #9 run | 25 | 25 | 25 | 0 | 0 | 0 | 0 | 0 | 1.11 s |
| Repository suite | 34 | 33 | 33 | 0 | 0 | 0 | 1 | 0 | 6.23 s |

## Added coverage

- For offsets `+1` and `+2`, two batch rows contribute unequal numbers of valid pairs and have different per-pair losses. The expected value is the sum of cross-entropy across the valid pairs divided by their total count. Out-of-vocabulary IDs at masked target positions are excluded.
- A fully masked three-token input produces empty predictions and targets and zero loss with finite logits at both offsets.
- A two-token input pairs the first position's logits with the second token for `+1` and yields empty outputs for `+2`.
- The existing shape test checks incorrect `ids` and `mask` ranks independently.

## Limitations and observations

- The existing tiny overfit test was deselected because it performs 30 optimizer updates. No pretrained model or dataset was downloaded.
- The finite-logit tests pass. By inspection, the empty-loss fallback in `models/mtp/loss.py` can return `NaN` when all pairs are masked and any logits are non-finite. The expected behavior for that input remains open. This observation has no regression test or implementation change in this work.

## Issue #10 gradient-flow results

Ran in the same Windows CPU environment on December 1, 2026.

### Commands

```powershell
$env:PYTHONDONTWRITEBYTECODE = '1'
$env:HF_HUB_OFFLINE = '1'
$env:HF_DATASETS_OFFLINE = '1'
.\.venv\Scripts\python.exe -m pytest tests/test_gradients.py -v --tb=short -p no:cacheprovider
.\.venv\Scripts\python.exe -m pytest tests/ -v --tb=short -p no:cacheprovider
```

The runner set `PYTEST_ADDOPTS` only to direct checkpoint scratch files to a temporary directory under `.venv` and removed that directory after each run. No tests were deselected.

### Results

| Run | Collected | Executed | Passed | Failed | Skipped | Errors | Deselected | Warnings | Pytest time |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Initial Issue #10 baseline | 9 | 9 | 9 | 0 | 0 | 0 | 0 | 0 | 6.11 s |
| Final Issue #10 run | 10 | 10 | 10 | 0 | 0 | 0 | 0 | 0 | 49.41 s |
| Final full repository suite | 35 | 35 | 35 | 0 | 0 | 0 | 0 | 0 | 6.67 s |

### Added coverage and limitations

- The combined-loss test checks for present, finite, nonzero gradients on the attention projection in every tiny transformer block and on both prediction-head weights.
- Each isolated-loss test retains both output tensors. The selected logits receive finite, nonzero gradients, and the unused logits have no gradient. The tied primary weight can still receive gradients through the input embedding during auxiliary-only backpropagation.
- With two tokens, the primary head has one valid target and the auxiliary head has none. The combined loss stays finite, the backbone and primary path receive valid gradients, and the auxiliary projection has no nonzero gradient.
- The unchanged 30-update synthetic overfit test passed in both final runs. No pretrained model or dataset was downloaded.
- Coverage uses the tiny CPU fixture and representative attention weights. The previously documented non-finite-logit empty-loss behavior remains outside these tests.

## Issue #11 unified evaluation

Implemented on `feature/evaluation-s3` at `b05308e` and verified offline on December 1, 2026. The Windows CPU environment used Python 3.13.2, pytest 9.2.0, and PyTorch 2.14.1+cpu.

### Evaluation and checkpoint checks

- The evaluator streams only the configured WikiText-2 validation split, reuses the shared tokenizer and block builder, and fingerprints the ordered token, mask, and label blocks. Both models use the same blocks, batch size, device, and FP32 precision with autocast disabled.
- NTP uses a local Hugging Face directory containing `model.safetensors`. Loading checks for missing, unexpected, and mismatched weights, then verifies GPT-2 dimensions and tied embeddings.
- MTP uses the verified local NTP directory to initialize the existing constructor. The `model.pt` tensor state loads on CPU with `weights_only=True` and replaces every parameter under `strict=True`. The loader checks backbone configuration, tied checkpoint entries, auxiliary projection shape, and both output tensors. Both saved tokenizers must agree.
- Scoring pairs primary logits at position `t` with labels at `t + 1`. It excludes pairs when either attention-mask endpoint is zero or the target label is `-100`. An out-of-range scored label is an error. NTP supplies `.logits` and MTP supplies Head 1.
- Validation loss is summed cross-entropy divided by the number of valid targets. Perplexity is the exponential of that mean, and top-1 accuracy is the number of correct predictions divided by the same valid-target count. The evaluator uses evaluation and inference modes.
- Empty validation, zero valid targets, invalid data, non-finite scored logits or loss, and perplexity overflow produce errors. Results are written atomically after the requested runs complete and include checkpoint, tokenizer, and block fingerprints.

### Offline commands and results

```powershell
$env:PYTHONDONTWRITEBYTECODE = '1'
$env:HF_HUB_OFFLINE = '1'
$env:HF_DATASETS_OFFLINE = '1'
.\.venv\Scripts\python.exe -m pytest tests/test_evaluate.py -v --tb=short -p no:cacheprovider
.\.venv\Scripts\python.exe -m pytest tests/ -v --tb=short -p no:cacheprovider
.\.venv\Scripts\python.exe -B -m evaluation.evaluate --help
```

The pytest runner used `PYTEST_ADDOPTS` only to place scratch files under a temporary `.venv` directory, which it removed after each run.

| Run | Collected | Passed | Failed | Skipped | Errors | Deselected | Warnings | Pytest time |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Evaluator suite | 24 | 24 | 0 | 0 | 0 | 0 | 0 | 17.97 s |
| Full repository suite | 59 | 59 | 0 | 0 | 0 | 0 | 0 | 20.10 s |

The full suite includes the approved tiny 30-update overfit test. The evaluator tests use synthetic tensors, stubbed validation data, and locally generated tiny checkpoints. No pretrained models, datasets, or trained checkpoint weights were downloaded.

### CLI and final-run prerequisites

`--model` accepts `both` (the default), `ntp`, or `mtp`. `--ntp-checkpoint` is required in every mode because MTP uses the verified local NTP directory as its bootstrap. `--mtp-checkpoint` is required for `both` and `mtp`. `--config` defaults to `configs/shared_config.yaml`. `--device` defaults to `auto` and accepts `cpu`, `cuda`, or a CUDA device such as `cuda:0`. `--dataset-revision` optionally pins the dataset. `--output` defaults to `results/evaluation_metrics.json` for paired runs. A single-model run requires a separate explicit output path.

Run the paired command in Colab after approval and staging the final checkpoint directories.

```bash
python -m evaluation.evaluate --model both --ntp-checkpoint /content/checkpoints/base_ntp --mtp-checkpoint /content/checkpoints/standard_mtp --device cuda --output results/evaluation_metrics.json
```

- Verify Drive access, stage both final checkpoints, and confirm that the Colab runtime has a T4 and compatible CUDA and package versions. The offline suite verifies CPU execution. CUDA and the actual checkpoint and tokenizer contents remain unverified.
- Expect 1,931 validation blocks and 245,237 valid next-token targets from the recorded dataset setup. These counts are sanity checks for the real run. The evaluator computes the counts and metrics from its inputs.
- The recorded MTP training revision `9993823` contains placeholder model and training files. Confirm the producing revision or notebook with Student 2.
- `results/evaluation_metrics.json` has not been created. It is reserved for the successful paired evaluation of the actual artifacts.

### Final Colab evaluation evidence

On December 1, 2026, the reported Colab run completed all 11 handoff cells after substituting `virtualenv` for the built-in `venv`. The downloaded [evaluation_metrics.json](../evaluation_metrics.json) passed schema and value checks and was imported byte for byte. Its SHA-256 is f3272e1ed820ecb6e8fae07fad43262545fee517b1d2e8936468df3520136d4e.

Both final checkpoints were evaluated in FP32 on a Tesla T4 (`cuda:0`) using the same Salesforce/wikitext, wikitext-2-raw-v1 validation blocks. There were 1,931 blocks of length 128, batch size 4, and 245,237 valid targets per model. The JSON records Python 3.13.16, PyTorch 2.14.1+cu130, Transformers 5.22.1, Datasets 4.8.5, and CUDA 13.0.

| Model | Validation loss | Perplexity | Top-1 accuracy | Valid targets |
|---|---:|---:|---:|---:|
| Base NTP | 3.700431005063151 | 40.4647411104313 | 0.35457944763636806 | 245,237 |
| Standard MTP | 3.751104602006331 | 42.56807682306091 | 0.3511052573632853 | 245,237 |

Base NTP exactly reproduced all four evaluation values and the validation block count in Student 1's [committed baseline](../base_ntp_metrics.json).

#### Reproducibility notes

- The actual MTP training revision remains unconfirmed. The reported revision `9993823` contains placeholder MTP model and trainer files.
- The exact WikiText revision was unpinned. The SHA-256 of the ordered validation blocks is 1ecbc24fcfb8b65874c2e784624d02b31898685adfc6794b224970c7ad91f318.
- The Colab handoff reported matching Drive-to-local hashes. Independent publisher hashes were unavailable for one or both checkpoints. The JSON records 479d564a0705177d90b01c03cd28f56676f87063a4a050bed3a5a39ae2517513 for the NTP weights and 0b4f28530d9bdc1f41c81894775109795f6017536ed965aaf374e20174de53f8 for the MTP weights.
- The built-in `venv` failed at `ensurepip` in Colab. The run used `virtualenv` to create its isolated environment.

## Issue #12 comparison and analysis

Completed the Issue #12 checks on December 1, 2026, on `feature/evaluation-s3` at `b05308e`. The offline comparison uses the paired evaluation JSON for validation metrics and the two original final training summaries for time and peak allocated memory. It rejects pilot, malformed, non-finite, and inconsistent input records. It reports unavailable provenance fields separately from the verified recorded settings and counts.

### Commands

```powershell
$env:PYTHONDONTWRITEBYTECODE = '1'
$env:HF_HUB_OFFLINE = '1'
$env:HF_DATASETS_OFFLINE = '1'
.\.venv\Scripts\python.exe -m pytest tests/test_compare.py -v --tb=short -p no:cacheprovider
.\.venv\Scripts\python.exe -m evaluation.compare
.\.venv\Scripts\python.exe -m pytest tests/ -v --tb=short -p no:cacheprovider
git diff --check
```

Temporary pytest and Matplotlib files were kept under the ignored `.venv` and removed after the run.

| Final run | Collected | Passed | Failed | Skipped | Errors | Deselected | Warnings | Pytest time |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Comparison tests | 27 | 27 | 0 | 0 | 0 | 0 | 0 | 13.81 s |
| Full repository suite | 86 | 86 | 0 | 0 | 0 | 0 | 0 | 78.81 s |

The complete suite included the approved tiny 30-update synthetic overfit test. The initial figure run reported a Matplotlib font fallback. The final generation used the supported weight and emitted no font warning. `git diff --check` passed. Git reported its Windows LF-to-CRLF checkout notice for the deterministic LF CSV.

### Artifact verification

- Independently checked all five CSV rows against the inputs, including units, metric directions, signed differences, relative differences, percentage points, and source references. Inspected both PNGs for readability, clipping, and zero-based axes. [CSV](../metrics.csv) ? [Validation figure](../figures/validation_metrics.png) ? [Training cost figure](../figures/training_cost.png)
- The 921-byte final MTP training summary was imported unchanged. SHA-256 `c854502c1abe2a5db700d8b1ab45b84a054d8f6f16a829ebc14da0b493dfd67d`. [Imported final MTP record](../standard_mtp_metrics.json)
- Paired evaluation JSON retained SHA-256 `f3272e1ed820ecb6e8fae07fad43262545fee517b1d2e8936468df3520136d4e`. Student 1's metrics, logs, and existing figure and the completed Issue #9?11 implementation and test files retained their pre-comparison hashes. [Paired evaluation JSON](../evaluation_metrics.json)
- The comparison documentation records the training budgets, source definitions, results, open team actions, and experimental limitations. No trained weights or datasets were fetched, and the comparison did not rerun either model. [Comparison analysis](../comparison.md)

## Pre-submission reproducibility clarification

The Issue #11 CLI and final-run prerequisites section above records the pre-Colab plan. Its statements about pending CUDA and checkpoint verification and the missing output describe that earlier state. The subsequent final Colab section records the successful paired FP32 Tesla T4 run and the byte-for-byte import into `results/evaluation_metrics.json`. The historical test and evaluation entries have been preserved.

The [reproduction guide](../comparison.md#reproducing-the-student-3-workflow) now lists the verified Windows CPU package pins and offline test command, the separate Colab CUDA command with both required checkpoints, the `virtualenv` workaround, and the comparison command and output paths. The full repository evidence remains 86/86 passing. The pre-submission step changes documentation and Git attributes only.
