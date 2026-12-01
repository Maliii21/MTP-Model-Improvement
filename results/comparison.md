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

In this run, NTP's lower cross-entropy means it assigned a higher geometric mean probability to the observed next tokens. MTP's perplexity was 5.20% higher, consistent with the exponential mapping from loss. NTP also predicted the correct next token 0.3474 percentage points more often. MTP took 54.40 seconds longer and used 0.796 GiB more peak allocated memory at the same recorded input-token and optimizer budget. Its second vocabulary projection and auxiliary loss add work and parameters. The measurements establish the cost for the full training run. Per-operation costs were outside the measurement.

## Reproducibility and handover

### Team action items

- Review and integrate the fixture rename in PR #21. Student 3's branch already includes it. [PR #21](https://github.com/Maliii21/MTP-Model-Improvement/pull/21)
- Ask Student 2 to identify the producing MTP revision or notebook. The environment record points to `9993823`, where the MTP model and trainer are placeholders. Confirm the historical pretrained snapshot and training data order if records are available, and retain any publisher checkpoint hashes the producers can supply. [MTP environment](https://drive.google.com/file/d/1e891nYJhGOC2Wzk7iqwIb8BtKjHDW2VD/view) · [Recorded revision](https://github.com/Maliii21/MTP-Model-Improvement/commit/999382395e71eae06bc21a9e3df4db6f8d7ab178)
- Confirm the intended behavior of the previously documented MTP empty-loss edge case with the model owner. The fallback can return `NaN` when there are no valid pairs and logits are non-finite. The evaluator handles non-finite scored values explicitly. [MTP loss](../models/mtp/loss.py#L80)

### Experimental limitations and operational notes

- The WikiText dataset revision was unpinned. The shared validation blocks have SHA-256 `1ecbc24fcfb8b65874c2e784624d02b31898685adfc6794b224970c7ad91f318`. The exact historical training fingerprint and sample order and the exact original pretrained snapshot remain unconfirmed.
- Drive-to-local checkpoint hashes matched during evaluation. Independent publisher hashes were unavailable for one or both weight files.
- There was one run per model. Variation across seeds is unknown. The two training sessions report the same GPU class, and GPU load and host conditions were not recorded. The timing boundaries are supported by the checked-in code and final records, with MTP's producing revision still open.
- Colab's built-in `venv` failed at `ensurepip`, so the successful evaluator run used `virtualenv`. [Student 3 evidence](logs/student3_tests.md)

## Conclusion

With the recorded budgets and shared evaluator, Base NTP had slightly better next-token quality and lower training cost in this pair of runs. The single-run design supports a descriptive comparison. It provides no statistical significance estimate or evidence of general superiority. A later experiment can test whether dynamic auxiliary-loss weighting narrows the quality gap under the same budget. Retaining the validation protocol and reporting time and memory alongside perplexity would show whether a quality gain justifies the auxiliary head's cost.

## Reproducing the Student 3 workflow

### Windows CPU tests

Use 64-bit Python 3.13.2. From the repository root in PowerShell, set `$basePython` to your Python 3.13.2 executable. Run this setup on a fresh checkout. The commands pin the verified local versions, including the CPU-only PyTorch wheel and the packages imported by the evaluator, comparison script, and tests.

```powershell
$basePython = 'C:\Path\To\Python313\python.exe'  # Replace with the installed 3.13.2 interpreter
& $basePython -c "import struct, sys; assert sys.version_info[:3] == (3, 13, 2) and struct.calcsize('P') == 8; print(sys.version)"
if ($LASTEXITCODE -ne 0) { throw 'Python 3.13.2 (64-bit) is required for this setup' }
& $basePython -m venv .venv
if ($LASTEXITCODE -ne 0) { throw 'Virtual environment creation failed' }
$venvPython = '.\.venv\Scripts\python.exe'

& $venvPython -m pip install --only-binary=:all: --index-url https://pypi.org/simple 'pip==26.3'
& $venvPython -m pip install --only-binary=:all: --index-url https://download.pytorch.org/whl/cpu 'torch==2.14.1+cpu'
& $venvPython -m pip install --only-binary=:all: --index-url https://pypi.org/simple `
    'transformers==5.22.1' 'datasets==4.8.5' 'PyYAML==6.0.3' 'numpy==2.4.6' `
    'pytest==9.2.0' 'matplotlib==3.11.2' 'safetensors==0.8.0' 'tokenizers==0.23.3' `
    'Pillow==13.0.0' 'huggingface-hub==1.33.0'
& $venvPython -m pip check

$env:PYTHONDONTWRITEBYTECODE = '1'
$env:HF_HUB_OFFLINE = '1'
$env:HF_DATASETS_OFFLINE = '1'
& $venvPython -m pytest tests/ -v --tb=short -p no:cacheprovider
```

The offline tests exercise synthetic inputs and tiny local checkpoints, including the 30-update overfit test. The recorded full run collected and passed 86 cases. [Test evidence](logs/student3_tests.md)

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

The comparison reads the paired evaluation JSON and both original final training summaries. It can run locally without checkpoints, dataset access, or CUDA. From the repository root, direct a reviewer run to the ignored `.venv` folder to preserve the submitted artifacts.

```powershell
.\.venv\Scripts\python.exe -m evaluation.compare --evaluation results/evaluation_metrics.json `
    --ntp-metrics results/base_ntp_metrics.json --mtp-metrics results/standard_mtp_metrics.json `
    --csv .venv/reproduced/metrics.csv --figures-dir .venv/reproduced/figures
```

Expected outputs are a five-row `metrics.csv`, `validation_metrics.png`, and `training_cost.png`. With default arguments, the CSV goes to `results/metrics.csv` and both figures go to `results/figures/`. The submitted analysis and test log document the verified run. Git attributes preserve the two imported JSON files byte for byte and keep the comparison CSV on LF line endings.

### Shared documentation handover

The shared README refers readers to a blank `requirements.txt`, shows an evaluator example without the required checkpoint arguments, and still lists results as pending. The team can update those shared files using the verified setup and results above.
