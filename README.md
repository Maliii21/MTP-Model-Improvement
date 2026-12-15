
# Multi-Token Prediction (MTP) Model Improvement

Course project for **Selected Topics in Artificial Intelligence (AIE417)** at Alamein International University.

This project investigates Multi-Token Prediction (MTP) on pretrained DistilGPT2 and evaluates scheduled auxiliary loss weighting as an improvement over standard two-head MTP.

An independent KV-cache inference optimization is also implemented and benchmarked as a bonus contribution.

## Project Status

- [x] Phase 1: NTP and standard MTP implementation and comparison.
- [x] Phase 2: Scheduled auxiliary loss weighting.
- [x] Two focused ablation studies.
- [x] Three-seed experiments and validation/test evaluation.
- [x] Experimental results and figures.
- [x] Final IEEE research paper.
- [x] Bonus: KV-cache implementation, benchmark, and working demo.
- [x] Final checkpoint sharing verification.
- [x] Main working model demonstration.
- [ ] Final presentation.
- [ ] Final team review and submission.

## Key Findings

- Improved MTP reduces mean validation perplexity by **0.865%** relative to standard MTP.
- The proposed improvement satisfies the pre-declared descriptive success criterion.
- Improved MTP achieves the strongest second-token prediction accuracy.
- Constant Low MTP achieves the best next-token perplexity among MTP configurations.
- Base NTP remains the strongest overall next-token model.
- The proposed schedule adds no parameters or peak training memory relative to standard MTP.
- KV caching achieves up to **1.202x mean inference speedup**, with identical generated token sequences in all 45 paired comparisons.

## Research Paper

**Scheduled Auxiliary Loss Weighting for Multi-Token Prediction on DistilGPT2: An Empirical Study**

Maryam Ali, Menna Osama, Catherine Adel, and Aya Mahmoud.

- [Final IEEE Research Paper (PDF)](research/draft_paper/main.pdf)
- [Complete LaTeX Source](research/draft_paper/)
- [Original Research Proposal](research/proposal.md)
- [Literature Review](research/references.md)

The final paper contains six pages in IEEE two-column format, including references.

## Objectives

1. Implement and evaluate a baseline NTP model.
2. Implement standard two-head MTP.
3. Verify target shifting, masking, loss computation, and gradient flow.
4. Improve standard MTP through scheduled auxiliary loss weighting.
5. Compare models under controlled experimental conditions.
6. Conduct two focused ablation studies.
7. Implement and benchmark an independent inference optimization.

## Technologies

| Component | Selection |
|---|---|
| Language | Python 3.13 |
| Framework | PyTorch 2.14.1 |
| Transformers | Hugging Face Transformers 5.22.1 |
| Dataset library | Datasets 4.8.5 |
| Backbone | distilbert/distilgpt2 |
| Dataset | WikiText-2 |
| Tokenizer | DistilGPT2 |
| Training hardware | NVIDIA Tesla T4 |
| Training platform | Google Colab |
| Testing | Pytest |

Exact dependencies are maintained in [requirements.txt](requirements.txt).

## Model Architectures

All three models use pretrained DistilGPT2:

- Six Transformer layers.
- Hidden dimension: 768.
- Twelve attention heads per layer.
- Vocabulary size: 50,257.

### 1. Base Next-Token Prediction (NTP)

The baseline retains the pretrained language modeling head and predicts the next token.

```mermaid
flowchart TD
    A["Input Token IDs"]
    B["Token and Position Embeddings"]
    C["DistilGPT2 Backbone"]
    D["Pretrained LM Head"]
    E["Next Token: x(t+1)"]
    F["Loss: L1"]

    A --> B --> C --> D --> E --> F
```

**Parameters:** 81,912,576

**Training objective:**

$$
L_{NTP}=L_1
$$

Implementation: [models/base_ntp.py](models/base_ntp.py)

### 2. Standard Multi-Token Prediction (MTP)

Standard MTP adds a new independently initialized, bias-free vocabulary projection.

Head 1 predicts the next token, while Head 2 predicts the second future token.

```mermaid
flowchart TD
    A["Input Token IDs"]
    B["Shared DistilGPT2 Backbone"]
    C["Head 1: Pretrained LM Head"]
    D["Head 2: New Linear Head"]
    E["Next Token: x(t+1)"]
    F["Second Future Token: x(t+2)"]
    G["Cross-Entropy L1"]
    H["Cross-Entropy L2"]
    I["Weighted Loss: L1 + 0.5 L2"]

    A --> B
    B --> C --> E --> G
    B --> D --> F --> H
    G --> I
    H --> I
```

**Parameters:** 120,509,952

**Training objective:**

$$
L_{MTP}=L_1+0.5L_2
$$

The second prediction head adds 38,597,376 parameters.

Implementation:

- [MTP Model](models/mtp/mtp_model.py)
- [Weighted Loss](models/mtp/loss.py)

### 3. Improved MTP

The proposed improvement is **Scheduled Auxiliary Loss Weighting**.

The architecture remains identical to standard MTP, but the auxiliary loss weight increases linearly throughout training.

$$
L=L_1+\lambda(u)L_2
$$

$$
\lambda(u)=0.1+0.8\frac{u}{N-1}
$$

Here, `u` is the successful optimizer update index and `N = 500`.

```mermaid
flowchart TD
    A["Input Token IDs"]
    B["Shared DistilGPT2 Backbone"]
    C["Head 1: Next Token"]
    D["Head 2: Second Future Token"]
    E["Primary Loss L1"]
    F["Auxiliary Loss L2"]
    G["Successful Update Index"]
    H["Auxiliary Weight: 0.1 to 0.9"]
    I["Scheduled Weighted Loss"]

    A --> B
    B --> C --> E
    B --> D --> F
    G --> H
    H --> I
    E --> I
    F --> I
```

**Parameters:** 120,509,952

The schedule preserves the mean auxiliary weight of 0.5 over successful updates.

The weight remains constant within each gradient accumulation window, and skipped FP16 optimizer updates do not advance the schedule.

The proposed motivation is to reduce early interference from the randomly initialized auxiliary head while strengthening auxiliary supervision later.

This explanation is a hypothesis, not a directly established causal mechanism.

Implementation: [models/mtp/schedules.py](models/mtp/schedules.py)

### Architecture Comparison

| Component | Base NTP | Standard MTP | Improved MTP |
|---|---|---|---|
| Backbone | DistilGPT2 | DistilGPT2 | DistilGPT2 |
| Prediction heads | 1 | 2 | 2 |
| Prediction offsets | +1 | +1, +2 | +1, +2 |
| Primary loss weight | 1.0 | 1.0 | 1.0 |
| Auxiliary weight | None | 0.5 | 0.1 to 0.9 |
| Parameters | 81.91M | 120.51M | 120.51M |
| Primary evaluation | Head 1 | Head 1 | Head 1 |

Standard and improved MTP share the same model implementation and differ in their training loss weighting.

## Dataset

The project uses the official WikiText-2 splits:

- Dataset: `Salesforce/wikitext`
- Configuration: `wikitext-2-raw-v1`

Each split is tokenized independently and divided into non-overlapping 128-token blocks without padding. Incomplete final blocks are discarded.

| Split | Raw rows | Token blocks |
|---|---:|---:|
| Train | 36,718 | 18,686 |
| Validation | 3,760 | 1,931 |
| Test | 4,358 | 2,213 |

### Pinned Revisions

Phase 2 uses the following revisions:

**Pretrained model:**

```text
2290a62682d06624634c1f46a6ad5be0f47f38aa
```

**Dataset:**

```text
b08601e04326c79dfdd32d625aee71d232d685c3
```

These revisions are recorded in [configs/shared_config.yaml](configs/shared_config.yaml).

## Training Configuration

| Parameter | Value |
|---|---|
| Sequence length | 128 |
| Micro-batch size | 4 |
| Gradient accumulation | 4 |
| Effective batch size | 16 |
| Optimizer | AdamW |
| Learning rate | 5e-5 |
| Weight decay | 0.01 |
| Successful optimizer updates | 500 |
| Training precision | FP16 mixed precision |
| Evaluation precision | FP32 |
| Evaluation batch size | 4 |
| Random seeds | 42, 43, 44 |
| GPU | NVIDIA Tesla T4 |

All Phase 2 configurations start from the same pretrained backbone snapshot.

Within each seed, MTP variants use the same initial auxiliary head and training data order.

## Experimental Design

Five configurations are evaluated.

| Experiment | Auxiliary weight | Mean weight |
|---|---|---:|
| base_ntp | None | — |
| standard_mtp | Constant 0.5 | 0.5 |
| improved_mtp | Linear 0.1 to 0.9 | 0.5 |
| reverse_mtp | Linear 0.9 to 0.1 | 0.5 |
| constant_low_mtp | Constant 0.1 | 0.1 |

![Auxiliary Weight Schedules](research/draft_paper/figures/schedule.png)

Five pilot runs of 20 successful updates were completed before the final experiments.

Each configuration was subsequently trained using three random seeds, producing 15 final runs.

All final runs completed 500 successful optimizer updates.

Most configurations processed 1,026,048 input tokens per run, including one skipped FP16 update.

Reverse MTP processed 1,028,096 tokens per run because of two skipped updates. Therefore, successful updates are matched, but the reverse configuration processes approximately 0.2% more input tokens.

### Pre-Declared Success Criterion

The primary target metric is Head-1 validation perplexity.

The proposed improvement is considered supported when the reduction in mean validation perplexity relative to standard MTP exceeds one sample standard deviation of standard MTP.

This is a descriptive criterion, not a statistical significance test.

See the [Original Research Proposal](research/proposal.md).

## Evaluation Metrics

All models are evaluated using a shared FP32 evaluator.

Primary next-token metrics:

- Token-weighted cross-entropy loss.
- Perplexity.
- Top-1 accuracy.

Additional MTP-specific metrics:

- Head-2 cross-entropy loss.
- Head-2 perplexity.
- Head-2 top-1 accuracy.

Efficiency metrics:

- Wall-clock training-loop time.
- Peak allocated GPU memory.
- Parameter count.

Perplexity is calculated as:

$$
PPL=\exp(\overline{L})
$$

Evaluation covers the complete validation and test splits.

| Prediction head | Validation targets | Test targets |
|---|---:|---:|
| Head 1 | 245,237 | 281,051 |
| Head 2 | 243,306 | 278,838 |

## Phase 1 Results

The original Phase 1 comparison used seed 42 and one run per model.

| Metric | Base NTP | Standard MTP |
|---|---:|---:|
| Validation loss | 3.7004 | 3.7511 |
| Validation perplexity | 40.46 | 42.57 |
| Validation accuracy | 35.46% | 35.11% |
| Training time | 104.33 s | 158.73 s |
| Peak allocated memory | 1.93 GiB | 2.73 GiB |
| Parameters | 81.91M | 120.51M |

Standard MTP did not improve next-token prediction in the original comparison and required additional training resources.

These results motivated the Phase 2 improvement.

Historical artifacts:

- [Phase 1 Comparison](results/comparison.md)
- [Phase 1 Metrics](results/metrics.csv)
- [Phase 1 Figures](results/figures/)

The original model and dataset revisions were not pinned. Both baselines were retrained under the controlled Phase 2 protocol.

## Phase 2 Results

All results below are reported as mean ± sample standard deviation across three random seeds.

### Validation Performance

| Model | Loss | Perplexity | Accuracy (%) |
|---|---:|---:|---:|
| Base NTP | 3.6986 ± 0.0021 | **40.391 ± 0.084** | **35.462 ± 0.010** |
| Standard MTP | 3.7499 ± 0.0011 | 42.516 ± 0.048 | 35.124 ± 0.027 |
| Improved MTP | 3.7412 ± 0.0006 | 42.148 ± 0.026 | 35.168 ± 0.037 |
| Reverse MTP | 3.7465 ± 0.0022 | 42.374 ± 0.093 | 35.106 ± 0.021 |
| Constant Low MTP | 3.7118 ± 0.0014 | 40.927 ± 0.058 | 35.356 ± 0.026 |

### Test Performance

| Model | Loss | Perplexity | Accuracy (%) |
|---|---:|---:|---:|
| Base NTP | 3.6890 ± 0.0030 | **40.007 ± 0.119** | **35.555 ± 0.048** |
| Standard MTP | 3.7402 ± 0.0011 | 42.105 ± 0.046 | 35.200 ± 0.024 |
| Improved MTP | 3.7310 ± 0.0004 | 41.722 ± 0.015 | 35.253 ± 0.034 |
| Reverse MTP | 3.7371 ± 0.0015 | 41.977 ± 0.064 | 35.177 ± 0.023 |
| Constant Low MTP | 3.7025 ± 0.0022 | 40.549 ± 0.088 | 35.446 ± 0.029 |

![Primary Head Perplexity](results/phase2/figures/phase2_perplexity.png)

### Success Criterion

| Quantity | Value |
|---|---:|
| Standard MTP mean validation PPL | 42.515941 |
| Improved MTP mean validation PPL | 42.148134 |
| Absolute reduction | 0.367807 |
| Relative reduction | 0.865% |
| Pre-declared threshold | 0.047695 |

The observed reduction exceeds the pre-declared threshold.

Improved MTP also reduces mean test perplexity by approximately 0.909%.

### Results by Seed

| Seed | Standard MTP Val. PPL | Improved MTP Val. PPL | Reduction |
|---|---:|---:|---:|
| 42 | 42.5681 | 42.1515 | 0.979% |
| 43 | 42.4745 | 42.1209 | 0.833% |
| 44 | 42.5052 | 42.1720 | 0.784% |

The proposed schedule improves validation perplexity relative to standard MTP across all three seeds.

### Auxiliary Head Performance

| Model | Val. loss | Test loss | Val. accuracy (%) | Test accuracy (%) |
|---|---:|---:|---:|---:|
| Standard MTP | 7.1269 ± 0.0047 | 7.1546 ± 0.0045 | 11.852 ± 0.156 | 11.736 ± 0.200 |
| Improved MTP | **6.9987 ± 0.0056** | **7.0253 ± 0.0051** | **12.814 ± 0.178** | **12.688 ± 0.167** |
| Reverse MTP | 7.3446 ± 0.0053 | 7.3737 ± 0.0063 | 10.669 ± 0.201 | 10.495 ± 0.211 |
| Constant Low MTP | 7.3090 ± 0.0106 | 7.3403 ± 0.0118 | 9.974 ± 0.245 | 9.840 ± 0.226 |

![Auxiliary Head Accuracy](results/phase2/figures/phase2_auxiliary_accuracy.png)

Improved MTP increases auxiliary accuracy relative to standard MTP by approximately:

- 0.962 percentage points on validation.
- 0.952 percentage points on test.

### Training Cost

| Model | Training time (s) | Peak memory (GiB) | Parameters (M) |
|---|---:|---:|---:|
| Base NTP | 106.61 ± 0.52 | 1.934 | 81.91 |
| Standard MTP | 165.75 ± 0.28 | 2.730 | 120.51 |
| Improved MTP | 165.14 ± 0.10 | 2.730 | 120.51 |
| Reverse MTP | 165.57 ± 0.11 | 2.725 | 120.51 |
| Constant Low MTP | 164.75 ± 1.01 | 2.730 | 120.51 |

Peak allocated memory is constant across seeds within each configuration at the recorded precision.

![Training Cost](results/phase2/figures/phase2_training_cost.png)

Improved MTP introduces no additional parameters or peak training memory relative to standard MTP.

Training times are similar; no training speedup is claimed.

### Experimental Artifacts

- [Full Results — 15 Final Runs](results/phase2/full_results.csv)
- [Summary Results](results/phase2/summary_results.csv)
- [Pilot Results](results/phase2/pilot_results.csv)
- [Raw Run Records](results/phase2/raw/)
- [Experimental Figures](results/phase2/figures/)

Raw records include training metrics, evaluation metrics, training logs, configuration snapshots, and provenance for each final run.

## Ablation Studies

### Ablation 1: Reverse Schedule

The auxiliary weight decreases from 0.9 to 0.1 while preserving the same mean weight of 0.5.

| Metric | Improved MTP | Reverse MTP |
|---|---:|---:|
| Validation PPL | 42.148 | 42.374 |
| Test PPL | 41.722 | 41.977 |
| Head-2 validation accuracy | 12.814% | 10.669% |

The increasing schedule performs better on both prediction objectives.

This suggests that schedule direction matters under the evaluated conditions, although the reverse schedule has a slightly different processed-token budget.

### Ablation 2: Constant Low Weight

The auxiliary weight remains fixed at 0.1.

| Metric | Improved MTP | Constant Low MTP |
|---|---:|---:|
| Validation PPL | 42.148 | 40.927 |
| Test PPL | 41.722 | 40.549 |
| Head-2 validation accuracy | 12.814% | 9.974% |

Constant Low MTP achieves better next-token perplexity but weaker auxiliary prediction.

The proposed increasing schedule therefore does not outperform every alternative on the primary metric.

This ablation changes the mean auxiliary weight as well as its temporal behavior.

## Discussion and Limitations

The proposed improvement satisfies its pre-declared criterion relative to standard MTP.

However, Base NTP remains the strongest overall next-token model, while Constant Low MTP is the strongest MTP configuration for next-token perplexity.

Improved MTP achieves the strongest auxiliary prediction accuracy.

The results reveal a trade-off between primary and auxiliary prediction performance.

Limitations:

- One pretrained backbone and one dataset.
- A short fine-tuning budget of 500 successful updates.
- NTP and MTP are not parameter-matched.
- Three seeds provide descriptive variation estimates, not broad statistical significance.
- Reverse MTP processes approximately 0.2% more input tokens.
- Cloud GPU timing may be affected by runtime variability.
- Gradient interference was not directly measured.
- Prediction metrics do not establish free-form generation quality or MTP inference speed.

Negative results are retained and discussed in the final paper.

## Bonus: KV Cache Inference Optimization

KV caching is implemented as an independent inference optimization that does not use MTP prediction heads.

Two explicit greedy decoding loops compare full-prefix recomputation against cached decoding using the same trained NTP checkpoint.

### Benchmark Configuration

| Setting | Value |
|---|---|
| Model | Phase 2 Base NTP, seed 42 |
| Hardware | NVIDIA Tesla T4 |
| Precision | FP32 |
| Batch size | 1 |
| Decoding | Greedy |
| Prompts | 5 |
| Generation lengths | 32, 64, 128 |
| Warm-up runs | 2 per method and setting |
| Measured repetitions | 3 |
| Paired measurements | 45 |

### Benchmark Results

| Generated tokens | Uncached latency (s) | Cached latency (s) | Mean speedup |
|---:|---:|---:|---:|
| 32 | 0.167278 | 0.155230 | 1.080x |
| 64 | 0.381351 | 0.327484 | 1.166x |
| 128 | 0.822093 | 0.687473 | **1.202x** |

| Generated tokens | Uncached tokens/s | Cached tokens/s | Uncached memory (GiB) | Cached memory (GiB) |
|---:|---:|---:|---:|---:|
| 32 | 191.46 | 206.62 | 0.3283 | 0.3162 |
| 64 | 170.12 | 197.38 | 0.3412 | 0.3172 |
| 128 | 156.71 | 188.47 | 0.3656 | 0.3196 |

At 128 generated tokens:

- Mean latency reduction: 16.38%.
- Peak allocated memory reduction: 12.58%.
- Exact token agreement: 100%.

All 45 paired comparisons produced identical generated token sequences.

The comparison is against explicitly uncached inference, not an inference engine that already uses KV caching.

Exact output agreement verifies correctness for the tested prompts, not general linguistic quality.

### Bonus Resources

- [Complete Bonus Documentation](bonus/README.md)
- [KV Cache Implementation](bonus/kv_cache.py)
- [Benchmark Script](bonus/benchmark.py)
- [Raw Benchmark Results](results/bonus/raw_results.csv)
- [Summary Benchmark Results](results/bonus/summary_results.csv)
- [Working Demo Notebook](bonus/MTP_Bonus_KV_Cache.ipynb)
- [Google Colab Demo](https://colab.research.google.com/drive/1p8cUWDteNiDF_wqVMIlA7WGcJpkeSwg9)

The notebook requires a CUDA-enabled runtime and access to the Phase 2 Base NTP seed-42 final checkpoint.

## Repository Structure

```text
MTP-Model-Improvement/
├── configs/
│   └── shared_config.yaml
├── data/
│   ├── data_pipeline.py
│   └── tokenization.py
├── models/
│   ├── base_ntp.py
│   └── mtp/
│       ├── mtp_model.py
│       ├── loss.py
│       └── schedules.py
├── training/
│   ├── train_ntp.py
│   ├── train_mtp.py
│   └── provenance.py
├── evaluation/
│   ├── evaluate.py
│   ├── compare.py
│   └── phase2_evaluate.py
├── tests/
├── results/
│   ├── figures/
│   ├── phase2/
│   │   ├── raw/
│   │   ├── figures/
│   │   ├── full_results.csv
│   │   ├── pilot_results.csv
│   │   └── summary_results.csv
│   └── bonus/
├── bonus/
│   ├── kv_cache.py
│   ├── benchmark.py
│   ├── README.md
│   └── MTP_Bonus_KV_Cache.ipynb
├── demo/
│   └── MTP_Final_Demo.ipynb
├── research/
│   ├── references.md
│   ├── proposal.md
│   └── draft_paper/
│       ├── main.tex
│       ├── references.bib
│       ├── main.pdf
│       └── figures/
├── requirements.txt
└── README.md
```

## Installation

Python 3.13 is recommended.

Clone the repository:

```bash
git clone https://github.com/Maliii21/MTP-Model-Improvement.git
cd MTP-Model-Improvement
```

Until the final merge, the complete Phase 2 implementation is available on:

```bash
git checkout feature/phase2-improvement
```

### Windows CPU Environment

```powershell
py -3.13 -m venv .venv
.\.venv\Scripts\Activate.ps1

python -m pip install --upgrade pip
python -m pip install torch==2.14.1 --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements.txt
python -m pip check
```

CPU execution is intended primarily for development and automated testing.

### GPU Environment

Full training and the bonus benchmark were performed using Google Colab with an NVIDIA Tesla T4 GPU.

Use a compatible CUDA-enabled PyTorch installation and install the remaining pinned dependencies.

```bash
python -m pip install -r requirements.txt
python -m pip check
```

Verify CUDA availability:

```bash
python -c "import torch; print(torch.cuda.is_available()); print(torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU')"
```

For Colab checkpoint persistence:

```python
from google.colab import drive
drive.mount("/content/drive")
```

## Running the Project

Run all commands from the repository root.

### 1. Data and Model Checks

```bash
python -m data.data_pipeline
python -m data.tokenization
python -m models.base_ntp
```

### 2. Automated Tests

```bash
python -m pytest tests/ -v
```

### 3. Pilot Experiments

```bash
python -m training.train_ntp --seed 42 --pilot
python -m training.train_mtp --experiment standard_mtp --seed 42 --pilot
python -m training.train_mtp --experiment improved_mtp --seed 42 --pilot
python -m training.train_mtp --experiment reverse_mtp --seed 42 --pilot
python -m training.train_mtp --experiment constant_low_mtp --seed 42 --pilot
```

Pilot runs use 20 successful optimizer updates.

### 4. Final Training

The following commands reproduce the five experimental configurations for seed 42.

**Base NTP:**

```bash
python -m training.train_ntp --seed 42
```

**Standard MTP:**

```bash
python -m training.train_mtp --experiment standard_mtp --seed 42
```

**Improved MTP:**

```bash
python -m training.train_mtp --experiment improved_mtp --seed 42
```

**Reverse MTP:**

```bash
python -m training.train_mtp --experiment reverse_mtp --seed 42
```

**Constant Low MTP:**

```bash
python -m training.train_mtp --experiment constant_low_mtp --seed 42
```

Repeat with seeds 43 and 44 to reproduce all 15 final experiments.

Default output directories follow:

```text
runs/phase2/<experiment>/seed_<seed>/final/
```

Pilot directories use `pilot/` instead of `final/`.

Use `--output_dir` to select a separate output location, including Google Drive.

Use `--max_steps` only when intentionally changing the experimental budget.

Existing nonempty output directories are rejected to protect recorded runs.

All MTP variants must start from the original pretrained backbone, not a fine-tuned NTP checkpoint.

### 5. Phase 2 Evaluation

Evaluate Base NTP:

```bash
python -m evaluation.phase2_evaluate --run_dir runs/phase2/base_ntp/seed_42/final --device cuda
```

Evaluate Standard MTP:

```bash
python -m evaluation.phase2_evaluate --run_dir runs/phase2/standard_mtp/seed_42/final --ntp_checkpoint runs/phase2/base_ntp/seed_42/final --device cuda
```

Evaluate Improved MTP:

```bash
python -m evaluation.phase2_evaluate --run_dir runs/phase2/improved_mtp/seed_42/final --ntp_checkpoint runs/phase2/base_ntp/seed_42/final --device cuda
```

Evaluate Reverse MTP:

```bash
python -m evaluation.phase2_evaluate --run_dir runs/phase2/reverse_mtp/seed_42/final --ntp_checkpoint runs/phase2/base_ntp/seed_42/final --device cuda
```

Evaluate Constant Low MTP:

```bash
python -m evaluation.phase2_evaluate --run_dir runs/phase2/constant_low_mtp/seed_42/final --ntp_checkpoint runs/phase2/base_ntp/seed_42/final --device cuda
```

Repeat for seeds 43 and 44 using the corresponding checkpoint directories.

The evaluator reports validation and test results and saves `evaluation.json` in the run directory.

For MTP evaluation, the NTP checkpoint provides the initialization structure required by the checkpoint loader. The complete trained MTP weights are then loaded. This does not mean that MTP training starts from the fine-tuned NTP checkpoint.

### 6. Reproduce Historical Phase 1 Comparison

```bash
python -m evaluation.compare --csv reproduced/metrics.csv --figures-dir reproduced/figures
```

This regenerates the historical comparison artifacts from recorded metrics without retraining.

### 7. Run the Bonus Benchmark

```bash
python -m bonus.benchmark --checkpoint runs/phase2/base_ntp/seed_42/final --output_dir runs/bonus/kv_cache
```

The benchmark requires CUDA and a trained Base NTP checkpoint.

It produces:

- `benchmark_config.json`
- `raw_results.csv`
- `summary_results.csv`

Use a new output directory when repeating the benchmark.

See [Bonus Documentation](bonus/README.md) for details.

## Checkpoint Access

Model weights are excluded from Git because of their size.

### Phase 2 Checkpoints

[Download Phase 2 Model Checkpoints (Google Drive)](https://drive.google.com/drive/folders/1wmRcHVzfwkoaHNo0EVBB5-uUSYVqEuhi?usp=sharing)

The final experimental checkpoints are stored in the team's Google Drive under:

```text
MTP-Project/phase2/<experiment>/seed_<seed>/final/
```

NTP checkpoints use `model.safetensors`.

MTP checkpoints use `model.pt`.

The checkpoint directories also contain tokenizer files, configuration snapshots, training metrics, and logs.

The original Phase 2 experiment notebook is available at:

[Phase 2 Experiments — Google Colab](https://colab.research.google.com/drive/10qRx04QH-hmUvMurP0HIyzz_9YWPGTKO)

Public viewer access to the Phase 2 checkpoint folder, Phase 2 experiment notebook, and bonus notebook was verified using an incognito browser session without signing in.

Checkpoint hashes are recorded in the corresponding [Run Provenance Files](results/phase2/raw/).

### Historical Phase 1 Checkpoints

- [Base NTP Shared Folder](https://drive.google.com/drive/folders/1cx5kQYdOqWW02Cr7oR0YHETiXF-y8_Kx)
- [Standard MTP Shared Folder](https://drive.google.com/drive/folders/1kAnvRwgNWDTuuNKBMLVMz1d6kzKJAHzU)

The original Base NTP checkpoint passed SHA-256 verification, model and tokenizer loading, and a finite-logit forward pass.

[Base NTP Verification Report](results/base_ntp_checkpoint_verification.json)

The historical Standard MTP shared folder contains supporting files, but the original `model.pt` weights were unavailable during verification.

A verification rerun reproduced its recorded validation metrics.

This historical limitation does not affect the independently trained Phase 2 configurations.

## Testing and Reproducibility

Recorded verification milestones:

| Verification | Result |
|---|---|
| Phase 1 original tests | 91 passed |
| Phase 1 extended test suite | 97 passed |
| Phase 2 test suite before final experiments | 218 passed |
| Bonus correctness tests | 4 passed |
| Phase 2 pilot experiments | 5 completed |
| Phase 2 final experiments | 15 completed |
| Bonus paired measurements | 45 completed |
| Bonus exact output matches | 45/45 |
| Historical comparison CSV reproduction | Byte-identical |
| Final combined test suite | 222 passed |
| Failed tests | 0 |
| Final test suite duration | 33.68 seconds |

The Phase 2 tests cover target shifting, masking, loss computation, gradient flow, schedules, training utilities, provenance, and evaluation.

Bonus tests verify cached and uncached generation equivalence, output lengths, input preservation, and cached decoding behavior.

The final combined test suite was successfully executed on Windows using Python 3.13.1 and Pytest 9.2.0. All 222 tests passed in 33.68 seconds, including the Phase 2 and bonus tests.

### Provenance

Each final Phase 2 run records:

- Random seed.
- Model and dataset revisions.
- Processed dataset fingerprints.
- Tokenizer fingerprint.
- Training configuration.
- Software and hardware environment.
- Git commit information.
- Checkpoint SHA-256 hash.

These records are available in [results/phase2/raw/](results/phase2/raw/).

The historical comparison CSV was reproduced with the following SHA-256:

```text
EC4CB3B4A27524E8F41CC613FE80D80DD0B4A69A45EDB7495A0A697C30111CF6
```

This verifies reproduction of historical comparison artifacts from recorded metrics, not bit-identical model retraining.

Retraining may produce different checkpoint hashes and numerical results across environments.

## Team Members and Responsibilities

Maryam Ali, Menna Osama, Catherine Adel, and Aya Mahmoud.

| Team Member | Role | Responsibility | Original Feature Branch |
|---|---|---|---|
| Maryam Ali | Student 1 | Data preparation and Base NTP | `feature/base-ntp-s1` |
| Catherine Adel | Student 2 | MTP implementation and training | `feature/mtp-s2` |
| Menna Osama | Student 3 | Testing, evaluation, and comparison | `feature/evaluation-s3` |
| Aya Mahmoud | Student 4 | Research, proposal, and documentation | `feature/research-s4` |


Phase 2 integration, experiments, and final documentation are maintained on `feature/phase2-improvement` before the final merge.

All team members are responsible for understanding the implementation, experimental results, and technical discussion.

Project management:

- [GitHub Issues](https://github.com/Maliii21/MTP-Model-Improvement/issues)
- [GitHub Milestones](https://github.com/Maliii21/MTP-Model-Improvement/milestones)

## Reused Resources and AI Assistance

The project reuses:

- PyTorch.
- Hugging Face Transformers.
- Hugging Face Datasets.
- Pretrained DistilGPT2 weights and tokenizer.
- Transformers KV-cache functionality.

Project-specific contributions include:

- Two-head MTP adaptation.
- Target alignment and weighted loss implementation.
- Scheduled auxiliary loss weighting.
- Training and evaluation pipelines.
- Controlled experimental design and ablation studies.
- Automated tests and provenance tracking.
- Explicit cached and uncached decoding loops.
- Benchmarking, analysis, and documentation.

ChatGPT and Claude assisted with implementation guidance, debugging, research drafting, and documentation.

The team is responsible for reviewing, testing, understanding, and validating the submitted work.

## References

1. Gloeckle et al., Better & Faster Large Language Models via Multi-token Prediction, 2024. [arXiv:2404.19737](https://arxiv.org/abs/2404.19737)
2. Chen et al., GradNorm: Gradient Normalization for Adaptive Loss Balancing in Deep Multitask Networks, 2018. [PMLR](https://proceedings.mlr.press/v80/chen18a.html)
3. Kendall et al., Multi-Task Learning Using Uncertainty to Weigh Losses for Scene Geometry and Semantics, 2018. [arXiv:1705.07115](https://arxiv.org/abs/1705.07115)
4. Vaswani et al., Attention Is All You Need, 2017. [arXiv:1706.03762](https://arxiv.org/abs/1706.03762)
5. [DistilGPT2 Model Card](https://huggingface.co/distilbert/distilgpt2)
6. [WikiText Dataset](https://huggingface.co/datasets/Salesforce/wikitext)
7. [Hugging Face Transformers](https://huggingface.co/docs/transformers/)
8. [Hugging Face KV Cache Documentation](https://huggingface.co/docs/transformers/main/cache_explanation)
9. [PyTorch Documentation](https://pytorch.org/docs/stable/)

Complete academic references are included in the [Final Research Paper](research/draft_paper/main.pdf).


## Main Working Demo

The final interactive demonstration loads the three trained Phase 2
models using their seed-42 checkpoints:

- Base NTP
- Standard MTP
- Improved MTP

The notebook includes:

- Checkpoint identity verification.
- Shared tokenizer verification.
- Model parameter and forward-pass checks.
- Interactive top-k token predictions.
- Primary and auxiliary prediction-head comparisons.
- Recorded three-seed experimental results.
- Ablation results and computational cost figures.
- Verification of the predefined improvement criterion.

The demo uses existing trained checkpoints and does not perform
additional training or evaluation.

**Resources:**

- [Main Demo Notebook](demo/MTP_Final_Demo.ipynb)
- [Open in Google Colab](https://colab.research.google.com/drive/1yUKX34T7TdZYrIBp5nOFkVaMCVIQWC5n)
- [Phase 2 Checkpoints](https://drive.google.com/drive/folders/1wmRcHVzfwkoaHNo0EVBB5-uUSYVqEuhi?usp=sharing)

## Conclusion

Scheduled auxiliary loss weighting improves standard MTP under the evaluated conditions without introducing additional parameters or peak training memory.

However, the ablation studies demonstrate that improved auxiliary prediction does not necessarily produce the strongest next-token perplexity.

The independent KV-cache optimization demonstrates measurable inference acceleration while preserving identical generated token sequences for the tested prompts.

All experimental results, including negative findings, are retained to support transparent and reproducible evaluation.
