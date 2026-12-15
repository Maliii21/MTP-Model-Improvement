# Multi-Token Prediction (MTP) Model Improvement

Course project for *Selected Topics in Artificial Intelligence*. We implement and evaluate Multi-Token Prediction (MTP) as an alternative to standard Next-Token Prediction (NTP) in a causal language model, then propose and test an improvement under controlled, reproducible conditions.

**Status:** Phase 1 implementation, training, evaluation, and comparison are complete. All 91 existing tests passed, and the comparison artifacts were successfully reproduced. The research proposal and draft paper are prepared for final team review. Phase 2 implementation and experiments are pending.

## Objectives

- Implement a baseline NTP model and a standard two-head MTP model.
- Verify target shifting, masking and gradient flow.
- Compare NTP and MTP under matched data, evaluation and update budgets (not matched parameter counts).
- Propose a research-based improvement to standard MTP (scheduled auxiliary loss weighting).
- Evaluate the proposal in Phase 2, with two ablations.

## Technologies

| Component | Selection |
|---|---|
| Language | Python 3.13 |
| Framework | PyTorch 2.14.1, Hugging Face Transformers 5.22.1, Datasets 4.8.5 |
| Backbone | `distilbert/distilgpt2` (6 layers, hidden size 768, 82M parameters) |
| Dataset | WikiText-2 (`Salesforce/wikitext`, `wikitext-2-raw-v1`) |
| Tokenizer | DistilGPT2 (GPT-2) tokenizer |
| Hardware | Google Colab, NVIDIA Tesla T4 |
| Testing | Pytest |

## Model Architectures

Both models use pretrained DistilGPT2 as their backbone,
with six Transformer blocks, a hidden size of 768,
12 attention heads per layer, and a vocabulary of 50,257 tokens.

### 1. Next-Token Prediction (NTP)

The baseline model uses a single pretrained language modeling
head to predict the next token from the preceding context.

```mermaid
flowchart TD
    A["Input Token IDs<br/>Batch × 128"]
    B["Token + Position Embeddings"]
    C["DistilGPT2 Backbone<br/>6 Transformer Blocks<br/>Hidden Size: 768"]
    D["Pretrained LM Head<br/>768 → 50,257"]
    E["Next-Token Prediction<br/>Target: x(t+1)"]
    F["Cross-Entropy Loss<br/>L = L1"]

    A --> B --> C --> D --> E --> F

    classDef input fill:#475569,stroke:#94a3b8,color:#fff
    classDef backbone fill:#1e40af,stroke:#60a5fa,color:#fff
    classDef head fill:#166534,stroke:#4ade80,color:#fff
    classDef loss fill:#92400e,stroke:#fbbf24,color:#fff

    class A,B input
    class C backbone
    class D,E head
    class F loss
```

**Total Parameters:** 81,912,576

**Training Objective:**

$$
L_{NTP} = L_1
$$

### 2. Standard Multi-Token Prediction (MTP)

The standard MTP model extends the same pretrained backbone
with an additional prediction head.

Head 1 predicts the next token, while Head 2 predicts
the second future token from the same hidden representation.

```mermaid
flowchart TD
    A["Input Token IDs<br/>Batch × 128"]
    B["Token + Position Embeddings"]
    C["Shared DistilGPT2 Backbone<br/>6 Transformer Blocks<br/>Hidden Size: 768"]

    D1["Head 1: Pretrained LM Head<br/>768 → 50,257"]
    D2["Head 2: New Linear Head<br/>768 → 50,257"]

    E1["Next Token<br/>Target: x(t+1)"]
    E2["Second Future Token<br/>Target: x(t+2)"]

    F1["Cross-Entropy Loss L1<br/>Weight: 1.0"]
    F2["Cross-Entropy Loss L2<br/>Weight: 0.5"]

    G["Weighted Training Loss<br/>L = L1 + 0.5 L2"]

    A --> B --> C
    C --> D1
    C --> D2
    D1 --> E1 --> F1
    D2 --> E2 --> F2
    F1 --> G
    F2 --> G

    classDef input fill:#475569,stroke:#94a3b8,color:#fff
    classDef backbone fill:#1e40af,stroke:#60a5fa,color:#fff
    classDef primary fill:#166534,stroke:#4ade80,color:#fff
    classDef auxiliary fill:#6b21a8,stroke:#c084fc,color:#fff
    classDef loss fill:#92400e,stroke:#fbbf24,color:#fff

    class A,B input
    class C backbone
    class D1,E1,F1 primary
    class D2,E2,F2 auxiliary
    class G loss
```

**Total Parameters:** Approximately 120.5 million

**Training Objective:**

$$
L_{MTP} = L_1 + 0.5L_2
$$

During evaluation, only Head 1 is used to calculate
next-token loss, perplexity, and top-1 accuracy,
ensuring a consistent evaluation objective across models.

### Architecture Comparison

| Component | Base NTP | Standard MTP |
|---|---|---|
| Backbone | DistilGPT2 | DistilGPT2 |
| Transformer Layers | 6 | 6 |
| Hidden Size | 768 | 768 |
| Attention Heads per Layer | 12 | 12 |
| Vocabulary Size | 50,257 | 50,257 |
| Prediction Heads | 1 | 2 |
| Prediction Offsets | +1 | +1, +2 |
| Parameters | 81.9M | 120.5M |
| Training Objective | Single Cross-Entropy | Weighted Cross-Entropy |
| Loss Weights | 1.0 | 1.0, 0.5 |
| Evaluation Head | Head 1 | Head 1 |


## Dataset

Official WikiText-2 splits, tokenized and cut into non-overlapping 128-token blocks (no padding, incomplete final block dropped).

| Split | Raw rows | 128-token blocks |
|---|---:|---:|
| Train | 36,718 | 18,686 |
| Validation | 3,760 | 1,931 |
| Test | 4,358 | 2,213 |

## Training Configuration

Maintained in [`configs/shared_config.yaml`](configs/shared_config.yaml).

| Parameter | Value |
|---|---|
| Sequence length | 128 |
| Micro-batch / accumulation / effective batch | 4 / 4 / 16 |
| Optimizer | AdamW, learning rate 5e-5, weight decay 0.01 |
| Optimizer updates | 500 (successful updates) |
| Precision | FP16 (CUDA) |
| Seed | 42 |
| MTP heads / standard loss weights | 2 / (1.0, 0.5) |

## Evaluation Metrics

Validation loss, perplexity and top-1 accuracy, all computed on the main next-token head (NTP logits, or MTP head 1) over valid target tokens; plus training time and peak allocated GPU memory.

## Results (Phase 1, seed 42, one run per model)

Source: Phase 1 draft paper ([PDF](research/draft_paper/main.pdf)), which identifies [`results/comparison.md`](results/comparison.md) and [`results/metrics.csv`](results/metrics.csv) as supporting artifacts. Validation split, 1,931 blocks, 245,237 target tokens, shared FP32 evaluator.

| Metric | Base NTP | Standard MTP | Improved MTP |
|---|---:|---:|---|
| Validation loss (nats/token) | 3.7004 | 3.7511 | Phase 2 |
| Perplexity | 40.46 | 42.57 | Phase 2 |
| Top-1 accuracy | 35.46% | 35.11% | Phase 2 |
| Training time | 104.3 s | 158.7 s | Phase 2 |
| Peak allocated GPU memory | 1.93 GiB | 2.73 GiB | Phase 2 |
| Parameters | 81.9M | 120.5M | Phase 2 |

Standard MTP did not outperform NTP in this experiment: perplexity was approximately 5.2% higher, training time 52% longer and peak allocated GPU memory 41% higher. Both runs reportedly processed 1,026,048 input tokens, including one skipped FP16 update each. One run per model: the differences are descriptive and carry no significance estimate. Test-split metrics are not yet reported.

![Base NTP training loss](results/figures/base_ntp_training_loss.png)

### Validation Metrics Comparison

![Validation Metrics](results/figures/validation_metrics.png)

### Training Cost Comparison

![Training Cost](results/figures/training_cost.png)

## Proposed Improvement (Phase 2)

The proposed method is **Scheduled Auxiliary Loss Weighting**.

Instead of using a fixed auxiliary loss weight of 0.5,
the proposed method increases the weight linearly
from 0.1 to 0.9 throughout training.

$$
L = L_1 + \lambda(t)L_2
$$

$$
\lambda(t) = 0.1 + 0.8\frac{t}{N-1}
$$

The schedule preserves the mean auxiliary weight of 0.5
while changing its distribution over training.

The architecture and parameter count remain unchanged
relative to Standard MTP.

**Primary target metric:** Head-1 validation perplexity.

| Experiment | Auxiliary Weight |
|---|---|
| Base NTP | No auxiliary head |
| Standard MTP | Constant 0.5 |
| Improved MTP | Linear 0.1 to 0.9 |
| Ablation 1 | Reverse 0.9 to 0.1 |
| Ablation 2 | Constant 0.1 |

![Proposed Weight Schedules](research/draft_paper/figures/schedule.png)

The proposed improvement has not yet been evaluated.
See [Experiment Proposal](research/proposal.md) for the
complete experimental protocol.

## Repository Structure

```text
MTP-Model-Improvement/
├── configs/shared_config.yaml
├── data/                  data_pipeline.py, tokenization.py
├── models/                base_ntp.py, mtp/mtp_model.py, mtp/loss.py
├── training/              train_ntp.py, train_mtp.py
├── evaluation/            evaluate.py, compare.py
├── tests/                 conftest.py, test_shifting.py, test_masking.py,
│                          test_gradients.py, test_evaluate.py, test_compare.py
├── results/               metrics, comparison.md, figures/, logs/
├── research/
│   ├── references.md      verified literature review (Issue 13)
│   ├── proposal.md        proposal and experiment design (Issues 14-15)
│   └── draft_paper/       IEEE conference draft: main.tex, references.bib, main.pdf
├── requirements.txt
└── README.md
```

## Setup

Python 3.13 is recommended.

The local verification was completed using Python 3.13.1
on Windows with CPU-only PyTorch.

### Windows (CPU)

```powershell
git clone https://github.com/Maliii21/MTP-Model-Improvement.git
cd MTP-Model-Improvement

py -3.13 -m venv .venv
.\.venv\Scripts\Activate.ps1

python -m pip install --upgrade pip
python -m pip install torch==2.14.1 --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements.txt
python -m pip check
```

### Linux / macOS

```bash
git clone https://github.com/Maliii21/MTP-Model-Improvement.git
cd MTP-Model-Improvement

python3.13 -m venv .venv
source .venv/bin/activate

python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python -m pip check
```

Local CPU execution is intended for development, testing,
and comparison reproduction.

Full model training should be performed on a CUDA-enabled GPU.

## Google Colab

Select Runtime → Change runtime type → T4 GPU for training. Clone the repository in a fresh notebook, change into its root, and install the reviewed dependencies. Mount Drive to preserve checkpoints:

```python
from google.colab import drive
drive.mount("/content/drive")
```

Use `--output_dir /content/drive/MyDrive/MTP-Project/checkpoints/base_ntp` for NTP and a separate `standard_mtp` directory for MTP. Preserve recorded results before rerunning training.

## Commands

Run from the repository root.

```bash
# Data and model checks
python -m data.data_pipeline
python -m data.tokenization
python -m models.base_ntp

# Training (add --pilot for a 20-update pilot; --max_steps N overrides the budget)
python -m training.train_ntp --output_dir checkpoints/base_ntp
python -m training.train_mtp --output_dir checkpoints/standard_mtp

# Unit tests
python -m pytest tests/ -v

# Evaluate both checkpoints with the shared evaluator
python -m evaluation.evaluate --model both \
  --ntp-checkpoint checkpoints/base_ntp \
  --mtp-checkpoint checkpoints/standard_mtp \
  --config configs/shared_config.yaml \
  --output reproduced/evaluation_metrics.json

# Rebuild the comparison table and figures from recorded metrics (no GPU needed)
python -m evaluation.compare \
  --csv reproduced/metrics.csv --figures-dir reproduced/figures
```

Use an explicit `--output`/`--csv`/`--figures-dir` outside `results/` when reproducing, so the verified artifacts in `results/` are not overwritten.

## Testing and Verification

The repository was verified locally on 15 December 2026.

| Verification | Result |
|---|---|
| Python | 3.13.1 |
| PyTorch | 2.14.1+cpu |
| Transformers | 5.22.1 |
| Datasets | 4.8.5 |
| Dependency check | Passed |
| Original tests | 91 passed |
| New NTP pilot tests | 6 passed |
| Total tests | 97 passed |
| Failed tests | 0 |
| Full test suite duration | 12.84 seconds |
| Comparison CSV reproduction | Byte-identical |
| Comparison figures | Regenerated |

Run the test suite:

```bash
python -m pytest tests/ -v
```

Reproduce the comparison artifacts:

```bash
python -m evaluation.compare --csv reproduced/metrics.csv --figures-dir reproduced/figures
```

The reproduced CSV matched the original SHA-256:

```text
EC4CB3B4A27524E8F41CC613FE80D80DD0B4A69A45EDB7495A0A697C30111CF6
```

This verifies reproduction of the comparison artifacts
from recorded metrics, not reproduction of model training.

See [Detailed Comparison](results/comparison.md).

## Checkpoint Access

Checkpoints are not stored in Git (`.gitignore`). They are produced by the training commands above.

| Checkpoint | File | SHA-256 (recorded in `results/evaluation_metrics.json`) |
|---|---|---|
| Base NTP | `model.safetensors` | `479d564a0705177d90b01c03cd28f56676f87063a4a050bed3a5a39ae2517513` |
| Standard MTP | `model.pt` | `0b4f28530d9bdc1f41c81894775109795f6017536ed965aaf374e20174de53f8` |

- [Base NTP checkpoint (Google Drive)](https://drive.google.com/drive/folders/1cx5kQYdOqWW02Cr7oR0YHETiXF-y8_Kx?usp=sharing) — team-provided link; access and contents should be confirmed.
- Standard MTP checkpoint: request the shared link from Student 2.

Standard MTP training must start from the original pretrained DistilGPT2 weights, not the fine-tuned NTP checkpoint.

 After download, place them in `checkpoints/base_ntp/` and `checkpoints/standard_mtp/` and compare the hashes above (`sha256sum <file>`). Because training is not guaranteed to be bit-identical across environments, re-trained checkpoints may differ from these hashes; the evaluation then reports their own metrics.

### Base NTP Checkpoint Verification

The original Base NTP checkpoint was verified on
15 December 2026.

- SHA-256 integrity check: Passed.
- Model and tokenizer loading: Passed.
- Parameter count: 81,912,576.
- Forward pass and finite logits: Passed.
- Saved metrics verification: Passed.

[Download Base NTP Checkpoint](https://drive.google.com/drive/folders/1cx5kQYdOqWW02Cr7oR0YHETiXF-y8_Kx)

[Checkpoint Verification Report](results/base_ntp_checkpoint_verification.json)

Verification was performed on CPU without retraining
or repeating the full validation evaluation.

### Standard MTP Checkpoint Status

[Standard MTP Shared Folder](https://drive.google.com/drive/folders/1kAnvRwgNWDTuuNKBMLVMz1d6kzKJAHzU)

The shared folder contains configuration files, tokenizer files,
training logs, metrics, and verification rerun provenance.

The verification rerun reproduced the recorded validation
loss, perplexity, and top-1 accuracy.

However, the model.pt weights file is currently unavailable.
Independent checkpoint integrity and loading verification
remain pending.

The original Phase 1 experimental results remain unchanged.

## Reproduction Steps

1. Create the environment and install the pinned dependencies.
2. Run the test suite (91 existing tests passed).
3. Reproduce the comparison from the recorded metrics.
4. Obtain and verify the original model checkpoints.
5. Evaluate both checkpoints using the shared evaluator.
6. Optionally retrain both models on a CUDA-enabled GPU
   using the shared configuration.

The recorded validation evaluation contains 1,931 blocks
and 245,237 valid next-token targets per model.

Historical limitations include the unpinned dataset revision,
the unrecorded pretrained snapshot, and the unconfirmed
original Standard MTP producing revision.

Retraining may produce different checkpoint hashes and metrics.
Preserve all historical Phase 1 artifacts.

## Research and Paper

- [`research/references.md`](research/references.md): verified summaries of Gloeckle et al. 2024, GradNorm and uncertainty weighting.
- [`research/proposal.md`](research/proposal.md): scheduled-weighting proposal, Phase 2 design, ablations, pre-declared target metric.
- [`research/draft_paper/`](research/draft_paper/): IEEE conference draft (LaTeX source and PDF). Phase 2 results are marked *Pending*. The final Phase 2 paper must be IEEE two-column, 4-6 pages excluding references.

## Reused Resources and AI Assistance

The project uses PyTorch, Hugging Face Transformers,
DistilGPT2, and Hugging Face Datasets.

ChatGPT and Claude assisted with implementation guidance,
debugging, research drafting, and documentation.

The team is responsible for reviewing, testing,
and validating the submitted work.

## Team Members and Responsibilities

| Team Member | Responsibility | Branch |
|---|---|---|
| Student 1 | Data Preparation and Base NTP | `feature/base-ntp-s1` |
| Student 2 | MTP Implementation and Training | `feature/mtp-s2` |
| Student 3 | Testing, Evaluation and Comparison | `feature/evaluation-s3` |
| Student 4 | Research, Proposal and Documentation | `feature/research-s4` |

All team members contribute to the research paper and technical discussion.

## Roadmap

### Phase 1 (Week 11)

- [x] Prepare dataset and data splits.
- [x] Implement tokenization pipeline.
- [x] Implement and train Base NTP.
- [x] Implement and train Standard MTP.
- [x] Test target shifting and masking.
- [x] Verify gradient flow.
- [x] Implement unified evaluation.
- [x] Compare Base NTP and Standard MTP.
- [x] Prepare literature review.
- [x] Draft improvement proposal.
- [x] Prepare draft research paper.
- [x] Verify all 91 existing tests.
- [x] Reproduce comparison artifacts.
- [ ] Verify original checkpoint access and provenance.
- [ ] Complete final team review.

### Phase 2 (Week 13)

- [ ] Implement the proposed improvement (`aux_weight`, `--schedule`, per-head loss logging, `--seed`).
- [ ] Extend the evaluator (`--split test`, head-2 metrics).
- [ ] Train and evaluate Improved MTP.
- [ ] Compare all three models; run the two ablations (reverse schedule, constant 0.1).
- [ ] Analyze results, including negative results.
- [ ] Complete the final IEEE paper (two-column, 4-6 pages excluding references).
- [ ] Prepare the final demonstration.

## Project Management

Tasks are organized with GitHub Issues, feature branches and milestones:
[Issues](https://github.com/Maliii21/MTP-Model-Improvement/issues) · [Milestones](https://github.com/Maliii21/MTP-Model-Improvement/milestones)

## References and Resources

- [DistilGPT2](https://huggingface.co/distilbert/distilgpt2)
- [WikiText-2](https://huggingface.co/datasets/Salesforce/wikitext)
- [Hugging Face Transformers](https://huggingface.co/docs/transformers/)
- [PyTorch](https://pytorch.org/docs/stable/)
- Gloeckle et al., *Better & Faster Large Language Models via Multi-token Prediction*, [arXiv:2404.19737](https://arxiv.org/abs/2404.19737)
- Chen et al., *GradNorm*, [PMLR 80](https://proceedings.mlr.press/v80/chen18a.html)
- Kendall et al., *Multi-Task Learning Using Uncertainty to Weigh Losses*, [arXiv:1705.07115](https://arxiv.org/abs/1705.07115)
