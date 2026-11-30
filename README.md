
# Multi-Token Prediction (MTP) Model Improvement

## Project Overview

This project investigates Multi-Token Prediction (MTP) as an alternative to standard Next-Token Prediction (NTP) in causal language models.

The main objective is to implement, evaluate, and improve an MTP model under controlled and reproducible experimental conditions.

## Project Objectives

- Implement a baseline Next-Token Prediction model.
- Implement a standard Multi-Token Prediction model.
- Verify target shifting, masking, and gradient flow.
- Compare NTP and MTP under identical experimental conditions.
- Propose a research-based improvement to standard MTP.
- Evaluate the proposed improvement in Phase 2.

## Selected Technologies

| Component | Selection |
|---|---|
| Programming Language | Python |
| Deep Learning Framework | PyTorch |
| Model Library | Hugging Face Transformers |
| Pretrained Backbone | DistilGPT2 |
| Dataset | WikiText-2 |
| Tokenizer | GPT-2 Tokenizer |
| Environment | Google Colab |
| GPU | NVIDIA T4 |
| Version Control | Git and GitHub |
| Testing Framework | Pytest |

## Model Architecture

### 1. Base NTP

The baseline model predicts the next token using a single prediction head.

- Backbone: DistilGPT2
- Prediction heads: 1
- Target offset: +1
- Loss function: Cross-Entropy Loss

### 2. Standard MTP

The standard MTP model predicts multiple future tokens using a shared backbone and two prediction heads.

- Backbone: DistilGPT2
- Head 1: Next token (offset +1)
- Head 2: Future token (offset +2)
- Loss function: Weighted Cross-Entropy Loss

Standard MTP loss:

L_MTP = L1 + 0.5 * L2

### 3. Improved MTP (Phase 2)

The proposed improvement is Dynamic Loss Weighting.

Instead of using a fixed auxiliary loss weight, the proposed method gradually increases the second prediction head weight during training.

L_Improved = L1 + lambda(t) * L2

Proposed weight schedule:

- Initial weight: 0.1
- Final weight: 0.9
- Schedule: Linear
- Primary target metric: Validation Perplexity

The proposed method will be justified through research references and evaluated in Phase 2.

## Dataset

The project uses the WikiText-2 dataset.

- Dataset name: Salesforce/wikitext
- Configuration: wikitext-2-raw-v1
- Training split: train
- Validation split: validation
- Testing split: test

All models will use the same dataset splits, tokenizer, and preprocessing pipeline to ensure a fair comparison.

## Training Configuration

| Parameter | Value |
|---|---|
| Pretrained Model | distilbert/distilgpt2 |
| Sequence Length | 128 |
| Batch Size | 4 |
| Gradient Accumulation Steps | 4 |
| Effective Batch Size | 16 |
| Learning Rate | 5e-5 |
| Optimizer | AdamW |
| Weight Decay | 0.01 |
| Maximum Optimizer Steps | 500 (provisional) |
| Precision | FP16 |
| Random Seed | 42 |
| MTP Heads | 2 |
| Standard Loss Weights | 1.0, 0.5 |

The shared configuration is maintained in:

`configs/shared_config.yaml`

A short pilot experiment will be conducted before final training to verify GPU memory usage and execution time. Any changes to the training budget will be applied consistently across models.

## Evaluation Metrics

The following metrics will be used to compare the models:

- Validation Cross-Entropy Loss
- Validation Perplexity (PPL)
- Top-1 Token Accuracy
- Training Time
- Peak GPU Memory Usage

All language modeling metrics will be calculated using the main next-token prediction head and valid target tokens.

## Repository Structure

```text
MTP-Model-Improvement/
├── configs/
│   ├── shared_config.yaml
│   ├── base_config.yaml
│   └── mtp_config.yaml
├── data/
│   ├── data_pipeline.py
│   └── tokenization.py
├── models/
│   ├── base_ntp.py
│   └── mtp/
│       ├── mtp_model.py
│       └── loss.py
├── training/
│   ├── train_ntp.py
│   └── train_mtp.py
├── tests/
│   ├── test_shifting.py
│   ├── test_masking.py
│   └── test_gradients.py
├── evaluation/
│   ├── evaluate.py
│   └── compare.py
├── results/
│   ├── metrics.csv
│   ├── figures/
│   └── logs/
├── research/
│   ├── proposal.md
│   ├── references.md
│   └── draft_paper/
├── requirements.txt
├── .gitignore
└── README.md
```

## Team Members and Responsibilities

| Team Member | Responsibility | Branch |
|---|---|---|
| Student 1 | Data Preparation and Base NTP | feature/base-ntp |
| Student 2 | MTP Implementation and Training | feature/mtp |
| Student 3 | Testing, Evaluation and Comparison | feature/evaluation |
| Student 4 | Research, Proposal and Documentation | feature/research |

All team members contribute to the research paper and technical discussion.

## Project Roadmap

### Phase 1 - Week 11

- [ ] Prepare dataset and reproducible data splits.
- [ ] Implement tokenization pipeline.
- [ ] Implement and train Base NTP.
- [ ] Implement and train Standard MTP.
- [ ] Test target shifting and masking.
- [ ] Verify gradient flow.
- [ ] Implement unified evaluation.
- [ ] Compare Base NTP and Standard MTP.
- [ ] Research and propose an improvement.
- [ ] Prepare the draft research paper.

### Phase 2 - Week 13

- [ ] Implement the proposed improvement.
- [ ] Train and evaluate Improved MTP.
- [ ] Compare all three models.
- [ ] Conduct at least two ablation studies.
- [ ] Analyze experimental results.
- [ ] Complete the final IEEE research paper.
- [ ] Prepare the final demonstration.

## Installation

Clone the repository:

```bash
git clone https://github.com/Maliii21/MTP-Model-Improvement.git
cd MTP-Model-Improvement
```

Install dependencies once requirements.txt is finalized:

```bash
pip install -r requirements.txt
```

## Planned Execution Commands

The following commands will be available after implementation is completed.

### Train Base NTP

```bash
python -m training.train_ntp
```

### Train Standard MTP

```bash
python -m training.train_mtp
```

### Run Unit Tests

```bash
python -m pytest tests/ -v
```

### Evaluate Models

```bash
python -m evaluation.evaluate
```

### Compare Results

```bash
python -m evaluation.compare
```

## Experimental Results

Results will be updated after training and evaluation.

| Metric | Base NTP | Standard MTP | Improved MTP |
|---|---|---|---|
| Validation Loss | Pending | Pending | Phase 2 |
| Perplexity | Pending | Pending | Phase 2 |
| Top-1 Accuracy | Pending | Pending | Phase 2 |
| Training Time | Pending | Pending | Phase 2 |
| Peak GPU Memory | Pending | Pending | Phase 2 |

## Reproducibility

To ensure a fair and reproducible comparison:

- Use the same pretrained backbone checkpoint.
- Use the same dataset splits and tokenizer.
- Use the same preprocessing pipeline.
- Fix the random seed.
- Match the training budget across models.
- Use the same evaluation procedure.
- Record training configurations and experimental logs.
- Document hardware and software versions.

## Project Management

Project tasks are organized using GitHub Issues, feature branches, milestones, and a project board.

- [GitHub Issues](https://github.com/Maliii21/MTP-Model-Improvement/issues)
- [Project Milestones](https://github.com/Maliii21/MTP-Model-Improvement/milestones)

## References and Resources

- [DistilGPT2](https://huggingface.co/distilbert/distilgpt2)
- [WikiText-2 Dataset](https://huggingface.co/datasets/Salesforce/wikitext)
- [Hugging Face Transformers](https://huggingface.co/docs/transformers/)
- [PyTorch Documentation](https://pytorch.org/docs/stable/)

Research references will be maintained in `research/references.md`.

## Project Status

Phase 1 - In Progress

This repository is being developed as part of an academic project for Selected Topics in Artificial Intelligence.
