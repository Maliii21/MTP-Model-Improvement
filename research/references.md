# References and Literature Review (Issue 13)

**Branch:** `feature/research-s4` | **Prepared:** 2 December 2026 | **Status:** draft for team review

## 1. Scope and verification

Three sources were opened and read (abstract, method and experimental sections) before being summarized. Bibliographic details were checked against the arXiv and PMLR pages.

| # | Source | Verified against |
|---|---|---|
| [1] | Gloeckle et al., *Better & Faster Large Language Models via Multi-token Prediction*, arXiv:2404.19737, 2024 | arXiv abstract page and full text (v1, 30 Apr 2024) |
| [2] | Chen et al., *GradNorm: Gradient Normalization for Adaptive Loss Balancing in Deep Multitask Networks*, ICML 2018, PMLR 80:794–803 | PMLR page and full PDF |
| [3] | Kendall, Gal, Cipolla, *Multi-Task Learning Using Uncertainty to Weigh Losses for Scene Geometry and Semantics*, arXiv:1705.07115, 2018 | arXiv abstract page and full text (v3, 24 Apr 2018) |

> **Important limit.** None of these sources tests a *scheduled* auxiliary weight on a fine-tuned small language model. They motivate the question; they do **not** show that our schedule works. That has to be shown by our Phase 2 experiments.

---

## 2. Source summaries

### [1] Gloeckle et al. (2024): Multi-token prediction

**Method.** A shared transformer trunk feeds *n* independent output heads. At position *t*, head *i* predicts token *x(t+i)*. The training loss is written as the sum of the per-head cross-entropies (no per-head weights). Each head is a transformer layer on top of the trunk, followed by a shared unembedding matrix. At inference the next-token head is used alone, or the extra heads are used for self-speculative decoding. To save memory, the paper runs each head's forward and backward pass one after another, which lowers peak memory from O(nV + d) to O(V + d).

**Evidence.**
- Models of 300M to 13B parameters trained on code. 13B models solve 12% more HumanEval and 17% more MBPP problems than comparable next-token models (abstract).
- Best code results with n = 4 at 7B scale (Table 1). Up to 3x faster inference with self-speculative decoding.
- Comparisons are parameter-matched: extra head layers are removed from the trunk.
- **Small models do not benefit.** Fig. 3 reports that multi-token models are worse than the baseline at small sizes and better at scale (the 0.3B and 0.6B rows of Table S7 show it).
- On natural language (7B, 200B tokens), the 2-token model matches the baseline on multiple-choice benchmarks and the 4-token model regresses slightly. Summarization ROUGE-L improves on average (+0.51 for 2-token at 200B tokens).
- Fine-tuning an existing Llama 2 with a 4-token loss gave no significant improvement (Table S6). The authors suggest the new loss changes the initialization too abruptly.
- Training-time overhead for n = 2 is 2–7% across model sizes (Table S5). The future-work section names loss balancing as a way to choose *n*.
- The authors say likelihood-based benchmarks are not well suited to measuring the generative gains they target.

**Connection to our project.** This is the origin of the MTP objective we implement. Our standard MTP differs from it in several ways that must be disclosed in the paper:

| Aspect | Gloeckle et al. | This project |
|---|---|---|
| Model | Trained from scratch, 0.3B–13B | Pretrained DistilGPT2 (82M), fine-tuned |
| Extra head | Transformer layer, shared unembedding | New bias-free linear head (untied), +38.6M parameters |
| Parameter budget | Matched to the baseline | **Not matched** (81.9M vs 120.5M) |
| Head weights | Unweighted sum | L1 + 0.5·L2 (team choice) |
| Memory handling | Sequential head backward | Both heads' logits materialized together |
| Budget | 10^10–10^12 tokens | 500 updates, about 1.03M input tokens |

**What it does not establish for us.** It does not show that two-head MTP lowers validation perplexity for a small fine-tuned model. Its cautions on small scale and on fine-tuning are consistent with, but do not prove, the NTP-over-MTP result we observed.

### [2] Chen et al. (2018): GradNorm

**Method.** Total loss is L(t) = Σ w_i(t)·L_i(t), with w_i(0) = 1. On the last shared layer, the method measures each task's gradient norm G_i = ‖∇(w_i·L_i)‖₂ and a relative inverse training rate r_i, built from L_i(t)/L_i(0) divided by its average over tasks. The target norm is the average norm times r_i^α. An L1 loss between actual and target norms is differentiated with respect to w_i only, the weights are updated, and then renormalized so that Σ w_i = T. The only hyperparameter is the asymmetry α.

**Evidence.**
- NYUv2 (depth, segmentation, normals, keypoints). With α = 1.5 it improved on equal weights for all three tasks in Table 1 (depth RMS 0.925 vs 0.944 m; segmentation error 67.8 vs 70.1; normals error 0.174 vs 0.192).
- Matched or beat the best of 100 random static weightings in one run, compared at 15,000 training steps.
- About 5% extra training time on NYUv2 when applied to the last shared layer.
- It sometimes suppresses a fast-learning task's weight strongly (depth below 0.10), which the authors read as a regularization effect.

**Connection to our project.** GradNorm is the closed-loop alternative to our idea: weights respond to measured gradients and loss ratios. Our proposal is deliberately **open-loop**: λ depends only on the update index *t*, needs no extra backward pass and adds no hyperparameter beyond the endpoints. GradNorm also keeps Σ w_i fixed; our schedule keeps the *time-average* of λ equal to the standard 0.5 (design choice, not a claim from the paper).

**What it does not establish for us.** Tasks there are different vision problems. Here the auxiliary head sees the same text and the same cross-entropy units, so "tasks training at different rates" maps only loosely. Nothing in the paper concerns language-model heads.

### [3] Kendall, Gal and Cipolla (2018): Uncertainty weighting

**Method.** Each task gets a learned homoscedastic uncertainty σ_i. The loss is Σ (1/(2σ_i²))·L_i + log σ_i for regression terms, and (1/σ_i²)·L_i + log σ_i for classification (cross-entropy) terms. The network learns s = log σ² jointly with its weights. A larger uncertainty lowers a task's weight, and the log term stops the weights from collapsing.

**Evidence.**
- Performance depends strongly on the relative task weights (Fig. 2), and fixed grid-searched weights are expensive.
- Tiny CityScapes (128x256): segmentation IoU 59.4% (single task), 50.1% (unweighted three-task sum), 62.8% (approximate optimal static weights), 63.4% (three-task uncertainty weighting).
- Learned weights change during training. The uncertainty terms usually shrink, which raises the effective learning rate. The authors compensate with learning-rate annealing.

**Connection to our project.** It supports the premise that the weight on an auxiliary objective matters and can reasonably vary over training. In this scheme a task's weight tends to rise as its loss falls; GradNorm's paper describes uncertainty weighting as behaving like w_i ∝ 1/L_i. A freshly initialized second head starts with a high loss, so loss-driven weighting would down-weight it early and raise its weight as it learns. That is the same direction as our schedule. This is our interpretation and **not** evidence for the linear shape or the 0.1 and 0.9 endpoints.

**What it does not establish for us.** Experiments are on scene understanding with mixed regression and classification units, a setting where weights compensate for different scales. Our two heads share one loss type and scale.

---

## 3. Implications for the experiment design

1. **Expect a hard setting.** Sources [1] and the Llama 2 fine-tuning result in its Table S6 suggest benefits are least likely for small or fine-tuned models. A null or negative result is plausible and must be reported.
2. **Weights are worth ablating.** [3] shows sensitivity to relative weights. This is why the reverse schedule and the constant-0.1 ablations are included.
3. **Perplexity is not the metric MTP was designed for.** [1] reports gains on generative tasks and says likelihood benchmarks are poor discriminators. We keep validation perplexity as the declared target (a team decision) and add the +2 head's own validation loss as a diagnostic.
4. **Log per-head losses.** Neither [2] nor [3] can be applied or compared without seeing L1 and L2 separately over training. The current logs record only the weighted total.

## 4. Supporting citations used in the paper

| Citation | Used for | Check status |
|---|---|---|
| Merity et al., *Pointer Sentinel Mixture Models*, ICLR 2017, arXiv:1609.07843 | WikiText-2 | Verified (arXiv page, ICLR 2017 header) |
| Radford et al., *Language Models are Unsupervised Multitask Learners*, OpenAI, 2019 | GPT-2 architecture | Standard reference; **confirm details before submission** |
| Sanh et al., *DistilBERT, a distilled version of BERT*, arXiv:1910.01108, 2019 | DistilGPT2 distillation | Standard reference; **confirm before submission** |
| Wolf et al., *Transformers: State-of-the-Art Natural Language Processing*, EMNLP 2020 (System Demonstrations), pp. 38–45 | Hugging Face Transformers | **Confirm before submission** |
| Paszke et al., *PyTorch: An Imperative Style, High-Performance Deep Learning Library*, NeurIPS 2019 | PyTorch | **Confirm before submission** |
| Loshchilov and Hutter, *Decoupled Weight Decay Regularization*, ICLR 2019, arXiv:1711.05101 | AdamW | Title confirmed in [1]'s reference list; **confirm venue details** |

## 5. Reused code and tools

The implementation uses Hugging Face Transformers (`AutoModelForCausalLM`, `distilbert/distilgpt2`), Hugging Face Datasets (`Salesforce/wikitext`, `wikitext-2-raw-v1`) and PyTorch. No code from the cited papers is identified in the repository. The team should confirm this and list any snippets adapted from elsewhere (see the AI-assistance and reuse disclosure in the paper).

## 6. BibTeX

BibTeX entries for all sources are in `research/draft_paper/references.bib`.
