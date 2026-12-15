# Bonus: KV Cache for Efficient LLM Inference

## 1. Objective

This bonus investigates Key-Value (KV) caching as an alternative inference optimization technique that is independent of Multi-Token Prediction (MTP).

The objective is to reduce autoregressive generation latency and improve token throughput while preserving the generated output, without modifying model weights or performing additional training.

## 2. Background

During standard autoregressive generation without caching, the model processes the entire growing sequence at every decoding step.

KV caching stores previously computed attention keys and values in each Transformer layer. After the initial prompt-processing stage (prefill), subsequent decoding steps process only the newly generated token while reusing the cached states.

For a sequence of length T, the attention computation per decoding step is reduced from O(T²) for full-sequence recomputation to O(T) for single-token cached decoding, after prefill.

This optimization does not require additional prediction heads, model parameters, or training.

## 3. Implementation

Two explicit greedy generation loops were implemented:

- `generate_without_cache`: processes the complete sequence at every decoding step with caching disabled.
- `generate_with_cache`: processes the initial prompt and subsequently passes only the newest token together with the stored key-value states.

Both implementations use the same model weights and greedy token selection.

The underlying Transformer architecture and cache functionality are reused from Hugging Face Transformers. The generation loops, benchmarking procedure, correctness tests, and experimental analysis were developed for this project with AI-assisted development.

### Files

| File | Description |
|---|---|
| `bonus/kv_cache.py` | Baseline and cached generation implementations |
| `bonus/benchmark.py` | GPU inference benchmarking |
| `tests/test_kv_cache.py` | Correctness and cache behavior tests |
| `results/bonus/raw_results.csv` | Individual paired measurements |
| `results/bonus/summary_results.csv` | Aggregated experimental results |
| `results/bonus/benchmark_config.json` | Benchmark configuration |

## 4. Experimental Setup

| Setting | Value |
|---|---|
| Model | DistilGPT2 |
| Checkpoint | Phase 2 Base NTP, seed 42, final checkpoint |
| Model parameters | 81,912,576 |
| GPU | NVIDIA Tesla T4 |
| Python | 3.13.18 |
| PyTorch | 2.14.1+cu130 |
| Transformers | 5.22.1 |
| CUDA | 13.0 |
| Precision | FP32 |
| Batch size | 1 |
| Decoding | Greedy |
| Number of prompts | 5 |
| Generated tokens | 32, 64, 128 |
| Warm-up runs | 2 per method and setting |
| Measured repetitions | 3 per method and setting |
| Paired measurements | 45 |
| Measured generation runs | 90 |
| Early stopping at EOS | Disabled |

The same checkpoint, prompts, hardware, precision, and decoding settings were used for both methods.

Execution order was alternated across repetitions to reduce order-related measurement bias.

No additional training was performed.

## 5. Evaluation Metrics

- **Latency:** Wall-clock generation time in seconds, measured with CUDA synchronization before and after generation. Model loading, tokenization, and output decoding are excluded.
- **Throughput:** Number of newly generated tokens divided by generation latency.
- **Speedup:** Baseline latency divided by cached latency for each paired measurement.
- **Peak GPU memory:** Maximum allocated GPU memory during generation, including model weights, measured in GiB.
- **Exact output agreement:** Whether both methods produce identical generated token sequences.
- **Token agreement:** Fraction of generated token positions that match.

Results are aggregated across 15 paired measurements for each generation length.

## 6. Experimental Results

### Latency and Throughput

| Generated tokens | Baseline latency (s) | Cached latency (s) | Baseline tokens/s | Cached tokens/s |
|---:|---:|---:|---:|---:|
| 32 | 0.167278 | 0.155230 | 191.458640 | 206.624046 |
| 64 | 0.381351 | 0.327484 | 170.115577 | 197.381616 |
| 128 | 0.822093 | 0.687473 | 156.708623 | 188.469639 |

### Speedup, Memory, and Correctness

| Generated tokens | Speedup (mean ± SD) | Baseline memory (GiB) | Cached memory (GiB) | Exact matches |
|---:|---:|---:|---:|---:|
| 32 | 1.080 ± 0.060 | 0.328288 | 0.316244 | 15/15 |
| 64 | 1.166 ± 0.097 | 0.341228 | 0.317219 | 15/15 |
| 128 | 1.202 ± 0.078 | 0.365603 | 0.319599 | 15/15 |

Speedup is reported as the mean of individual paired speedup ratios. SD denotes the sample standard deviation.

### Main Findings

- KV caching reduced mean generation latency at all three tested generation lengths.
- The largest mean speedup was approximately 1.202× at 128 generated tokens.
- At 128 tokens, mean latency decreased by approximately 16.38%.
- Mean throughput increased from 156.71 to 188.47 tokens per second at 128 generated tokens.
- Mean peak allocated GPU memory decreased by approximately 12.58% at 128 generated tokens.
- All 45 paired measurements produced identical generated token sequences, achieving 100% exact output agreement.

## 7. Discussion and Trade-offs

The measured speedup increased with generation length, consistent with the reduction in repeated computation provided by KV caching.

Although KV caching requires additional storage for attention states, the cached implementation exhibited lower peak allocated GPU memory in these experiments.

A possible explanation is that the uncached implementation repeatedly processes the complete sequence and computes vocabulary logits for all sequence positions, whereas cached decoding processes one new token after prefill.

This does not imply that KV caching always reduces memory consumption. Cache storage grows with sequence length, batch size, and model size.

The results demonstrate an inference improvement without additional training, prediction heads, or model parameters.

## 8. Limitations

- Experiments were conducted using one DistilGPT2 checkpoint and one GPU type.
- Only five short prompts and three generation lengths were evaluated.
- Experiments used FP32 precision and batch size one.
- Generation was restricted to greedy decoding with a fixed number of new tokens.
- Exact output agreement demonstrates preservation of generated token sequences for the tested inputs, rather than an independent assessment of linguistic quality.
- The comparison is against an explicit uncached generation baseline, not against modern inference engines that already use KV caching.
- The uncached baseline computes logits for all sequence positions, which may contribute to the observed performance difference.
- Performance improvements may vary across individual measurements, hardware configurations, model sizes, and context lengths.

## 9. Reproduction

Install the project dependencies and make the Phase 2 Base NTP seed 42 final checkpoint available locally.

Run the correctness tests from the repository root:

```bash
python -m pytest tests/test_kv_cache.py -v
```

Run the GPU benchmark:

```bash
python -m bonus.benchmark --checkpoint /path/to/base_ntp/seed_42/final --output_dir runs/bonus/kv_cache
```

A CUDA-enabled GPU is required for benchmarking.

The output directory must be empty or must not already exist.

The benchmark generates:

- `raw_results.csv`
- `summary_results.csv`
- `benchmark_config.json`

The reported experiments used implementation commit `c0d9269`.

The experimental results were committed in `ad9084e`.

## 10. Conclusion

KV caching provides an effective alternative inference optimization independent of Multi-Token Prediction.

On DistilGPT2 with an NVIDIA Tesla T4 GPU, it achieved a maximum mean speedup of approximately 1.202× across the tested generation lengths while preserving identical generated token sequences in all 45 paired comparisons.

These results demonstrate the practical benefits of reusing attention states during autoregressive generation under the evaluated conditions.

## 11. References

1. Vaswani et al., "Attention Is All You Need," 2017. https://arxiv.org/abs/1706.03762
2. Radford et al., "Language Models are Unsupervised Multitask Learners," 2019. https://cdn.openai.com/better-language-models/language_models_are_unsupervised_multitask_learners.pdf
3. Hugging Face Transformers, "How caching works." https://huggingface.co/docs/transformers/main/cache_explanation
4. Hugging Face Transformers, "Cache strategies." https://huggingface.co/docs/transformers/en/kv_cache

## 12. Working Demo

[Open the KV Cache Live Demo in Google Colab](https://colab.research.google.com/drive/1p8cUWDteNiDF_wqVMIlA7WGcJpkeSwg9)

The interactive demonstration allows users to change the prompt and generation length and compare uncached and cached greedy decoding.

A successful demonstration on Tesla T4 with 128 generated tokens achieved:

| Metric | Without Cache | With Cache |
|---|---:|---:|
| Latency (s) | 0.749637 | 0.622955 |
| Throughput (tokens/s) | 170.749423 | 205.472228 |
| Peak GPU memory (GiB) | 0.365605 | 0.319629 |

- Measured speedup: 1.2034×
- Exact output match: True
- Token agreement: 100%

These values represent a single demonstration run, separate from the aggregated benchmark results.

The notebook requires access to the Phase 2 Base NTP seed 42 final checkpoint and a CUDA-enabled runtime.