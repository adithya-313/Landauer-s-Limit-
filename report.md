# Phase 8 — Comparison Dashboard Report
Generated: 2026-10-01 07:46 UTC

> **Scope:** `agent_enabled=False` records only (baseline, no agent layer).

## Dashboard 1: Compute Engine & Quantization Matrix

| Engine | Quant | Concurrency | Requests | Mean TTFT (s) | p95 TTFT (s) | Mean Latency (ms) | p95 Latency (ms) | Throughput (50-tok) | Cost / 1k tok (INR) | Error Rate |
|--------|-------|-------------|----------|---------------|--------------|-------------------|------------------|------------------------|---------------------|------------|
| colab_cloud | none | 1 | 9 | 0.472 | 1.313 | 8810.9 | 17437.0 | 8.2 | 0.002150 | 0.0% |
| colab_cloud | none | 10 | 210 | 0.470 | 3.016 | 2940.6 | 11672.0 | 1241.8 | 0.000053 | 0.0% |
| custom_runtime | int4 | 1 | 20 | 0.762 | 13.703 | 3149.2 | 16578.0 | 355.1 | 0.003063 | 0.0% |
| custom_runtime | int4 | 10 | 127 | 3.071 | 7.140 | 5185.6 | 11015.0 | 1135.3 | 0.000839 | 0.0% |
| llamacpp_local | gguf_q4 | 1 | 22 | 0.998 | 0.063 | 2743.6 | 5782.0 | 386.8 | 0.005573 | 0.0% |
| llamacpp_local | gguf_q4 | 10 | 92 | 6.506 | 19.594 | 7314.9 | 22500.0 | 1328.9 | 0.002452 | 0.0% |
| llamacpp_local | gguf_q4 | 50 | 152 | 31.258 | 91.422 | 32105.2 | 93094.0 | 511.3 | 0.002634 | 0.0% |
| vllm_local | awq | 1 | 53 | 0.033 | 0.047 | 1223.5 | 4078.0 | 1560.2 | 0.003245 | 0.0% |
| vllm_local | awq | 10 | 604 | 0.041 | 0.093 | 1016.0 | 4594.0 | 1259.6 | 0.000289 | 0.0% |
| vllm_local | awq | 50 | 1646 | 0.205 | 0.469 | 1871.9 | 7859.0 | 370.7 | 0.000110 | 0.0% |

> **Note:** ITL (inter-token latency) is not recorded in telemetry — the orchestrator only captures wall-clock TTFT (first byte) and total latency.
> **Note:** Throughput is estimated as `max_tokens=50 / latency_seconds`. This assumes every request generated exactly 50 tokens, which may not hold for requests that hit the EOS token early or errored.
> **Note:** Cost is GPU electricity only: the run's nvidia-smi power readings, one per second, at 7.20 INR per kWh (Kerala State Electricity Board Ltd (KSEB), LT-I Domestic, telescopic slab 151-200 units/month, energy charge only, effective 2025-04-01). It assumes 50 tokens per successful request and includes the energy used by failed requests. Requests answered by the semantic cache (hit rate in Dashboard 2A) also count as tokens but use almost no GPU energy, so generating tokens on the engine alone costs more than shown. The colab_cloud cost covers only the local laptop GPU; the remote Colab GPU was not measured, so its true cost is higher.
> **Note:** Cache hit rate per combination is not available in telemetry records (reported separately in Dashboard 2).
> **Note:** llamacpp_local ran with OLLAMA_NUM_PARALLEL=1 (n_slots=1, confirmed from the Ollama server.log), so at concurrency 50 requests were served one at a time and queued behind each other. This explains its 91.4 s p95 TTFT at concurrency 50. During a separate diagnostic rerun (its data is not included in this report), VRAM stayed flat at about 2.6 of 6.1 GB and GPU utilization was 85-94%, which rules out memory pressure. vLLM uses continuous batching, which is why vllm_local stayed under 0.5 s. All table values above come from the original benchmark runs; none were re-measured.

## Dashboard 2: Semantic Cache & Prefix Cache Efficiency

### 2A: Semantic Cache (Phase 4 - FAISS Dual-Lock)

| Metric | Value |
|--------|-------|
| Total Lookups | 2935 |
| Hit Count | 1446 |
| Miss Count | 1489 |
| Hit Rate | 49.3% |
| Mean Lookup Latency | 5.25 ms |
| p95 Lookup Latency | 16.00 ms |
| Mean Latency (Hits) | 9.74 ms |
| Mean Latency (Misses) | 0.89 ms |

> Source: `semantic_cache_events.jsonl`

### 2B: Prefix Cache (Phase 6d - KV Block Hash Reuse)

| Metric | Value |
|--------|-------|
| Total Requests with Prefix Data | 89 |
| Prefix Hit Count | 88 |
| Prefix Miss Count | 1 |
| Prefix Hit Rate | 98.9% |
| Mean Tokens Saved per Hit | 30.4 |
| Mean TTFT (Hits) | 4.422 s |
| Mean TTFT (Misses) | 0.647 s |
| TTFT Reduction from Hits | -583.3% |

> Source: `batch_events.jsonl` (prefix_stats sub-records)
> **Note:** Prefix cache data comes from Phase 6d traffic through the custom runtime only, not from semantic cache lookups.

## Dashboard 3: Quantization Quality Drift

| Engine | Quant | Prompts | Mean Cosine | Min Cosine | p5 Cosine | Prompts < 0.80 |
|--------|-------|---------|-------------|------------|-----------|---------------|
| custom_runtime (INVALID – corrupted output, suspected engine bug — see note) | int4 | 20 | not scored | not scored | not scored | not scored |
| llamacpp_local | gguf_q4 | 20 | 0.8302 | 0.0460 | 0.7237 | 5 |
| vllm_local | awq | 20 | 0.8112 | 0.0460 | 0.7159 | 7 |

### 3 Lowest-Scoring Prompts per Engine

| Engine | Rank | Prompt ID | Cosine | Prompt (first 70 chars) |
|--------|------|-----------|--------|-------------------------|
| custom_runtime (INVALID – corrupted output, suspected engine bug — see note) | 1 | 5YspPQK_126 | 0.0460 | Transcription factors are proteins that influence the ability of th... |
| custom_runtime (INVALID – corrupted output, suspected engine bug — see note) | 2 | A2CrMAR_0 | 0.1255 | You're naval ravikant, how'll you solve a startup problem related w... |
| custom_runtime (INVALID – corrupted output, suspected engine bug — see note) | 3 | AgmrRcN_0 | 0.3184 | Please compose a humorous poem to my friend and Hare Krishna devote... |
| llamacpp_local | 1 | 5YspPQK_126 | 0.0460 | Transcription factors are proteins that influence the ability of th... |
| llamacpp_local | 2 | AQVAB0b_0 | 0.7237 | Explain this salesforce database trigger Please write in English la... |
| llamacpp_local | 3 | AgmrRcN_0 | 0.7625 | Please compose a humorous poem to my friend and Hare Krishna devote... |
| vllm_local | 1 | 5YspPQK_126 | 0.0460 | Transcription factors are proteins that influence the ability of th... |
| vllm_local | 2 | AQVAB0b_0 | 0.7159 | Explain this salesforce database trigger Please write in English la... |
| vllm_local | 3 | AgmrRcN_0 | 0.7357 | Please compose a humorous poem to my friend and Hare Krishna devote... |

> **Note:** Reference = Qwen/Qwen2.5-1.5B-Instruct in fp16 (transformers, greedy decoding, max 128 new tokens). Every engine answered the same 20 drift_eval prompts (first user turn) with temperature 0 and max 128 tokens. Cosine = similarity between all-MiniLM-L6-v2 embeddings of the reference answer and the engine's answer: it measures closeness in meaning, not correctness. p5 uses the nearest-rank method (index int(N*0.05) of the ascending list). Engines that could not run on the test machine are not listed. Source: drift_eval_results.jsonl (written by drift_eval.py).
> **Note:** custom_runtime invalidity: custom_runtime outputs are marked INVALID / not scored (corrupted output, suspected engine bug — see note), excluded from the comparison. The output degenerates into repeated tokens (such as 'haveot', 'tootot', 'havehavehave...', and chained commas), and a control run with the prefix cache off was also corrupted. Because the degradation is suspected to be runtime engine malfunction rather than standard 4-bit quantization error, its score must not read as a quantization-quality result.
> **Note:** Metric limits: MiniLM cosine similarity penalizes length differences (the prompt where every engine answered only 'True' scored 0.046); n=20, so each prompt is 5% of a mean.
> **Note:** Configuration parity: Confirmed that the fp16 reference and all candidate engines used the exact same chat template (Qwen2.5 chat template), no extra system prompt beyond the default ('You are Qwen, created by Alibaba Cloud. You are a helpful assistant.'), and the same max_tokens=128.

## Dashboard 4: SLA / Error Budget

### SLO Definitions

| Tier    | Metric      | Target   |
|---------|-------------|----------|
| Premium | p95 TTFT    | <= 1.0 s |
| Free    | p95 TTFT    | <= 3.0 s |

### Overall Attainment (Premium Tier)

- **Sample count (successful requests with TTFT):** 2935
- **Observed p95 TTFT:** 5.938 s
- **SLO target:** 1.0 s
- **SLO status:** MISSED
- **Slower than the target:** 7.5% of requests (5% allowed)
- **Error budget consumed:** 149% (above 100% means more slow requests than allowed)

### Per-Combination Attainment

| Engine | Quant | Concurrency | p95 TTFT (s) | SLO Target (s) | Met? |
|--------|-------|-------------|--------------|----------------|------|
| colab_cloud | none | 1 | 1.313 | 1.0 | NO |
| colab_cloud | none | 10 | 3.016 | 1.0 | NO |
| custom_runtime | int4 | 1 | 13.703 | 1.0 | NO |
| custom_runtime | int4 | 10 | 7.140 | 1.0 | NO |
| llamacpp_local | gguf_q4 | 1 | 0.063 | 1.0 | YES |
| llamacpp_local | gguf_q4 | 10 | 19.594 | 1.0 | NO |
| llamacpp_local | gguf_q4 | 50 | 91.422 | 1.0 | NO |
| vllm_local | awq | 1 | 0.047 | 1.0 | YES |
| vllm_local | awq | 10 | 0.093 | 1.0 | YES |
| vllm_local | awq | 50 | 0.469 | 1.0 | YES |

> **Note:** Free-tier SLO (p95 TTFT < 3.0s) cannot be evaluated — all benchmark traffic was sent as premium tier.

## Appendix

### A1: KV Fragmentation Over Time (Phase 6c proof data)

| Timestamp (unix) | Allocated Blocks | Free Blocks | Fragmentation Ratio |
|------------------|------------------|-------------|---------------------|
| 1789829104.74 | 3 | 17 | 0.2708 |
| 1789829105.74 | 3 | 17 | 0.1458 |
| 1789829106.77 | 4 | 16 | 0.1250 |
| 1789829107.79 | 5 | 15 | 0.1375 |
| 1789829108.82 | 6 | 14 | 0.1458 |
| 1789829109.88 | 6 | 14 | 0.0104 |
| 1789829110.88 | 7 | 13 | 0.0357 |
| 1789829111.95 | 8 | 12 | 0.0312 |
| 1789829112.97 | 9 | 11 | 0.0347 |
| 1789829114.00 | 10 | 10 | 0.0437 |
| 1789829115.05 | 11 | 9 | 0.0455 |
| 1789829116.09 | 12 | 8 | 0.0469 |
| 1789829117.15 | 13 | 7 | 0.0481 |
| 1789829118.16 | 14 | 6 | 0.0580 |

### A2: Batch Size Over Time (Phase 6b proof data)

| Timestamp (unix) | Active Requests | Tokens Processed |
|------------------|-----------------|------------------|
| 1789391767.29 | 1 | 1 |
| 1789391767.41 | 1 | 1 |
| 1789391767.53 | 1 | 1 |
| 1789391767.64 | 1 | 1 |
| 1789391767.75 | 1 | 1 |
| 1789391767.86 | 1 | 1 |
| 1789391767.95 | 1 | 1 |
| 1789391768.06 | 1 | 1 |
| 1789391768.16 | 1 | 1 |
| 1789391768.25 | 1 | 1 |
| 1789391768.36 | 1 | 1 |
| 1789391768.49 | 1 | 1 |
| 1789391768.63 | 1 | 1 |
| 1789391768.77 | 1 | 1 |
| 1789391768.90 | 1 | 1 |
| 1789391769.02 | 1 | 1 |
| 1789391769.14 | 1 | 1 |
| 1789391769.26 | 1 | 1 |
| 1789391769.35 | 1 | 1 |
| 1789391769.46 | 1 | 1 |
| 1789391769.54 | 1 | 1 |
| 1789391769.65 | 1 | 1 |
| 1789391769.75 | 1 | 1 |
| 1789391769.87 | 1 | 1 |
| 1789391769.97 | 1 | 1 |
| 1789391770.06 | 1 | 1 |
| 1789391770.19 | 1 | 1 |
| 1789391770.32 | 1 | 1 |
| 1789391770.47 | 1 | 1 |
| 1789391770.60 | 1 | 1 |
| 1789391770.73 | 1 | 1 |
| 1789391771.03 | 2 | 2 |
| 1789391771.13 | 2 | 2 |
| 1789391771.23 | 2 | 2 |
| 1789391771.32 | 2 | 2 |
| 1789391771.41 | 2 | 2 |
| 1789391771.51 | 2 | 2 |
| 1789391771.63 | 2 | 2 |
| 1789391771.74 | 2 | 2 |
| 1789391771.85 | 2 | 2 |
| 1789391771.95 | 2 | 2 |
| 1789391772.05 | 2 | 2 |
| 1789391772.15 | 2 | 2 |
| 1789391772.26 | 2 | 2 |
| 1789391772.40 | 2 | 2 |
| 1789391772.58 | 2 | 2 |
| 1789391772.74 | 2 | 2 |
| 1789391772.87 | 2 | 2 |
| 1789391772.98 | 2 | 2 |
| 1789391773.12 | 2 | 2 |
| 1789391773.25 | 2 | 2 |
| 1789391773.40 | 2 | 2 |
| 1789391773.53 | 2 | 2 |
| 1789391773.66 | 2 | 2 |
| 1789391773.79 | 2 | 2 |
| 1789391773.91 | 2 | 2 |
| 1789391774.01 | 2 | 2 |
| 1789391774.14 | 2 | 2 |
| 1789391774.25 | 2 | 2 |
| 1789391774.35 | 2 | 2 |
| 1789391774.46 | 2 | 2 |
| 1789391774.58 | 2 | 2 |
| 1789391774.70 | 2 | 2 |
| 1789391774.91 | 3 | 3 |
| 1789391775.01 | 3 | 3 |
| 1789391775.12 | 3 | 3 |
| 1789391775.24 | 3 | 3 |
| 1789391775.39 | 3 | 3 |
| 1789391775.54 | 3 | 3 |
| 1789391775.80 | 3 | 3 |
| 1789391775.98 | 3 | 3 |
| 1789391776.09 | 3 | 3 |
| 1789391776.19 | 3 | 3 |
| 1789391776.33 | 3 | 3 |
| 1789391776.46 | 3 | 3 |
| 1789391776.55 | 3 | 3 |
| 1789391776.65 | 3 | 3 |
| 1789391776.74 | 3 | 3 |
| 1789391776.83 | 3 | 3 |
| 1789391776.93 | 3 | 3 |
| 1789391777.03 | 3 | 3 |
| 1789391777.13 | 3 | 3 |
| 1789391777.22 | 3 | 3 |
| 1789391777.32 | 3 | 3 |
| 1789391777.41 | 3 | 3 |
| 1789391777.50 | 3 | 3 |
| 1789391777.61 | 3 | 3 |
| 1789391777.71 | 3 | 3 |
| 1789391777.81 | 3 | 3 |
| 1789391777.90 | 3 | 3 |
| 1789391778.00 | 3 | 3 |
| 1789391778.09 | 3 | 3 |
| 1789391778.21 | 3 | 3 |
| 1789391778.34 | 3 | 3 |
| 1789391778.51 | 3 | 3 |
| 1789391778.66 | 3 | 3 |
| 1789391778.79 | 3 | 3 |
| 1789391779.06 | 4 | 4 |
| 1789391779.15 | 4 | 4 |
| 1789391779.25 | 4 | 4 |
| 1789391779.36 | 4 | 4 |
| 1789391779.48 | 4 | 4 |
| 1789391779.61 | 4 | 4 |
| 1789391779.71 | 4 | 4 |
| 1789391779.82 | 4 | 4 |
| 1789391779.93 | 4 | 4 |
| 1789391780.04 | 4 | 4 |
| 1789391780.16 | 4 | 4 |
| 1789391780.26 | 4 | 4 |
| 1789391780.38 | 4 | 4 |
| 1789391780.51 | 4 | 4 |
| 1789391780.60 | 4 | 4 |
| 1789391780.69 | 4 | 4 |
| 1789391780.80 | 4 | 4 |
| 1789391780.89 | 4 | 4 |
| 1789391781.03 | 4 | 4 |
| 1789391781.14 | 4 | 4 |
| 1789391781.26 | 4 | 4 |
| 1789391781.37 | 4 | 4 |
| 1789391781.49 | 4 | 4 |
| 1789391781.60 | 4 | 4 |
| 1789391781.72 | 4 | 4 |
| 1789391781.86 | 4 | 4 |
| 1789391782.00 | 4 | 4 |
| 1789391782.13 | 4 | 4 |
| 1789391782.26 | 4 | 4 |
| 1789391782.38 | 4 | 4 |
| 1789391782.53 | 4 | 4 |
| 1789391782.66 | 4 | 4 |
| 1789391782.83 | 4 | 4 |
| 1789391782.99 | 4 | 4 |
| 1789391783.12 | 4 | 4 |
| 1789391783.21 | 4 | 4 |
| 1789391783.31 | 4 | 4 |
| 1789391783.41 | 4 | 4 |
| 1789391783.53 | 4 | 4 |
| 1789391783.64 | 4 | 4 |
| 1789391783.74 | 4 | 4 |
| 1789391783.83 | 4 | 4 |
| 1789391783.95 | 4 | 4 |
| 1789391784.07 | 4 | 4 |
| 1789391784.18 | 4 | 4 |
| 1789391784.27 | 4 | 4 |
| 1789391784.39 | 4 | 4 |
| 1789391784.50 | 4 | 4 |
| 1789391784.63 | 4 | 4 |
| 1789391784.74 | 4 | 4 |
| 1789391784.86 | 4 | 4 |
| 1789391784.99 | 4 | 4 |
| 1789391785.13 | 4 | 4 |
| 1789391785.24 | 4 | 4 |
| 1789391785.33 | 4 | 4 |
| 1789391785.43 | 4 | 4 |
| 1789391785.53 | 4 | 4 |
| 1789391785.63 | 4 | 4 |
| 1789391785.73 | 4 | 4 |
| 1789391785.82 | 4 | 4 |
| 1789391785.92 | 4 | 4 |
| 1789391786.01 | 4 | 4 |
| 1789391786.11 | 4 | 4 |
| 1789391786.22 | 4 | 4 |
| 1789391786.31 | 4 | 4 |
| 1789391786.41 | 4 | 4 |
| 1789391786.51 | 4 | 4 |
| 1789391786.62 | 4 | 4 |
| 1789391786.71 | 4 | 4 |
| 1789391786.80 | 4 | 4 |
| 1789391786.90 | 4 | 4 |
| 1789391786.99 | 4 | 4 |
| 1789391787.08 | 4 | 4 |
| 1789391787.17 | 4 | 4 |
| 1789391787.27 | 4 | 4 |
| 1789391787.38 | 4 | 4 |
| 1789391787.47 | 4 | 4 |
| 1789391787.58 | 4 | 4 |
| 1789391787.68 | 4 | 4 |
| 1789391787.78 | 4 | 4 |
| 1789391787.88 | 4 | 4 |
| 1789391787.98 | 4 | 4 |
| 1789391788.09 | 4 | 4 |
| 1789391788.21 | 4 | 4 |
| 1789391788.34 | 4 | 4 |
| 1789391788.47 | 4 | 4 |
| 1789391788.60 | 4 | 4 |
| 1789391788.73 | 4 | 4 |
| 1789391788.83 | 4 | 4 |
| 1789391788.93 | 4 | 4 |
| 1789391789.03 | 4 | 4 |
| 1789391789.14 | 4 | 4 |
| 1789391789.23 | 4 | 4 |
| 1789391789.34 | 4 | 4 |
| 1789391789.47 | 4 | 4 |
| 1789391789.58 | 4 | 4 |
| 1789391789.70 | 4 | 4 |
| 1789391789.80 | 4 | 4 |
| 1789391789.92 | 4 | 4 |
| 1789391790.04 | 4 | 4 |
| 1789391790.16 | 4 | 4 |
| 1789391790.28 | 4 | 4 |
| 1789391790.55 | 4 | 4 |
| 1789391790.67 | 4 | 4 |
| 1789391790.79 | 4 | 4 |
| 1789391790.91 | 4 | 4 |
| 1789391791.02 | 4 | 4 |
| 1789391791.13 | 4 | 4 |
| 1789391791.23 | 4 | 4 |
| 1789391791.36 | 4 | 4 |
| 1789391791.49 | 4 | 4 |
| 1789391791.59 | 4 | 4 |
| 1789391791.71 | 4 | 4 |
| 1789391791.82 | 4 | 4 |
| 1789391791.94 | 4 | 4 |
| 1789391792.05 | 4 | 4 |
| 1789391792.17 | 4 | 4 |
| 1789391792.31 | 4 | 4 |
| 1789391792.43 | 4 | 4 |
| 1789391792.54 | 4 | 4 |
| 1789391792.69 | 4 | 4 |
| 1789391792.82 | 4 | 4 |
| 1789391792.96 | 4 | 4 |
| 1789391793.06 | 4 | 4 |
| 1789391793.16 | 4 | 4 |
| 1789391793.25 | 4 | 4 |
| 1789391793.38 | 4 | 4 |
| 1789391793.49 | 4 | 4 |
| 1789391793.59 | 4 | 4 |
| 1789391793.69 | 4 | 4 |
| 1789391793.79 | 4 | 4 |
| 1789391793.91 | 4 | 4 |
| 1789391794.01 | 4 | 4 |
| 1789391794.23 | 4 | 4 |
| 1789391794.32 | 4 | 4 |
| 1789391794.46 | 4 | 4 |
| 1789391794.56 | 4 | 4 |
| 1789391794.65 | 4 | 4 |
| 1789391794.76 | 4 | 4 |
| 1789391794.89 | 4 | 4 |
| 1789391794.99 | 4 | 4 |
| 1789391795.09 | 4 | 4 |
| 1789391795.19 | 4 | 4 |
| 1789391795.29 | 4 | 4 |
| 1789391795.41 | 4 | 4 |
| 1789391795.52 | 4 | 4 |
| 1789391795.64 | 4 | 4 |
| 1789391795.75 | 4 | 4 |
| 1789391795.86 | 4 | 4 |
| 1789391795.96 | 4 | 4 |
| 1789391796.05 | 4 | 4 |
| 1789391796.17 | 4 | 4 |
| 1789391796.27 | 4 | 4 |
| 1789391796.38 | 4 | 4 |
| 1789391796.48 | 4 | 4 |
| 1789391796.57 | 4 | 4 |
| 1789391796.67 | 4 | 4 |
| 1789391796.77 | 4 | 4 |
| 1789391796.87 | 4 | 4 |
| 1789391796.98 | 4 | 4 |
| 1789391797.07 | 4 | 4 |
| 1789391797.17 | 4 | 4 |
| 1789391797.26 | 4 | 4 |
| 1789391797.35 | 4 | 4 |
| 1789391797.46 | 4 | 4 |
| 1789391797.55 | 3 | 3 |
| 1789391797.65 | 3 | 3 |
| 1789391797.74 | 3 | 3 |
| 1789391797.85 | 3 | 3 |
| 1789391797.94 | 3 | 3 |
| 1789391798.09 | 3 | 3 |
| 1789391798.25 | 3 | 3 |
| 1789391798.40 | 3 | 3 |
| 1789391798.51 | 3 | 3 |
| 1789391798.61 | 3 | 3 |
| 1789391798.72 | 3 | 3 |
| 1789391798.82 | 3 | 3 |
| 1789391798.92 | 3 | 3 |
| 1789391799.04 | 3 | 3 |
| 1789391799.17 | 3 | 3 |
| 1789391799.27 | 3 | 3 |
| 1789391799.38 | 3 | 3 |
| 1789391799.50 | 3 | 3 |
| 1789391799.61 | 3 | 3 |
| 1789391799.71 | 3 | 3 |
| 1789391799.83 | 3 | 3 |
| 1789391799.93 | 3 | 3 |
| 1789391800.03 | 3 | 3 |
| 1789391800.12 | 3 | 3 |
| 1789391800.23 | 3 | 3 |
| 1789391800.33 | 3 | 3 |
| 1789391800.43 | 3 | 3 |
| 1789391800.54 | 3 | 3 |
| 1789391800.64 | 3 | 3 |
| 1789391800.75 | 3 | 3 |
| 1789391800.83 | 3 | 3 |
| 1789391800.94 | 3 | 3 |
| 1789391801.04 | 3 | 3 |
| 1789391801.15 | 3 | 3 |
| 1789391801.26 | 2 | 2 |
| 1789391801.36 | 2 | 2 |
| 1789391801.48 | 2 | 2 |
| 1789391801.59 | 2 | 2 |
| 1789391801.71 | 2 | 2 |
| 1789391801.81 | 2 | 2 |
| 1789391801.91 | 2 | 2 |
| 1789391802.03 | 2 | 2 |
| 1789391802.12 | 2 | 2 |
| 1789391802.23 | 2 | 2 |
| 1789391802.34 | 2 | 2 |
| 1789391802.44 | 2 | 2 |
| 1789391802.53 | 2 | 2 |
| 1789391802.63 | 2 | 2 |
| 1789391802.75 | 2 | 2 |
| 1789391802.86 | 2 | 2 |
| 1789391802.98 | 2 | 2 |
| 1789391803.11 | 2 | 2 |
| 1789391803.22 | 2 | 2 |
| 1789391803.36 | 2 | 2 |
| 1789391803.46 | 2 | 2 |
| 1789391803.55 | 2 | 2 |
| 1789391803.65 | 2 | 2 |
| 1789391803.74 | 2 | 2 |
| 1789391803.84 | 2 | 2 |
| 1789391803.94 | 2 | 2 |
| 1789391804.05 | 2 | 2 |
| 1789391804.14 | 2 | 2 |
| 1789391804.26 | 2 | 2 |
| 1789391804.37 | 2 | 2 |
| 1789391804.48 | 2 | 2 |
| 1789391804.57 | 2 | 2 |
| 1789391804.69 | 2 | 2 |
| 1789391804.80 | 2 | 2 |
| 1789391804.91 | 2 | 2 |
| 1789391805.05 | 2 | 2 |
| 1789391805.17 | 2 | 2 |
| 1789391805.29 | 2 | 2 |
| 1789391805.39 | 2 | 2 |
| 1789391805.50 | 2 | 2 |
| 1789391805.61 | 2 | 2 |
| 1789391805.71 | 2 | 2 |
| 1789391805.79 | 2 | 2 |
| 1789391805.90 | 2 | 2 |
| 1789391806.01 | 2 | 2 |
| 1789391806.12 | 2 | 2 |
| 1789391806.21 | 2 | 2 |
| 1789391806.31 | 2 | 2 |
| 1789391806.41 | 2 | 2 |
| 1789391806.50 | 2 | 2 |
| 1789391806.60 | 2 | 2 |
| 1789391806.70 | 2 | 2 |
| 1789391806.81 | 2 | 2 |
| 1789391806.93 | 2 | 2 |
| 1789391807.05 | 2 | 2 |
| 1789391807.15 | 2 | 2 |
| 1789391807.26 | 2 | 2 |
| 1789391807.37 | 2 | 2 |
| 1789391807.49 | 2 | 2 |
| 1789391807.61 | 2 | 2 |
| 1789391807.72 | 2 | 2 |
| 1789391807.84 | 2 | 2 |
| 1789391807.94 | 2 | 2 |
| 1789391808.06 | 2 | 2 |
| 1789391808.17 | 2 | 2 |
| 1789391808.27 | 2 | 2 |
| 1789391808.38 | 2 | 2 |
| 1789391808.49 | 2 | 2 |
| 1789391808.60 | 2 | 2 |
| 1789391808.70 | 2 | 2 |
| 1789391808.80 | 2 | 2 |
| 1789391808.89 | 2 | 2 |
| 1789391808.98 | 2 | 2 |
| 1789391809.07 | 2 | 2 |
| 1789391809.17 | 2 | 2 |
| 1789391809.28 | 2 | 2 |
| 1789391809.38 | 2 | 2 |
| 1789391809.47 | 2 | 2 |
| 1789391809.57 | 2 | 2 |
| 1789391809.68 | 2 | 2 |
| 1789391809.77 | 2 | 2 |
| 1789391809.87 | 2 | 2 |
| 1789391809.97 | 2 | 2 |
| 1789391810.07 | 2 | 2 |
| 1789391810.16 | 2 | 2 |
| 1789391810.26 | 2 | 2 |
| 1789391810.36 | 2 | 2 |
| 1789391810.46 | 2 | 2 |
| 1789391810.57 | 2 | 2 |
| 1789391810.66 | 2 | 2 |
| 1789391810.76 | 2 | 2 |
| 1789391810.91 | 2 | 2 |
| 1789391811.01 | 2 | 2 |
| 1789391811.11 | 2 | 2 |
| 1789391811.22 | 2 | 2 |
| 1789391811.35 | 2 | 2 |
| 1789391811.46 | 2 | 2 |
| 1789391811.56 | 2 | 2 |
| 1789391811.66 | 2 | 2 |
| 1789391811.76 | 2 | 2 |
| 1789391811.85 | 2 | 2 |
| 1789391811.95 | 2 | 2 |
| 1789391812.06 | 1 | 1 |
| 1789391812.16 | 1 | 1 |
| 1789391812.24 | 1 | 1 |
| 1789391812.35 | 1 | 1 |
| 1789391812.46 | 1 | 1 |
| 1789391812.57 | 1 | 1 |
| 1789391812.68 | 1 | 1 |
| 1789391812.77 | 1 | 1 |
| 1789391812.87 | 1 | 1 |
| 1789391812.99 | 1 | 1 |
| 1789391813.11 | 1 | 1 |
| 1789391813.21 | 1 | 1 |
| 1789391813.32 | 1 | 1 |
| 1789391813.43 | 1 | 1 |
| 1789391813.53 | 1 | 1 |
| 1789391813.66 | 1 | 1 |
| 1789391813.81 | 1 | 1 |
| 1789391813.94 | 1 | 1 |
| 1789391814.04 | 1 | 1 |
| 1789391814.15 | 1 | 1 |
| 1789391814.24 | 1 | 1 |
| 1789391814.34 | 1 | 1 |
| 1789391814.44 | 1 | 1 |
| 1789391814.55 | 1 | 1 |
| 1789391814.66 | 1 | 1 |
| 1789391814.78 | 1 | 1 |
| 1789391814.87 | 1 | 1 |
| 1789391814.97 | 1 | 1 |
| 1789391815.07 | 1 | 1 |
| 1789391815.17 | 1 | 1 |
| 1789391815.27 | 1 | 1 |
