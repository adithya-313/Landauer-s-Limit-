# Cross-validation with Locust

**This is a cross-validation layer and not the primary benchmark.** It checks with an
independent tool that `orchestrator.py` measures correctly. The performance numbers of this
project are in [serving_report.md](serving_report.md).

Locust measures the time until the whole answer has arrived at the HTTP client, including
the connection. It cannot see single words arriving, so there is no time to first token here.

Written by `compare_load_results.py`. Do not edit. Measured 2026-12-30 on NVIDIA GeForce RTX 4050 Laptop GPU, code ab2da7a.

## Result

12 of 16 pairs agree within 12.4%.

| Engine | Users | Locust mean ms | Orchestrator mean ms | Difference | Answers (L / O) | From cache (L / O) | Failed (L / O) | Result |
|---|---|---|---|---|---|---|---|---|
| custom_4bit | 1 | 4,342 | 3,431 | +26.5% | 29 / 37 | 3 / 5 | 0 / 0 | **flagged** |
| custom_4bit | 10 | 20,027 | 10,788 | +85.6% | 73 / 123 | 17 / 44 | 0 / 0 | **flagged** |
| custom_4bit | 50 | 89,671 | 46,315 | +93.6% | 117 / 178 | 31 / 70 | 0 / 0 | **flagged** |
| custom_4bit | 100 | 42,973 | 60,889 | -29.4% | 56 / 138 | 42 / 70 | 0 / 61 | **flagged** |
| ollama_q4 | 1 | 280.6 | 258.3 | +8.6% | 429 / 462 | 125 / 164 | 0 / 0 | agrees |
| ollama_q4 | 10 | 2,336 | 2,308 | +1.3% | 519 / 527 | 168 / 169 | 0 / 0 | agrees |
| ollama_q4 | 50 | 10,759 | 10,792 | -0.3% | 600 / 598 | 212 / 204 | 0 / 0 | agrees |
| ollama_q4 | 100 | 22,233 | 20,122 | +10.5% | 590 / 680 | 195 / 241 | 0 / 0 | agrees |
| vllm_awq | 1 | 300.9 | 296.9 | +1.3% | 401 / 403 | 121 / 129 | 0 / 0 | agrees |
| vllm_awq | 10 | 602.4 | 607.7 | -0.9% | 1,995 / 1,957 | 684 / 685 | 0 / 0 | agrees |
| vllm_awq | 50 | 2,536 | 2,566 | -1.2% | 2,445 / 2,340 | 830 / 794 | 0 / 0 | agrees |
| vllm_awq | 100 | 4,649 | 4,557 | +2.0% | 2,569 / 2,560 | 904 / 840 | 1 / 1 | agrees |
| vllm_int8 | 1 | 421.4 | 389.2 | +8.3% | 287 / 309 | 91 / 107 | 0 / 0 | agrees |
| vllm_int8 | 10 | 620.3 | 622.3 | -0.3% | 1,946 / 1,913 | 662 / 660 | 0 / 0 | agrees |
| vllm_int8 | 50 | 2,577 | 2,577 | -0.0% | 2,384 / 2,333 | 833 / 802 | 0 / 0 | agrees |
| vllm_int8 | 100 | 4,837 | 4,913 | -1.6% | 2,454 / 2,481 | 859 / 852 | 0 / 3 | agrees |

L = Locust, O = orchestrator. Failed requests are not part of the mean.

## Flagged pairs

- **custom_4bit 1 users**: Both tools are right, the engine had different work. The gateway's own record agrees with both (table below). This engine only finished about 30 answers in 2 minutes, so a few of them decide the mean. Locust happened to draw no very short answer and two that took 8 s or more. The orchestrator drew three answers of 0.8 to 1.5 s. The typical answer (median) took almost the same time, 4.3 and 4.2 s.
- **custom_4bit 10 users**: Both tools are right, the engine really was slower during the Locust run. The gateway's own record shows the same difference. The engine finished 56 answers for Locust and 79 for the orchestrator. Probably the reason is again the drawn questions, because one long question slows down the up to 4 answers that are written together. This is an estimate, since the texts were not recorded.
- **custom_4bit 50 users**: As with 10 users, confirmed by the gateway's own record. In addition, Locust goes on to the next level without a break, so requests that started here had to share the engine with 100 users. The orchestrator lets its requests finish first.
- **custom_4bit 100 users**: This engine is far beyond its capacity here, and the mean only covers the few answers that arrived in time. Locust came from the level before with 50 requests still waiting, so only 14 new ones got an answer from the engine. The other 42 came from the cache in under 3 s and pull its mean down. The orchestrator started with an empty line and got 68 answers from the engine.

Requests that Locust lost and that are missing in its columns: 63 with custom_4bit.

## The gateway as a third witness

The gateway records the duration of every request itself. If a tool agrees with it, the
tool measured correctly, and a difference between the tools comes from the engine. Only
answers written by the engine. In brackets: how far the gateway is from the tool.

| Engine | Users | Locust ms | Gateway about Locust ms | Orchestrator ms | Gateway about orchestrator ms |
|---|---|---|---|---|---|
| custom_4bit | 1 | 4,840 | 4,806 (-0.7%) | 3,964 | 3,948 (-0.4%) |
| custom_4bit | 10 | 26,098 | 25,554 (-2.1%) | 16,769 | 16,744 (-0.1%) |
| custom_4bit | 50 | 121,764 | 120,703 (-0.9%) | 75,839 | 75,388 (-0.6%) |
| custom_4bit | 100 | 167,089 | 166,386 (-0.4%) | 122,076 | 120,947 (-0.9%) |
| ollama_q4 | 1 | 378.8 | 369.3 (-2.5%) | 375.7 | 366.4 (-2.5%) |
| ollama_q4 | 10 | 3,424 | 3,403 (-0.6%) | 3,367 | 3,354 (-0.4%) |
| ollama_q4 | 50 | 16,548 | 16,515 (-0.2%) | 16,286 | 16,225 (-0.4%) |
| ollama_q4 | 100 | 33,131 | 33,033 (-0.3%) | 30,948 | 30,724 (-0.7%) |
| vllm_awq | 1 | 412.6 | 405.5 (-1.7%) | 417.2 | 410.5 (-1.6%) |
| vllm_awq | 10 | 837.8 | 766.7 (-8.5%) | 848.4 | 768.7 (-9.4%) |
| vllm_awq | 50 | 3,567 | 3,188 (-10.6%) | 3,579 | 3,120 (-12.8%) |
| vllm_awq | 100 | 6,582 | 5,937 (-9.8%) | 6,221 | 5,353 (-14.0%) |
| vllm_int8 | 1 | 597.6 | 590.2 (-1.2%) | 572.9 | 564.3 (-1.5%) |
| vllm_int8 | 10 | 872.3 | 808.8 (-7.3%) | 872.9 | 803.9 (-7.9%) |
| vllm_int8 | 50 | 3,688 | 3,251 (-11.9%) | 3,613 | 3,132 (-13.3%) |
| vllm_int8 | 100 | 6,944 | 6,095 (-12.2%) | 6,927 | 6,078 (-12.2%) |

The gateway cannot see how long a request waits before the gateway starts with it. With
many users in front of vLLM this is a part of the time, for both tools alike.

## Notes

- Locust did not count 63 requests of custom_4bit in which the time limit of 120 s ran out. This is a mistake in Locust 2.32.4: it crashes if an answer breaks off after its first line. locustfile.py now catches this and counts them as failed. The results here are from before that change. No other engine had such a case.
- The orchestrator also had a mistake: an engine error inside an answer with status 200 counted as a very fast good answer. It was corrected before these runs.
- vLLM had 5 failed requests: 1 for Locust, 4 for the orchestrator. In the one of Locust, the gateway gave up on vLLM for a moment and tried Ollama, which was not running. The orchestrator does not store the text of an error, so for its 4 the same cause is only likely. serving_report.md describes this effect.

## Tolerance

From 3 repetitions with one user on ollama_q4:

- Locust: 276.7, 277.4, 280.4 ms, spread 3.7 ms
- Orchestrator: 292.0, 264.2, 271.0 ms, spread 27.9 ms
- Difference between the two means: 2.4 ms

The three together are 12.4% of the orchestrator's mean.

## Services during the ramp

| Engine | Checks | Service problems | Gateway reachable for Prometheus | Circuit breaker opened | GPU load mean / max |
|---|---|---|---|---|---|
| custom_4bit | 85 | 0 | not measured | 0 times | 30% / 100% |
| ollama_q4 | 68 | 0 | 100% of the time | 0 times | 80% / 93% |
| vllm_awq | 62 | 0 | 100% of the time | 0 times | 86% / 100% |
| vllm_int8 | 66 | 0 | 100% of the time | 0 times | 86% / 100% |

## How it was measured

Both tools ran in a container in the same Docker network and sent the same requests: 70%
random questions from all 200, and 30% from ten questions that the cache can answer, with at
most 50 tokens per answer. Every user asks again as soon as the answer is there. The gateway
was restarted before each tool, so both began with an empty cache.

Repeat it: `python scripts/run_load_crosscheck.py all`. Only Locust:
`docker compose --profile load run --rm locust`.
