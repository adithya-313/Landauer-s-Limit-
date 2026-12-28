# Open-loop benchmark

How the numbers in `serving_report.md` are measured, and how to measure them again.

## The idea

The Phase 7 benchmark is **closed loop**: a simulated user waits for the answer before asking again.
A slow engine therefore gets fewer requests, and the waiting line stays hidden. Real users do not
wait for each other. In this **open-loop** benchmark requests arrive at random moments (Poisson) with
a fixed average rate, finished or not. If an engine is too slow, the waiting line becomes visible.

**Goodput** counts only requests that met the limits in `config/slo.yaml`: the time to the first
token (TTFT) and the average time between later tokens (ITL).

## The parts

| File | What it does |
|---|---|
| `config/slo.yaml` | The latency limits, declared before measuring |
| `config/benchmark.yaml` | Method, engines and the reason for every setting |
| `bench_data/open_loop_prompts.jsonl` | 198 prompts with their IDs, built by `scripts/build_bench_dataset.py` |
| `bench_data/cache_prompts.jsonl` | 5 questions, 8 times each, for the cache scenario |
| `scripts/run_open_loop_bench.py` | Runs the measurements. Can be stopped and continued |
| `open_loop_results.py` | All calculations |
| `scripts/build_serving_report.py` | Builds `serving_report.md` and `bench_results/summary.json` |
| `open_loop_store.py` | Copies the runs into the Postgres table `open_loop_results` |

## Measuring

Needs Docker Desktop, an NVIDIA GPU and Ollama with `qwen2.5:1.5b`. Only one engine may run at a
time. The program checks this and says what to stop.

```bash
# Once: create the benchmark tenants, commit both tenants.yaml files, start the stack.
python scripts/add_benchmark_tenants.py
docker compose up -d --build --wait

# vLLM is started and stopped by the program. Ollama must be closed.
python scripts/run_open_loop_bench.py run vllm_awq
python scripts/run_open_loop_bench.py run vllm_int8

# Start Ollama first.
python scripts/run_open_loop_bench.py run ollama_q4
python scripts/run_open_loop_bench.py cache

# Close Ollama. Keep the first command running in a second window.
python scripts/serve_custom_runtime.py
python scripts/run_open_loop_bench.py run custom_4bit

python scripts/run_open_loop_bench.py status
python scripts/run_open_loop_bench.py store
python scripts/build_serving_report.py
```

Or let one command do all of it, for example over night. It starts and stops Ollama, vLLM and our
runtime itself, so all of them must be closed before. A problem with one engine does not stop the
others, and calling it again continues where it was:

```bash
python scripts/run_open_loop_bench.py all
```

## Good to know

- **Other programs.** Containers of other projects may keep running. Every manifest stores how busy
  they were, and the report shows it.

- **Memory.** Docker needs about 8 GB in total (`%USERPROFILE%\.wslconfig`). Our containers have a hard
  limit, and nothing starts if that much is not free. Otherwise vLLM can stop every other project.
- **Charger.** Nothing is measured on battery, because the GPU is much slower then.
- **Two paths.** Every rate is measured straight to the engine and through the gateway, with the same
  prompts at the same moments. The difference is what the gateway costs.
- **Hidden errors.** If an engine breaks during an answer, the gateway writes the error into the
  text, and the HTTP status is already 200. The tool counts that as a success. We do not.
- **Benchmark traffic** belongs to the tenants `benchmark` and `benchmark_cache`. The tenant dashboard
  hides them. The performance and SLA dashboards show all traffic, so a benchmark is visible there.
- **Changing the method.** Runs with different versions of the two config files cannot be mixed. The
  report refuses them. Delete `bench_results/` of the old method first, or keep it on another branch.
- **Checking a manifest on Linux.** `scripts/verify_run_manifest.py` reports other hashes for the settings
  files of runs made on Windows, because Git stores these text files with other line ends there. The
  result files are stored byte for byte and match on both.
