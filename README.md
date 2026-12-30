# Landauer's Limit

A gateway in front of several language model engines on one laptop GPU, with a benchmark that
measures what each engine really delivers.

The gateway (`gateway.py`) checks keys and quotas, blocks prompt injections, answers repeated
questions from a cache and sends the rest to vLLM, Ollama, Google Colab or our own runtime.

## Start

Copy `.env.example` to `.env`, fill in the passwords, then:

```bash
docker compose up -d --build --wait
```

| Address | What it is |
|---|---|
| http://127.0.0.1:8080 | the gateway |
| http://127.0.0.1:3000 | Grafana dashboards |
| http://127.0.0.1:16686 | Jaeger, the path of single requests |

## Results

- [serving_report.md](serving_report.md): the primary benchmark. Speed, goodput and energy of every
  engine. How it is measured: [docs/open_loop_benchmark.md](docs/open_loop_benchmark.md).
- [quality_report.md](quality_report.md): what quantization costs in right answers.
  [safety_report.md](safety_report.md): how often the guardrail and the cache are wrong. How both are
  measured: [docs/evaluation.md](docs/evaluation.md).
- [docs/reproducibility.md](docs/reproducibility.md): which versions and settings belong to a result.

## Appendix: cross-validation

[locust_report.md](locust_report.md) checks our own load generator against Locust, an independent
tool. It is not the primary benchmark. Your own quick load test, with the stack and one engine running:

```bash
python scripts/add_benchmark_tenants.py     # only once, then restart the gateway
docker compose --profile load run --rm locust
```
