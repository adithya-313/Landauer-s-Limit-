# Quality and safety evaluation

How the numbers in `quality_report.md` and `safety_report.md` are measured, and how to repeat it.

## The ideas

- **Task accuracy:** questions with a known answer, for example a maths problem whose result is 18. The
  similarity score of Phase 8 cannot notice a wrong answer that sounds right. This can.
- **Perplexity:** how surprised a model is by a fixed text. A rise after quantization is an early sign
  of damage.
- **Recall and false positive rate:** the share of attacks that the guardrail catches, and the share of
  normal prompts that it blocks by mistake.
- **False hit:** the cache returns a stored answer to a question that needs a different one.

## The parts

| File | What it does |
|---|---|
| `config/evaluation.yaml` | Method, engines, and the reason for everything that is not run |
| `eval_data/` | The fixed questions, built by `scripts/build_eval_data.py`. Licenses in `LICENSES.md` |
| `scripts/run_evaluation.py` | Runs the measurements. Can be stopped and continued |
| `scripts/serve_fp16_reference.py` | Serves the original weights, the baseline of the comparison |
| `eval_scoring.py` | All calculations |
| `scripts/build_quality_reports.py` | Builds both reports |
| `eval_store.py`, `drift_import.py` | Copy the results of this phase and of Phase 8 into Postgres |
| `eval_jobs.py` | Runs evaluations as background jobs with a status |

## Measuring

Needs the same setup as [the open-loop benchmark](open_loop_benchmark.md): Docker Desktop, an NVIDIA
GPU, Ollama with `qwen2.5:1.5b` and the benchmark tenants. Ollama must be closed. The program starts and
stops every engine itself.

```bash
docker compose up -d --build --wait          # also creates the new tables
python scripts/run_evaluation.py all         # hours, mostly our own runtime. Can be continued
python scripts/run_evaluation.py store
python drift_import.py
python scripts/build_quality_reports.py
```

## Background jobs

```bash
python eval_jobs.py submit guardrail         # prints the ID of the job
python eval_jobs.py worker                   # on the computer with the GPU, does the waiting jobs
python eval_jobs.py status
```

The gateway runs inside Docker and cannot start engines, so a job is only a row in the table
`eval_jobs`, and the worker outside of Docker picks it up. The console will add such rows. Results of
jobs go to `runs/eval_jobs/` and Postgres and never change the published ones in `eval_results/`.

## Tables

| Table | One row is |
|---|---|
| `drift_scores` | one prompt and engine of Phase 8. If `excluded_reason` is set, do not use the score |
| `eval_results` | one run with its `metrics`, or `status = 'not_run'` with the `reason` |
| `eval_items` | one question of a run |
| `eval_jobs` | one requested evaluation |

A result without a manifest in `run_manifests` is refused by the database.
