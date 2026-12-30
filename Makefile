# Makefile - Single source of truth for CI linting, typechecking, and test execution.

PYTHON ?= python3
PYTEST ?= pytest
RUFF ?= ruff
MYPY ?= mypy

# Modules implemented in Phase 9 to be strictly type-checked
TYPECHECK_MODULES := \
	engine_config.py \
	tenants.py \
	telemetry.py \
	pg_writer.py \
	admin_routes.py \
	gpu_monitor.py \
	payload_guard.py \
	scripts/ci_smoke.py \
	scripts/reproduce_report.py \
	model_manifest.py \
	scripts/verify_models.py \
	scripts/check_schema_parity.py \
	run_with_manifest.py \
	scripts/verify_run_manifest.py \
	scripts/gen_reproducibility_tables.py \
	tenant_cache.py \
	pricing.py \
	report_dashboard.py \
	scripts/derive_engine_power.py \
	start_gateway.py \
	quota.py \
	metering.py \
	tracing.py \
	scripts/measure_tracing_overhead.py \
	slo.py \
	scripts/add_benchmark_tenants.py \
	scripts/build_bench_dataset.py \
	bench_config.py \
	open_loop_results.py \
	open_loop_store.py \
	scripts/run_open_loop_bench.py \
	scripts/serve_custom_runtime.py \
	scripts/build_serving_report.py \
	compare_load_results.py \
	scripts/run_load_crosscheck.py \
	scripts/extract_gateway_view.py \
	eval_config.py \
	eval_scoring.py \
	eval_store.py \
	eval_jobs.py \
	drift_import.py \
	scripts/build_eval_data.py \
	scripts/serve_fp16_reference.py \
	scripts/run_evaluation.py \
	scripts/build_quality_reports.py

# CI test files executed in headless, CPU-only environments
CI_TEST_FILES := \
	tests/test_ci_scripts.py \
	tests/test_phase6_prefix_invalidation.py \
	tests/test_phase2_payload.py \
	tests/test_phase3_guardrail.py \
	test_phase4.py \
	tests/test_phase7_failure_injection.py \
	tests/test_config_startup.py \
	tests/test_phase9_auth.py \
	tests/test_phase9_engine_config.py \
	tests/test_phase9_gpu_monitor.py \
	tests/test_phase9_monitoring.py \
	tests/test_phase9_pg.py \
	tests/test_phase9_telemetry.py \
	tests/test_generate_report.py \
	tests/test_report_dashboard.py \
	tests/test_reproduce_report.py \
	tests/test_model_manifest.py \
	tests/test_schema_parity.py \
	tests/test_run_manifest.py \
	tests/test_reproducibility_docs.py \
	tests/test_phase12_auth.py \
	tests/test_phase12_cache_isolation.py \
	tests/test_phase12_pricing.py \
	tests/test_phase12_quota.py \
	tests/test_phase12_metering.py \
	tests/test_phase12_gateway_quota.py \
	tests/test_phase13_tracing.py \
	tests/test_tracing_overhead.py \
	tests/test_slo.py \
	tests/test_phase14_gateway.py \
	tests/test_phase14_setup.py \
	tests/test_open_loop_results.py \
	tests/test_open_loop_bench.py \
	tests/test_load_crosscheck.py \
	tests/test_evaluation_scoring.py \
	tests/test_evaluation_data.py \
	tests/test_evaluation_runs.py

# GPU and live-server test files executed locally on GPU-enabled infrastructure
GPU_TEST_FILES := \
	tests/test_gpu_scripts.py \
	test_live_streaming.py

# Tests that need a real Postgres. LANDAUER_TEST_DSN must be the address of a server on which they may
# create and drop databases. The stack-smoke job runs them against the Postgres of the stack.
DB_TEST_FILES := \
	tests/test_evaluation_database.py

# Files covered by static syntax and import checks
LINT_FILES := \
	$(TYPECHECK_MODULES) \
	$(CI_TEST_FILES) \
	$(GPU_TEST_FILES) \
	$(DB_TEST_FILES) \
	conftest.py \
	locustfile.py \
	orchestrator.py \
	validate.py \
	generate_report.py \
	tests/test_phase6d_1_hashing.py \
	tests/test_phase6d_2_blocks.py \
	tests/test_phase6d_3_registry.py \
	migrations/env.py \
	$(wildcard migrations/versions/*.py)

.PHONY: all lint typecheck test-ci test-gpu test-db print-ci-files reproduce-report

all: lint typecheck test-ci

reproduce-report:
	$(PYTHON) scripts/reproduce_report.py

# Static syntax and error analysis
lint:
	$(RUFF) check --select F,E9 $(LINT_FILES)

# Type validation on Phase 9 production modules
typecheck:
	$(MYPY) --ignore-missing-imports --follow-imports=silent --explicit-package-bases $(TYPECHECK_MODULES)

# CPU unit and integration test suite for CI
# NOTE: Deselecting with -m "not gpu" is not skipping; GPU tests are excluded in CI
# and must be green locally (Phase 30 requires both sets green with zero skips).
test-ci:
	$(PYTEST) -m "not gpu" $(CI_TEST_FILES)

# GPU and live-model-server test suite (run locally with CUDA hardware)
test-gpu:
	$(PYTEST) -m gpu $(GPU_TEST_FILES)

# Tests against a real Postgres server, see DB_TEST_FILES
test-db:
	$(PYTEST) $(DB_TEST_FILES)

print-ci-files:
	@echo $(CI_TEST_FILES)
