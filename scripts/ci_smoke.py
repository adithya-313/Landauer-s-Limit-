"""
scripts/ci_smoke.py
===================
PHASE 10 — CI smoke check for containerized stack with CPU llama.cpp engine.

Validates end-to-end functionality of the running stack:
1. POST a chat completion to the gateway with API key, stream SSE tokens, and
   verify non-empty, error-free output.
2. GET Grafana /api/health and verify the database status is "ok".
3. Ask Grafana which dashboards it loaded, and run every chart's query through it.
   Grafana skips a broken dashboard file without failing, so only this shows that all of
   them really work.
4. Ask Prometheus for the link (exemplar) from the latency metric to the trace of the chat completion.
5. Find the traces of three requests in Jaeger: a full answer, a cached answer, and one refused
   for its token limit. Each must have exactly the stages it went through, and the stage times
   must add up to the total. --save-traces also writes them to files.

Inputs:
- Gateway and Grafana URLs via CLI flags (--gateway-url, --grafana-url)
  or environment variables (LANDAUER_GATEWAY_URL, GRAFANA_URL, etc.).
- LANDAUER_API_KEY from environment.
- GF_SECURITY_ADMIN_PASSWORD from environment.

Outputs:
- Exactly one PASS/FAIL line per check.
- Exits 0 if all checks pass, 1 if any check fails.
"""

import argparse
import json
import os
from pathlib import Path
import sys
import time
from typing import Any, Callable, List, Optional

import httpx


def parse_arguments() -> argparse.Namespace:
    """
    Parse command-line arguments for gateway and Grafana service URLs.

    Returns:
    - Parsed Namespace containing gateway_url and grafana_url.
    """
    default_gateway_port = os.environ.get("GATEWAY_HOST_PORT", "8080")
    default_gateway_url = os.environ.get(
        "LANDAUER_GATEWAY_URL", f"http://127.0.0.1:{default_gateway_port}"
    )
    default_grafana_port = os.environ.get("GRAFANA_HOST_PORT", "3000")
    default_grafana_url = os.environ.get(
        "GRAFANA_URL", f"http://127.0.0.1:{default_grafana_port}"
    )

    parser = argparse.ArgumentParser(description="CI Smoke Test for Landauer Stack")
    parser.add_argument(
        "--gateway-url",
        default=default_gateway_url,
        help="Base URL for the Landauer gateway (e.g. http://127.0.0.1:8080)",
    )
    parser.add_argument(
        "--grafana-url",
        default=default_grafana_url,
        help="Base URL for Grafana (e.g. http://127.0.0.1:3000)",
    )
    default_jaeger_port = os.environ.get("JAEGER_HOST_PORT", "16686")
    parser.add_argument(
        "--jaeger-url",
        default=f"http://127.0.0.1:{default_jaeger_port}",
        help="Base URL for Jaeger (e.g. http://127.0.0.1:16686)",
    )
    parser.add_argument(
        "--save-traces",
        type=Path,
        default=None,
        help="Folder to write the checked traces to, as JSON files",
    )
    return parser.parse_args()


def check_gateway_chat_completion(
    gateway_url: str, api_key: str, trace_ids: Optional[List[str]] = None
) -> bool:
    """
    Sends a chat completion request to the gateway and validates the SSE stream.

    Purpose:
    - Confirms that the gateway accepts authenticated requests, applies guardrails,
      and successfully dispatches streaming generation to the backend engine.

    Inputs:
    - gateway_url: Base URL of the gateway service.
    - api_key: Plaintext API key for tenant authentication.
    - trace_ids: If given, the id of the request's trace is added to this list.

    Returns:
    - True if the completion stream is HTTP 200, non-empty, and free of engine errors.
    - False otherwise.
    """
    if gateway_url.endswith("/v1/chat/completions"):
        endpoint = gateway_url
    else:
        endpoint = f"{gateway_url.rstrip('/')}/v1/chat/completions"
    headers = {
        "Content-Type": "application/json",
        "X-API-Key": api_key,
    }
    payload = {
        "model": "qwen2.5-0.5b-instruct",
        "messages": [
            {"role": "user", "content": "What is 2+2? Answer in one word."}
        ],
        "tier": "premium",
        "stream": True,
    }

    collected_tokens: List[str] = []
    try:
        with httpx.Client(timeout=60.0) as client:
            with client.stream("POST", endpoint, headers=headers, json=payload) as response:
                if response.status_code != 200:
                    error_body = response.read().decode("utf-8", errors="replace")
                    print(
                        f"FAIL: gateway status {response.status_code} != 200 (response: {error_body})"
                    )
                    return False

                trace_id = response.headers.get("X-Trace-Id")
                if trace_ids is not None and trace_id is not None:
                    trace_ids.append(trace_id)

                for line in response.iter_lines():
                    trimmed = line.strip()
                    if not trimmed or trimmed == "data: [DONE]":
                        continue
                    if trimmed.startswith("data: "):
                        json_str = trimmed[6:]
                        try:
                            event_data = json.loads(json_str)
                            choices = event_data.get("choices", [])
                            if choices:
                                delta = choices[0].get("delta", {})
                                content = delta.get("content", "")
                                if content:
                                    collected_tokens.append(content)
                        except json.JSONDecodeError:
                            if "[Engine error" in json_str:
                                print(f"FAIL: gateway stream contained engine error: {json_str}")
                                return False

        full_text = "".join(collected_tokens).strip()
        if not full_text:
            print("FAIL: gateway chat completion stream returned empty text")
            return False

        if "[Engine error" in full_text:
            print(f"FAIL: gateway chat completion contained engine error: {full_text}")
            return False

        print(f"PASS: gateway chat completion stream returned: '{full_text}'")
        return True

    except Exception as exc:
        print(f"FAIL: gateway request failed with exception: {exc}")
        return False


def check_grafana_health(grafana_url: str) -> bool:
    """
    Checks Grafana /api/health endpoint to ensure the database connection is healthy.

    Purpose:
    - Confirms that Grafana is up and its internal metadata database initialized properly.

    Inputs:
    - grafana_url: Base URL of the Grafana service.

    Returns:
    - True if HTTP 200 and database == 'ok'.
    - False otherwise.
    """
    endpoint = f"{grafana_url.rstrip('/')}/api/health"
    try:
        with httpx.Client(timeout=15.0) as client:
            response = client.get(endpoint)
            if response.status_code != 200:
                print(f"FAIL: grafana health status {response.status_code} != 200")
                return False

            data = response.json()
            db_status = data.get("database")
            if db_status != "ok":
                print(f"FAIL: grafana health database status '{db_status}' != 'ok'")
                return False

            print(f"PASS: grafana health status database == '{db_status}'")
            return True

    except Exception as exc:
        print(f"FAIL: grafana health request failed with exception: {exc}")
        return False


def check_grafana_dashboards(grafana_url: str, admin_password: str) -> bool:
    """
    Checks that Grafana loaded every dashboard file and that Prometheus accepts every query.

    The queries are read back from Grafana, not from the files, so this tests what Grafana
    really uses. Each one is sent through Grafana's own connection to Prometheus. An empty
    answer is fine, because a fresh stack has little data. A query with a mistake returns an
    error status.

    Inputs:
    - grafana_url: Base URL of the Grafana service.
    - admin_password: Password of the Grafana "admin" user. It is never printed.

    Returns:
    - True if every dashboard is loaded and every query is accepted, False otherwise.
    """
    dashboard_dir = Path(__file__).resolve().parent.parent / "monitoring" / "grafana" / "dashboards"
    expected_uids = []
    for path in sorted(dashboard_dir.glob("*.json")):
        expected_uids.append(json.loads(path.read_text(encoding="utf-8"))["uid"])
    if not expected_uids:
        print(f"FAIL: no dashboard files found in {dashboard_dir}")
        return False

    base_url = grafana_url.rstrip("/")
    query_count = 0
    try:
        with httpx.Client(timeout=15.0, auth=("admin", admin_password)) as client:
            for uid in expected_uids:
                response = client.get(f"{base_url}/api/dashboards/uid/{uid}")
                if response.status_code != 200:
                    print(f"FAIL: grafana dashboard '{uid}' status {response.status_code} != 200")
                    return False

                for panel in response.json()["dashboard"]["panels"]:
                    for target in panel["targets"]:
                        # Grafana fills in these two variables itself when it shows a chart.
                        query = target["expr"].replace("$__range", "1h").replace("$tenant", ".*")
                        result = client.get(
                            f"{base_url}/api/datasources/proxy/uid/prometheus/api/v1/query",
                            params={"query": query},
                        )
                        if result.status_code != 200 or result.json().get("status") != "success":
                            print(f"FAIL: query of '{panel['title']}' in '{uid}': {result.text[:200]}")
                            return False
                        query_count += 1
    except (httpx.HTTPError, KeyError, ValueError) as exc:
        print(f"FAIL: grafana dashboard check failed: {type(exc).__name__}: {exc}")
        return False

    print(f"PASS: grafana loaded {', '.join(expected_uids)} and accepted {query_count} queries")
    return True


# The stages every fully answered request goes through, in order. Kept in step with STAGES in
# tracing.py, which cannot be imported here: this script runs without the gateway's packages.
TRACE_STAGES = ["auth", "guardrail", "cache", "quota", "admission", "routing", "engine"]

# Largest time that may lie between the stages. Measured on 400 requests: 95% below 8.1 ms. The
# limit leaves room for a busy CI machine and is still tiny next to seconds of engine time.
MAX_UNEXPLAINED_MS = 100.0


def wait_for(fetch: Callable[[], Any], seconds: float) -> Any:
    """
    Calls fetch() once a second until it returns something, and returns that.

    Traces and metrics arrive a few seconds after the request, because both are sent in batches.
    Returns None if nothing came within the given time.
    """
    deadline = time.monotonic() + seconds
    while time.monotonic() < deadline:
        result = fetch()
        if result:
            return result
        time.sleep(1.0)
    return None


def ask(gateway_url: str, api_key: str, question: str) -> httpx.Response:
    """Sends one question and returns the complete response, whatever its status is."""
    return httpx.post(
        f"{gateway_url.rstrip('/')}/v1/chat/completions",
        headers={"X-API-Key": api_key},
        json={"model": "qwen2.5-0.5b-instruct", "max_tokens": 50,
              "messages": [{"role": "user", "content": question}]},
        timeout=60.0,
    )


def get_cache_hit_trace_id(gateway_url: str, api_key: str) -> Optional[str]:
    """
    Repeats a question until its answer comes from the cache, and returns that trace id.

    The answer is stored just after it was sent, so the second request can still be too early.
    The question must name a topic the cache knows, because others are never cached.
    """
    def fetch_hit() -> Optional[str]:
        response = ask(gateway_url, api_key, "What is Docker?")
        return response.headers.get("X-Trace-Id") if response.headers.get("X-Cache") == "HIT" else None

    trace_id: Optional[str] = wait_for(fetch_hit, seconds=60)
    return trace_id


def check_jaeger_trace(
    jaeger_url: str,
    trace_id: str,
    expected_stages: List[str],
    expected_status: int = 200,
    save_to: Optional[Path] = None,
) -> bool:
    """
    Checks one trace in the real Jaeger.

    It must have exactly the expected stages in the right order, so a missing stage and an extra
    one both fail. The stage times must add up to the time of the whole request, except for the
    small amount of work between the stages.

    Inputs:
    - jaeger_url: Base URL of Jaeger.
    - trace_id: Id from the X-Trace-Id header of the response.
    - expected_stages: Names of the stages, first to last.
    - expected_status: HTTP status that the trace must show.
    - save_to: If given, Jaeger's answer is written to this file.
    """
    trace: dict[str, Any] = {}

    with httpx.Client(timeout=15.0) as client:
        def fetch_spans() -> Any:
            try:
                response = client.get(f"{jaeger_url.rstrip('/')}/api/traces/{trace_id}")
                if response.status_code != 200:
                    return None
                trace.update(response.json()["data"][0])
                spans = trace["spans"]
            except (httpx.HTTPError, KeyError, IndexError, TypeError, ValueError):
                return None
            # The last batch may still be on its way, so wait until the root span is there.
            return spans if any(s["operationName"] == "chat_completion" for s in spans) else None

        spans = wait_for(fetch_spans, seconds=30)

    if spans is None:
        print(f"FAIL: trace {trace_id} did not arrive in Jaeger")
        return False

    root = next(span for span in spans if span["operationName"] == "chat_completion")
    stages = [span for span in spans if span["operationName"] in TRACE_STAGES]
    stages.sort(key=lambda span: span["startTime"])
    names = [span["operationName"] for span in stages]
    if names != expected_stages:
        print(f"FAIL: trace stages are {names}, expected {expected_stages}")
        return False
    labels = {tag["key"]: tag["value"] for tag in root["tags"]}
    # The gateway sends "http.response.status_code". This Jaeger API answers with the older name.
    if labels.get("http.status_code") != expected_status:
        print(f"FAIL: trace shows status {labels.get('http.status_code')}, expected {expected_status}")
        return False

    # Jaeger stores times in millionths of a second.
    total_ms = root["duration"] / 1000
    unexplained_ms = total_ms - sum(span["duration"] for span in stages) / 1000
    if not -1.0 <= unexplained_ms < MAX_UNEXPLAINED_MS:
        print(f"FAIL: stages leave {unexplained_ms:.1f} ms of {total_ms:.1f} ms unexplained")
        return False

    if save_to is not None:
        save_to.parent.mkdir(parents=True, exist_ok=True)
        save_to.write_text(json.dumps(trace, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(f"PASS: jaeger trace with status {expected_status} has the stages {', '.join(names)}; "
          f"{unexplained_ms:.1f} ms of {total_ms:.1f} ms between them")
    return True


def check_all_traces(
    gateway_url: str, jaeger_url: str, api_key: str, full_trace_id: str, save_dir: Optional[Path]
) -> bool:
    """
    Checks the traces of a full answer, a cached answer and a refused request.

    The refused request needs the key of a tenant with a very low token limit, which only the CI
    stack has (LANDAUER_LIMITED_API_KEY). Without that key this part is skipped and says so.
    """
    def path_for(name: str) -> Optional[Path]:
        return save_dir / f"{name}.json" if save_dir is not None else None

    passed = check_jaeger_trace(jaeger_url, full_trace_id, TRACE_STAGES, 200, path_for("full_answer"))

    hit_trace_id = get_cache_hit_trace_id(gateway_url, api_key)
    if hit_trace_id is None:
        print("FAIL: no answer came from the cache")
        passed = False
    else:
        # A cached answer needs no engine, so its trace ends at the cache.
        passed &= check_jaeger_trace(
            jaeger_url, hit_trace_id, ["auth", "guardrail", "cache"], 200, path_for("cache_hit")
        )

    limited_key = os.environ.get("LANDAUER_LIMITED_API_KEY", "").strip()
    if not limited_key:
        print("SKIP: refused request, LANDAUER_LIMITED_API_KEY is not set")
        return passed
    refused = ask(gateway_url, limited_key, "What is Docker?")
    if refused.status_code != 429:
        print(f"FAIL: the limited tenant got status {refused.status_code}, expected 429")
        return False
    return passed & check_jaeger_trace(
        jaeger_url, refused.headers.get("X-Trace-Id", ""), ["auth", "guardrail", "cache", "quota"],
        429, path_for("refused_429"),
    )


def check_exemplar(grafana_url: str, admin_password: str, trace_id: str) -> bool:
    """
    Checks the way from a latency chart to its trace: Prometheus must have stored the link, and
    Grafana must be able to open that trace in Jaeger.

    The question goes through Grafana's own connection, the same way its charts ask. Prometheus
    reads the gateway every 15 seconds, so this can take a moment.

    Call this before sending any other request. A latency bucket keeps only its newest example,
    so a later request with a similar latency would replace the link that is looked for here.
    """
    url = f"{grafana_url.rstrip('/')}/api/datasources/proxy/uid/prometheus/api/v1/query_exemplars"
    with httpx.Client(timeout=15.0, auth=("admin", admin_password)) as client:
        def fetch_exemplar() -> bool:
            now = time.time()
            params = {"query": "landauer_ttft_seconds_bucket", "start": str(now - 600), "end": str(now)}
            try:
                response = client.get(url, params=params)
            except httpx.HTTPError:
                return False
            return response.status_code == 200 and trace_id in response.text

        def open_trace() -> bool:
            try:
                response = client.get(
                    f"{grafana_url.rstrip('/')}/api/datasources/proxy/uid/jaeger/api/traces/{trace_id}"
                )
            except httpx.HTTPError:
                return False
            return response.status_code == 200 and trace_id in response.text

        found = wait_for(fetch_exemplar, seconds=60)
        # The gateway sends traces in batches, so the trace can arrive after its link.
        opened = found and wait_for(open_trace, seconds=30)

    if not found:
        print(f"FAIL: prometheus has no exemplar for trace {trace_id}")
        return False
    if not opened:
        print(f"FAIL: grafana cannot open trace {trace_id} in jaeger")
        return False
    print("PASS: prometheus links the latency metric to the trace, and grafana can open it")
    return True


def load_env_file() -> None:
    """
    Load environment variables from a local .env file if present.
    Does not overwrite existing environment variables.
    """
    env_path = os.path.join(os.path.dirname(__file__), "..", ".env")
    if not os.path.isfile(env_path):
        return
    with open(env_path, "r", encoding="utf-8") as f:
        for line in f:
            stripped = line.strip()
            if not stripped or stripped.startswith("#") or "=" not in stripped:
                continue
            key, val = stripped.split("=", 1)
            key = key.strip()
            val = val.strip().strip("'\"")
            if key not in os.environ:
                os.environ[key] = val


def main() -> None:
    """
    Main entrypoint for CI smoke script.
    """
    load_env_file()
    args = parse_arguments()

    api_key = os.environ.get("LANDAUER_API_KEY") or os.environ.get("API_KEY")
    if not api_key:
        print("FAIL: LANDAUER_API_KEY environment variable is not set")
        sys.exit(1)

    grafana_password = os.environ.get("GF_SECURITY_ADMIN_PASSWORD")
    if not grafana_password:
        print("FAIL: GF_SECURITY_ADMIN_PASSWORD environment variable is not set")
        sys.exit(1)

    trace_ids: List[str] = []
    gateway_ok = check_gateway_chat_completion(args.gateway_url, api_key, trace_ids)
    grafana_ok = check_grafana_health(args.grafana_url)

    dashboards_ok = check_grafana_dashboards(args.grafana_url, grafana_password)

    if trace_ids:
        # First, because the other checks send requests that could replace the link.
        exemplar_ok = check_exemplar(args.grafana_url, grafana_password, trace_ids[0])
        trace_ok = check_all_traces(
            args.gateway_url, args.jaeger_url, api_key, trace_ids[0], args.save_traces
        )
    else:
        print("FAIL: the gateway sent no X-Trace-Id (tracing off, or the request was not recorded)")
        trace_ok = exemplar_ok = False

    if gateway_ok and grafana_ok and dashboards_ok and trace_ok and exemplar_ok:
        sys.exit(0)
    else:
        sys.exit(1)


if __name__ == "__main__":
    main()
