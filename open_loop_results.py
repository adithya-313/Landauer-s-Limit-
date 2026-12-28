"""
open_loop_results.py
====================
Turns the raw output of one benchmark run into numbers, and compares runs. Only calculations: this
file reads no files, no network and no database, so every rule here can be tested with small lists.

Where it fits: scripts/run_open_loop_bench.py calls read_tool_result() and summarize_run() after
every run. scripts/build_serving_report.py calls the functions in the second half to combine
repetitions and rates. The latency limits themselves live in slo.py.

Words used here:
- throughput: finished requests per second. goodput: only those that met both latency limits.
- p95: 95% of the values are at or below this number.
- confidence interval: with 3 repetitions the true average is probably (95%) inside it.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
import math
import statistics
from typing import Any, Optional, Sequence

from slo import SloConfig

# gateway.py writes this into the answer when an engine breaks. The HTTP status is still 200,
# because it was sent before the first word, so the benchmark tool counts it as a success.
GATEWAY_ERROR_MARKER = "[Engine error:"

# Student's t for a 95% interval, by number of repetitions. Few repetitions make the average less
# certain, so the factor is large. To allow 6 or more, add the values from a t table.
T_VALUES_95 = {2: 12.706, 3: 4.303, 4: 3.182, 5: 2.776}


@dataclass(frozen=True)
class RequestRecord:
    """What happened to one request. All times are in milliseconds."""

    prompt_id: str
    sent_at_ms: float  # since the first request of the run
    error: Optional[str]  # None if the request worked
    ttft_ms: float
    itl_ms: list[float]  # the pauses between the pieces of the answer
    output_tokens: int

    @property
    def total_ms(self) -> float:
        """Time from sending the request to the last piece of the answer."""
        return self.ttft_ms + sum(self.itl_ms)

    @property
    def mean_itl_ms(self) -> float:
        """
        Average time per token after the first one.

        It divides by the number of tokens and not by the number of pauses, because an engine may
        send two tokens in one piece. Example: 990 ms for 100 later tokens is 9.9 ms, even if they
        came in 50 pieces. An answer of one token has no later tokens, so the result is 0.
        """
        if self.output_tokens <= 1:
            return 0.0
        return sum(self.itl_ms) / (self.output_tokens - 1)

    def to_dict(self) -> dict[str, Any]:
        """Returns the record for requests.jsonl. RequestRecord(**that) gives it back."""
        return asdict(self)


def read_tool_result(raw: dict[str, Any], prompt_ids: Sequence[str]) -> list[RequestRecord]:
    """
    Converts the JSON of `vllm bench serve --save-detailed` into one record per request.

    The tool stores each measurement as a separate list, where position 5 of every list belongs to
    request 5. It sends the prompts in file order, so position 5 is also prompt_ids[5].

    The tool only knows a request failed if the HTTP call failed. Two more cases are failures for a
    user, and would otherwise look like very good results with 0 ms:
    - the gateway wrote an engine error into the answer;
    - the answer is empty.

    Raises ValueError if the lists do not have one entry per prompt, because then the prompt IDs
    would be assigned to the wrong requests.
    """
    names = ("ttfts", "itls", "output_lens", "start_times", "generated_texts", "errors")
    for name in names:
        if len(raw[name]) != len(prompt_ids):
            raise ValueError(f"Expected {len(prompt_ids)} values in '{name}', got {len(raw[name])}")

    records = []
    first_start = min(raw["start_times"])
    for i, prompt_id in enumerate(prompt_ids):
        error: Optional[str] = None
        text = raw["generated_texts"][i]
        if raw["errors"][i]:
            # The last line of a Python error holds its message. The rest is only the call chain.
            error = raw["errors"][i].strip().splitlines()[-1][:200]
        elif GATEWAY_ERROR_MARKER in text:
            error = text[text.index(GATEWAY_ERROR_MARKER):].strip()[:200]
        elif raw["ttfts"][i] <= 0 or not text:
            error = "empty answer"
        records.append(
            RequestRecord(
                prompt_id=prompt_id,
                sent_at_ms=round((raw["start_times"][i] - first_start) * 1000, 3),
                error=error,
                ttft_ms=round(raw["ttfts"][i] * 1000, 3),
                itl_ms=[round(pause * 1000, 3) for pause in raw["itls"][i]],
                output_tokens=int(raw["output_lens"][i]),
            )
        )
    return records


def percentile(values: Sequence[float], percent: float) -> Optional[float]:
    """
    Returns the value below which `percent` of the values lie, or None for an empty list.

    If that position falls between two values it takes the matching point between them, like numpy.
    Example: percentile([10, 20, 30, 40], 50) is 25.
    """
    if not values:
        return None
    ordered = sorted(values)
    position = (len(ordered) - 1) * percent / 100
    lower = math.floor(position)
    upper = math.ceil(position)
    return ordered[lower] + (ordered[upper] - ordered[lower]) * (position - lower)


def count_good(records: Sequence[RequestRecord], slo: SloConfig, tier: str) -> int:
    """Counts the requests that worked and met both limits of the tier."""
    limits = slo.tiers[tier]
    return sum(1 for r in records if r.error is None and limits.is_met_by(r.ttft_ms, r.mean_itl_ms))


def summarize_run(
    records: Sequence[RequestRecord],
    duration_s: float,
    power_samples_w: Sequence[float],
    slo: SloConfig,
) -> dict[str, Any]:
    """
    Calculates the results of one run.

    Inputs:
    - duration_s: from the first request until the last answer, as measured by the tool. In an
      overloaded run this includes the time to work off the queue.
    - power_samples_w: GPU power readings in watts during that time. Empty if not measured.

    Latency values only use requests that worked. Energy is average watts x seconds = joules, for
    all the electricity of the run. It is None, not 0, if power was not measured or nothing worked.
    """
    if duration_s <= 0:
        raise ValueError(f"duration_s must be above 0, got {duration_s}")
    worked = [r for r in records if r.error is None]
    output_tokens = sum(r.output_tokens for r in worked)

    summary: dict[str, Any] = {
        "requests": len(records),
        "failed": len(records) - len(worked),
        "duration_s": duration_s,
        "output_tokens": output_tokens,
        "request_throughput": len(worked) / duration_s,
        "output_token_throughput": output_tokens / duration_s,
        "goodput_premium": count_good(records, slo, "premium") / duration_s,
        "goodput_free": count_good(records, slo, "free") / duration_s,
    }
    measurements = {
        "ttft": [r.ttft_ms for r in worked],
        "itl": [pause for r in worked for pause in r.itl_ms],
        "total": [r.total_ms for r in worked],
    }
    for name, values in measurements.items():
        summary[f"{name}_p50_ms"] = percentile(values, 50)
        summary[f"{name}_p95_ms"] = percentile(values, 95)

    mean_power = statistics.fmean(power_samples_w) if power_samples_w else None
    summary["mean_power_w"] = mean_power
    summary["joules_per_1k_tokens"] = None
    if mean_power is not None and output_tokens > 0:
        summary["joules_per_1k_tokens"] = mean_power * duration_s / output_tokens * 1000
    return summary


@dataclass(frozen=True)
class Spread:
    """The average of a number over all repetitions, and how much it moved between them."""

    mean: float
    std: float  # standard deviation: the typical distance of one repetition from the average
    half_width: float  # the 95% confidence interval is mean - half_width to mean + half_width

    @property
    def relative_std(self) -> Optional[float]:
        """The spread as a share of the average, 0.05 = 5%. None if the average is 0."""
        return self.std / self.mean if self.mean else None


def spread_of(values: Sequence[Optional[float]]) -> Optional[Spread]:
    """
    Combines the repetitions of one measurement. Returns None if any repetition has no value.

    Example: 100, 110 and 120 give mean 110, std 10 and half_width 4.303 * 10 / sqrt(3) = 24.8.
    """
    known = [value for value in values if value is not None]
    if len(known) != len(values):
        return None
    if len(known) not in T_VALUES_95:
        raise ValueError(f"Need 2 to 5 repetitions for a confidence interval, got {len(known)}")
    std = statistics.stdev(known)
    half_width = T_VALUES_95[len(known)] * std / math.sqrt(len(known))
    return Spread(mean=statistics.fmean(known), std=std, half_width=half_width)


def find_knee(p95_total_by_rate: dict[float, float], latency_factor: float) -> tuple[float, bool]:
    """
    Finds the request rate up to which an engine stays responsive.

    Going up from the lowest rate, it stops at the first rate whose p95 total time is more than
    latency_factor times the one at the lowest rate. The rate before that is the knee.

    Returns (knee, reached). reached is False if the time never climbed that much. The real knee is
    then above the highest tested rate, and must not be reported as if it had been found.

    Example with factor 2: {1: 900, 2: 1000, 3: 4000} gives (2, True), as 4000 is above 1800.
    """
    rates = sorted(p95_total_by_rate)
    limit = p95_total_by_rate[rates[0]] * latency_factor
    knee = rates[0]
    for rate in rates[1:]:
        if p95_total_by_rate[rate] > limit:
            return knee, True
        knee = rate
    return knee, False


def median_added_ms(
    gateway: Sequence[RequestRecord], direct: Sequence[RequestRecord], measurement: str
) -> Optional[float]:
    """
    Returns how many milliseconds the gateway added to a typical request, or None if no prompt
    worked on both paths. A negative result means the gateway path was faster, which needs an
    explanation, because the gateway only adds work.

    Both runs sent the same prompts at the same moments. So each prompt is compared with itself,
    and the middle one of these differences is the result. Comparing the two averages instead would
    mix long and short prompts, and one very slow request could decide the outcome.

    `measurement` is "ttft_ms" or "total_ms".
    """
    direct_by_prompt = {r.prompt_id: r for r in direct if r.error is None}
    differences = [
        getattr(r, measurement) - getattr(direct_by_prompt[r.prompt_id], measurement)
        for r in gateway
        if r.error is None and r.prompt_id in direct_by_prompt
    ]
    return statistics.median(differences) if differences else None
