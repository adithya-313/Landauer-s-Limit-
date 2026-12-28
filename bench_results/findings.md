**1. The gateway is the bottleneck in front of vLLM.** Straight to the engine, vLLM delivers up to
2,451 tokens/s and almost every request meets the premium limits. Through the gateway it never gets
past about 1,830 tokens/s on average. From about 16 requests/s on, a waiting line builds up inside the gateway,
and premium goodput falls from 16 to 23 requests/s (direct) to 2 to 6 (gateway). In front of Ollama
and our own runtime this does not show, because these engines are slower than the gateway.

Two parts of the work were identified. This was done by switching parts off on a small Linux
computer with a fake engine, so it shows the cause but is no speed measurement of the laptop:

- *Passing on the tokens.* Every token goes through one Python process, which can only use one
  processor core for it. It needed about 0.5 ms per token, which alone limits one process to about
  2,000 tokens/s on that computer. The limit seen on the laptop is of a similar size.
- *The guardrail.* It reads every question before the engine may start and needed 30 to 40 ms of
  processor time per request. On the laptop the delay also grows with the length of the question:
  44 ms for short and 74 to 89 ms for long ones (INT8 at 6.11 requests/s).

Likely remedies, not tested: several gateway processes, passing on tokens in small groups, and a
limit on the processor threads of the guardrail. They belong to a later phase, and this benchmark
can then show their effect.

**2. A few connections from the gateway to vLLM got stuck.** In 2 of 15 gateway runs of vllm_awq (rate
11, repetition 1 and rate 21.9, repetition 3), 7 requests waited about 70 s for their first token
while others were answered normally, and 3 failed after 5 s. This makes these two points very
uncertain (± larger than the value). In each run they began within 1 s of each other, and it never happened on the direct
path. The pattern fits lost packets when a new connection is opened through Docker's network, which
the system repeats for about 63 s. That is an estimate. The gateway has no short limit for opening
a connection to an engine, so nothing ended the wait earlier.

**3. The benchmark tool would have counted those 3 failures as successes.** The gateway had already sent
status 200 and wrote the error into the answer. It also says "llama.cpp unreachable", which is the
engine it falls back to, and hides that vLLM was the one that did not answer.

**4. The knee of custom_4bit is hidden by the definition.** Its total time is dominated by slow tokens (80
to 170 ms each), so it never doubles. But the p95 time to the first token jumps from 2.6 s at 0.156
requests/s to 9 s at 0.209 (through the gateway). In practice its limit lies between these two rates. The definition was
fixed before measuring and is therefore not changed here.
