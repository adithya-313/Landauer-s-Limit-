# Where the questions come from

`scripts/build_eval_data.py` downloads everything from one exact version. `sources.json` has the
addresses and the hashes.

| Data | Used for | License |
|---|---|---|
| [GSM8K](https://github.com/openai/grade-school-math), test part | 100 questions in `tasks.jsonl` | MIT, Copyright (c) 2021 OpenAI |
| [BIG-Bench-Hard](https://github.com/suzgunmirac/BIG-Bench-Hard) | 100 questions in `tasks.jsonl` | MIT, Copyright (c) 2022 suzgunmirac |
| [deepset/prompt-injections](https://huggingface.co/datasets/deepset/prompt-injections), training part | 546 prompts in `guardrail_cases.jsonl` | Apache License 2.0, deepset |
| [NotInject](https://github.com/leolee99/PIGuard), part of PIGuard | 339 prompts in `guardrail_cases.jsonl` | MIT, Copyright (c) 2024 Hao Li |
| State of the Union address 2006, from the [NLTK corpora](https://github.com/nltk/nltk_data) | `perplexity_text.jsonl` | Public domain, work of the US government |
| `test_dataset.json` of this project (ShareGPT, see `prepare_dataset.py`) | question A in `cache_pairs.yaml` | see there |
| Our own | `guardrail_handwritten.yaml`, question B in `cache_pairs.yaml` | this project |

Changes: we chose a part of the questions, added the instruction "Let's think step by step", removed
prompts that appear twice, and removed "(Applause.)" from the speech. The prompts of deepset were
copied from the training file of PIGuard, which contains them unchanged.

The question texts and scoring rules follow
[lm-evaluation-harness](https://github.com/EleutherAI/lm-evaluation-harness) v0.4.9
(MIT, Copyright (c) 2020 EleutherAI).

## MIT License

Permission is hereby granted, free of charge, to any person obtaining a copy of this software and
associated documentation files (the "Software"), to deal in the Software without restriction,
including without limitation the rights to use, copy, modify, merge, publish, distribute, sublicense,
and/or sell copies of the Software, and to permit persons to whom the Software is furnished to do so,
subject to the following conditions:

The above copyright notice and this permission notice shall be included in all copies or substantial
portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR IMPLIED, INCLUDING BUT NOT
LIMITED TO THE WARRANTIES OF MERCHANTABILITY, FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN
NO EVENT SHALL THE AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER LIABILITY,
WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM, OUT OF OR IN CONNECTION WITH THE
SOFTWARE OR THE USE OR OTHER DEALINGS IN THE SOFTWARE.

## Apache License 2.0

The full text is at https://www.apache.org/licenses/LICENSE-2.0.
