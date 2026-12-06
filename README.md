# local-ai-benchmarks

A small, dependency-free benchmark for comparing open LLMs on local hardware and cloud GPUs before buying hardware.

I'm evaluating whether a single 128 GB unified-memory machine (such as an AMD Ryzen AI Max+ 395 / Ryzen AI Halo box)
can run a capable personal assistant locally. This repo measures two things for each model and machine:

- **Quality:** a fixed task set (reasoning, coding, extraction, instruction-following, summarization) with automatic
  pass/fail checks, so runs are comparable.
- **Speed:** generation tokens per second (streamed, after the first token), time to first token, and total time per
  answer. A warm-up request loads the model first, so load time isn't counted.

## Run it

Needs Python 3.9+ and an OpenAI-compatible endpoint (Ollama, vLLM, llama.cpp server, LM Studio). No packages to
install.

```bash
# Local, with Ollama
python bench.py --base-url http://localhost:11434/v1 --model gpt-oss:20b --label "RX 7900 XT 20GB"

# Cloud GPU running vLLM
python bench.py --base-url http://<host>:8000/v1 --model openai/gpt-oss-120b --label "MI300X" --runs 3
```

If the endpoint needs a key, set `BENCH_API_KEY` in the environment. Keys are never written to results.

Results go to `results/<date>-<model>.json`, with a summary (pass count, median tokens/sec) and each answer.

## Tasks

`tasks.json` holds the prompts and checks. Check types:

| Type | Passes when |
|---|---|
| `contains` | every listed word appears in the answer |
| `regex` | the pattern matches the answer |
| `json_keys` | the answer contains a JSON object with these exact key values |
| `python` | the answer's code block runs and the asserts pass (only use with task files you trust: it executes model output) |

Reasoning models' `<think>` blocks are stripped before checking.

## Results

| Date | Model | Hardware | Passed | Median tok/s | Median s to first token | Avg s per answer |
|---|---|---|---|---|---|---|
| 2026-12-05 | Qwen3.6 35B-A3B (MoE, thinking) | RX 7900 XT 20 GB, Ollama | 8/8 | 47.3 | 2.6 | 24.7 |
| 2026-12-05 | Dolphin Mistral 24B Venice (Q4_K_M) | RX 7900 XT 20 GB, Ollama | 7/8 | 39.2 | 2.1 | 3.9 |

Notes:
- The mixture-of-experts model generates faster but thinks before answering, so each answer takes longer overall.
- Dolphin's miss: it extracted the part as "bracket BR-220" instead of "BR-220".
- Both models clear most of this starter set, so it's too easy to separate stronger models. Harder tasks come next,
  before the cloud runs.

## Plan

1. Baseline on my current desktop GPU (20 GB).
2. Larger mixture-of-experts models (e.g., gpt-oss-120b, Qwen3 MoE) on AMD Developer Cloud GPUs.
3. Decide whether a 128 GB unified-memory box is worth buying, based on the quality and speed gap.

## License

MIT
