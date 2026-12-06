"""Small, dependency-free benchmark for local and cloud LLM endpoints.

Works with any OpenAI-compatible chat endpoint: Ollama, vLLM, llama.cpp server, LM Studio.

Usage:
    python bench.py --base-url http://localhost:11434/v1 --model gpt-oss:20b
    python bench.py --base-url http://<cloud-host>:8000/v1 --model openai/gpt-oss-120b --runs 3

An API key, if the endpoint needs one, is read from the BENCH_API_KEY environment variable (never from arguments,
so it doesn't end up in shell history or result files).

Results are appended to results/<date>-<model>.json, and a summary table is printed.
"""
import argparse
import json
import os
import re
import statistics
import time
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

HERE = Path(__file__).resolve().parent


def chat(base_url, model, prompt, max_tokens, timeout):
    """Stream one answer. Returns (text, total_seconds, first_token_seconds, output_tokens, prompt_tokens).

    Streaming separates waiting time (prompt reading, model load) from generation speed.
    """
    body = {'model': model, 'messages': [{'role': 'user', 'content': prompt}],
            'max_tokens': max_tokens, 'temperature': 0, 'stream': True,
            'stream_options': {'include_usage': True}}
    headers = {'Content-Type': 'application/json'}
    key = os.environ.get('BENCH_API_KEY')
    if key:
        headers['Authorization'] = f'Bearer {key}'
    req = urllib.request.Request(base_url.rstrip('/') + '/chat/completions',
                                 data=json.dumps(body).encode(), headers=headers)
    start = time.perf_counter()
    first, parts, chunks, usage = None, [], 0, {}
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        for raw in resp:
            line = raw.decode('utf-8', 'replace').strip()
            if not line.startswith('data:'):
                continue
            payload = line[5:].strip()
            if payload == '[DONE]':
                break
            data = json.loads(payload)
            usage = data.get('usage') or usage
            for choice in data.get('choices') or []:
                delta = choice.get('delta') or {}
                piece = delta.get('content') or ''
                thinking = delta.get('reasoning_content') or delta.get('reasoning') or ''
                if piece or thinking:
                    chunks += 1
                    if first is None:
                        first = time.perf_counter() - start
                parts.append(piece)
    seconds = time.perf_counter() - start
    out_tok = usage.get('completion_tokens') or chunks or None
    return ''.join(parts), seconds, first, out_tok, usage.get('prompt_tokens')


def strip_thinking(text):
    """Drop <think>...</think> blocks some reasoning models emit, so checks see only the answer."""
    return re.sub(r'<think>.*?</think>', '', text, flags=re.S).strip()


def check(task, text):
    """Return True if the answer passes the task's automatic check."""
    answer = strip_thinking(text)
    kind, want = task['check'], task['expect']
    if kind == 'contains':
        return all(w.lower() in answer.lower() for w in want)
    if kind == 'regex':
        return re.search(want, answer, flags=re.S | re.I) is not None
    if kind == 'json_keys':
        m = re.search(r'\{.*\}', answer, flags=re.S)
        try:
            obj = json.loads(m.group(0)) if m else None
        except json.JSONDecodeError:
            return False
        return isinstance(obj, dict) and all(obj.get(k) == v for k, v in want.items())
    if kind == 'python':
        return run_python_check(answer, want)
    raise ValueError(f'unknown check type: {kind}')


def run_python_check(answer, tests):
    """Extract the first python code block and run the given asserts against it in a fresh namespace.

    Only for trusted task files you wrote yourself: this executes model-written code.
    """
    m = re.search(r'```(?:python)?\s*\n(.*?)```', answer, flags=re.S)
    code = m.group(1) if m else answer
    ns = {}
    try:
        exec(code, ns)  # noqa: S102 - deliberate, see docstring
        exec(tests, ns)  # noqa: S102
        return True
    except Exception:
        return False


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--base-url', required=True, help='OpenAI-compatible base URL, ending in /v1')
    ap.add_argument('--model', required=True)
    ap.add_argument('--tasks', default=str(HERE / 'tasks.json'))
    ap.add_argument('--runs', type=int, default=1, help='repeat each task N times (speed is averaged)')
    ap.add_argument('--max-tokens', type=int, default=2048)
    ap.add_argument('--timeout', type=int, default=600)
    ap.add_argument('--label', default='', help='free-text note, e.g. hardware: "RX 7900 XT" or "MI300X"')
    args = ap.parse_args()

    tasks = json.loads(Path(args.tasks).read_text(encoding='utf-8'))
    print('warming up (loads the model so load time is not counted)...')
    try:
        chat(args.base_url, args.model, 'Reply with OK.', 8, args.timeout)
    except Exception as e:
        print(f'warm-up failed: {str(e)[:200]}')

    def r3(x):
        return round(x, 3) if x is not None else None

    rows = []
    for task in tasks:
        for run in range(args.runs):
            try:
                text, secs, first, out_tok, in_tok = chat(args.base_url, args.model, task['prompt'],
                                                          args.max_tokens, args.timeout)
                ok = check(task, text)
                err = None
            except Exception as e:  # keep going; record the failure
                text, secs, first, out_tok, in_tok, ok, err = '', None, None, None, None, False, str(e)[:200]
            gen_secs = secs - first if secs is not None and first is not None else None
            # generation speed: tokens after the first one, over the time after the first one
            tps = round((out_tok - 1) / gen_secs, 1) if out_tok and out_tok > 1 and gen_secs else None
            rows.append({'task': task['id'], 'category': task['category'], 'run': run + 1, 'passed': ok,
                         'seconds': r3(secs), 'first_token_seconds': r3(first), 'output_tokens': out_tok,
                         'prompt_tokens': in_tok, 'tokens_per_sec': tps, 'error': err,
                         'answer_preview': strip_thinking(text)[:300]})
            mark = 'PASS' if ok else ('ERR ' if err else 'fail')
            show = lambda v: '-' if v is None else v  # noqa: E731
            print(f"{mark}  {task['id']:<22} {show(r3(secs)):>7}s total  {show(r3(first)):>6}s to first token  "
                  f"{show(tps):>6} tok/s")

    passed = sum(r['passed'] for r in rows)
    speeds = [r['tokens_per_sec'] for r in rows if r['tokens_per_sec']]
    firsts = [r['first_token_seconds'] for r in rows if r['first_token_seconds'] is not None]
    summary = {'model': args.model, 'label': args.label, 'base_url_host': args.base_url.split('/')[2],
               'date': datetime.now(timezone.utc).isoformat(timespec='seconds'),
               'passed': passed, 'total': len(rows),
               'median_tokens_per_sec': statistics.median(speeds) if speeds else None,
               'median_first_token_seconds': statistics.median(firsts) if firsts else None}
    print(f"\n{args.model}: {passed}/{len(rows)} passed, median {summary['median_tokens_per_sec']} tok/s, "
          f"median {summary['median_first_token_seconds']}s to first token")

    out = HERE / 'results'
    out.mkdir(exist_ok=True)
    safe = re.sub(r'[^A-Za-z0-9._-]+', '_', args.model)
    path = out / f"{datetime.now().strftime('%Y-%m-%d')}-{safe}.json"
    path.write_text(json.dumps({'summary': summary, 'rows': rows}, indent=2), encoding='utf-8')
    print(f'saved {path.relative_to(HERE)}')


if __name__ == '__main__':
    main()
