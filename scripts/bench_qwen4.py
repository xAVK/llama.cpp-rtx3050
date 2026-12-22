#!/usr/bin/env python3
"""Benchmark llama-server: decode speed, MTP acceptance, prompt (prefill) speed.

Usage: bench_qwen4.py [port]
Env: LLAMA_BASE_URL (overrides port, e.g. http://127.0.0.1:8080), LLAMA_API_KEY (optional).
"""
import json, os, sys, time, urllib.request

port = int(sys.argv[1]) if len(sys.argv) > 1 else int(os.environ.get("LLAMA_PORT", "8080"))
BASE_URL = os.environ.get("LLAMA_BASE_URL", f"http://127.0.0.1:{port}").rstrip("/")
API_KEY = os.environ.get("LLAMA_API_KEY", "").strip()
url = BASE_URL + "/v1/chat/completions"
HEADERS = {"Content-Type": "application/json"}
if API_KEY:
    HEADERS["Authorization"] = "Bearer " + API_KEY

code_prompt = (
    "Write a Python class `TTLCache` with thread-safe get/set/delete, "
    "per-key TTL, max capacity with LRU eviction, and a unittest suite. "
    "Return complete code only."
)
long_text = ("The quick brown fox jumps over the lazy dog. " * 40 + "\n") * 8
long_prompt = (
    "Below is a log excerpt. Summarize in one sentence what happened.\n\n"
    + long_text
    + "\nQuestion: how many lines mention 'fox'? Answer with one number."
)

def ask(prompt, max_tokens, label, reasoning_effort=None):
    body = {
        "model": "qwen4",
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": max_tokens,
        "temperature": 0.0,
        "stream": False,
    }
    if reasoning_effort is not None:
        body["reasoning_effort"] = reasoning_effort
    req = urllib.request.Request(url, data=json.dumps(body).encode(), headers=HEADERS)
    t0 = time.time()
    with urllib.request.urlopen(req, timeout=3600) as r:
        data = json.loads(r.read())
    dt = time.time() - t0
    tm = data.get("timings", {})
    u = data.get("usage", {})
    msg = data["choices"][0]["message"]
    content = msg.get("content") or ""
    reasoning = msg.get("reasoning_content") or ""
    print(f"=== {label} ===")
    print(f"wall={dt:.2f}s  prompt_tokens={u.get('prompt_tokens')} completion_tokens={u.get('completion_tokens')}")
    print(f"prefill: {tm.get('prompt_per_second', 0):.1f} tok/s  (n={tm.get('prompt_n')}, ms={tm.get('prompt_ms')})")
    print(f"decode : {tm.get('predicted_per_second', 0):.2f} tok/s (n={tm.get('predicted_n')}, ms={tm.get('predicted_ms')})")
    print(f"draft  : n={tm.get('draft_n')} accepted={tm.get('draft_n_accepted')} "
          f"rate={(tm.get('draft_n_accepted', 0) / tm['draft_n'] if tm.get('draft_n') else 0):.2%}")
    print(f"finish_reason={data['choices'][0].get('finish_reason')} content_chars={len(content)} reasoning_chars={len(reasoning)}")
    print("content head:", content[:160].replace("\n", " "))
    print()

ask(code_prompt, 384, "code, MTP draft on (default)")
ask(long_prompt, 64, "long prompt prefill (2nd request, prompt cache cold for this text)")
ask(code_prompt, 384, "code, repeat (prompt cache warm)")
