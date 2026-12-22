#!/usr/bin/env python3
"""Rewrite/copy benchmark: prompt contains a code file, model must reproduce it with docstrings.
This is the workload where ngram prompt-lookup drafter shines (repeats prompt text).

Usage: bench_rewrite.py [port]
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

lines = ["import time", "from typing import Dict, List, Optional", ""]
for i in range(28):
    lines += [
        f"def handler_{i}(items: List[Dict[str, int]], limit: int = {i + 3}) -> Dict[str, int]:",
        f"    total = 0",
        f"    seen = {{}}",
        f"    for idx, item in enumerate(items):",
        f"        key = str(item.get('id', idx))",
        f"        if key in seen:",
        f"            continue",
        f"        seen[key] = item.get('value', {i})",
        f"        total += seen[key] * (limit - {i})",
        f"        if total > 10_000:",
        f"            total -= 10_000",
        f"    return {{'count': len(seen), 'total': total}}",
        "",
    ]
code = "\n".join(lines)
prompt = (
    "Below is a Python module.\n```python\n" + code + "```\n\n"
    "Rewrite the module adding a one-line docstring to every function. "
    "Keep every line of code identical. Output only the complete file in a python code block."
)
print(f"prompt chars={len(prompt)}")

body = {
    "model": "qwen4",
    "messages": [{"role": "user", "content": prompt}],
    "max_tokens": 900,
    "temperature": 0.0,
    "stream": False,
    "chat_template_kwargs": {"enable_thinking": False},
}
req = urllib.request.Request(url, data=json.dumps(body).encode(), headers=HEADERS)
t0 = time.time()
with urllib.request.urlopen(req, timeout=3600) as r:
    data = json.loads(r.read())
dt = time.time() - t0
tm, u = data.get("timings", {}), data.get("usage", {})
msg = data["choices"][0]["message"]
content = msg.get("content") or ""
print(f"wall={dt:.2f}s prompt_tokens={u.get('prompt_tokens')} completion_tokens={u.get('completion_tokens')} finish={data['choices'][0].get('finish_reason')}")
print(f"prefill={tm.get('prompt_per_second', 0):.1f} tok/s decode={tm.get('predicted_per_second', 0):.2f} tok/s")
print(f"draft_n={tm.get('draft_n')} accepted={tm.get('draft_n_accepted')} rate={(tm.get('draft_n_accepted', 0) / tm['draft_n'] if tm.get('draft_n') else 0):.2%}")
print("content chars:", len(content))
print("has handler_27:", "handler_27" in content, "has docstring:", '"""' in content)
print("timings keys:", sorted(tm.keys()))
