#!/usr/bin/env python3
"""Code-output benchmark: compare thinking on/off and reasoning_effort low.

Env: LLAMA_BASE_URL (default http://127.0.0.1:8080), LLAMA_API_KEY (optional).
"""
import json, os, time, urllib.request

BASE_URL = os.environ.get("LLAMA_BASE_URL", "http://127.0.0.1:8080").rstrip("/")
API_KEY = os.environ.get("LLAMA_API_KEY", "").strip()
url = BASE_URL + "/v1/chat/completions"
HEADERS = {"Content-Type": "application/json"}
if API_KEY:
    HEADERS["Authorization"] = "Bearer " + API_KEY
prompt = ("Write a Python class `TTLCache` with thread-safe get/set/delete, per-key TTL, "
          "max capacity with LRU eviction, and a unittest suite. Return complete code only.")

def ask(label, extra):
    body = {"model": "qwen4", "messages": [{"role": "user", "content": prompt}],
            "max_tokens": 512, "temperature": 0.0, "stream": False}
    body.update(extra)
    req = urllib.request.Request(url, data=json.dumps(body).encode(), headers=HEADERS)
    t0 = time.time()
    with urllib.request.urlopen(req, timeout=3600) as r:
        data = json.loads(r.read())
    dt = time.time() - t0
    tm, u = data.get("timings", {}), data.get("usage", {})
    msg = data["choices"][0]["message"]
    content, reasoning = msg.get("content") or "", msg.get("reasoning_content") or ""
    print(f"=== {label} ===")
    print(f"wall={dt:.2f}s prompt={u.get('prompt_tokens')} completion={u.get('completion_tokens')} finish={data['choices'][0].get('finish_reason')}")
    print(f"prefill={tm.get('prompt_per_second', 0):.1f} tok/s  decode={tm.get('predicted_per_second', 0):.2f} tok/s  "
          f"draft={tm.get('draft_n')} accepted={tm.get('draft_n_accepted')} "
          f"rate={(tm.get('draft_n_accepted', 0) / tm['draft_n'] if tm.get('draft_n') else 0):.2%}")
    print(f"content_chars={len(content)} reasoning_chars={len(reasoning)}")
    print("head:", (content or reasoning)[:160].replace("\n", " "))
    print()

ask("thinking off (chat_template_kwargs)", {"chat_template_kwargs": {"enable_thinking": False}})
ask("reasoning_effort=low", {"reasoning_effort": "low"})
ask("thinking off, repeat (warm)", {"chat_template_kwargs": {"enable_thinking": False}})
