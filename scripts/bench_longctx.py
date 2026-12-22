#!/usr/bin/env python3
"""Long-context benchmark (~62K tokens) for a running llama-server (model alias qwen4).

Repeats a seed text file until the prompt is about --target-tokens long, then measures:
  A) cold prefill of the long prompt + short decode
  B) same long prefix with a different instruction (tests prompt-cache reuse) + decode at depth
Requires: llama-server listening on --base-url (default http://127.0.0.1:8080), model alias 'qwen4'.
Optional: --api-key (or env LLAMA_API_KEY) for Authorization: Bearer.
"""
import argparse, glob, json, os, shutil, subprocess, threading, time, urllib.request

ap = argparse.ArgumentParser()
ap.add_argument('--base-url', default=os.environ.get('LLAMA_BASE_URL', 'http://127.0.0.1:8080'))
ap.add_argument('--api-key', default=os.environ.get('LLAMA_API_KEY'))
ap.add_argument('--prompt-file', default=os.path.join(os.path.dirname(os.path.abspath(__file__)), 'prompt_1k.txt'), help='seed text file repeated to ~62K tokens (default: scripts/prompt_1k.txt next to this script)')
ap.add_argument('--target-tokens', type=int, default=61800)
ap.add_argument('--drm-card', default=os.environ.get('DRM_CARD', 'card1'))
args = ap.parse_args()

BASE = args.base_url.rstrip('/')
HDR = {'Content-Type': 'application/json'}
if args.api_key:
    HDR['Authorization'] = 'Bearer ' + args.api_key

def post(path, body, timeout=7200):
    req = urllib.request.Request(BASE + path, data=json.dumps(body).encode(), headers=HDR)
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read())

def token_count(text):
    try:
        d = post('/tokenize', {'content': text, 'add_special': False}, timeout=180)
        return len(d.get('tokens', []))
    except Exception as e:
        print('tokenize failed:', e)
        return None

base_text = open(args.prompt_file, encoding='utf-8').read()
n_base = token_count(base_text)
print('base_text tokens:', n_base)
reps = max(1, (args.target_tokens - 400) // n_base)
long_text = (base_text + '\n\n') * reps
instr_a = '\n\nInstruction: Summarize the document above in one short sentence.'
instr_b = '\n\nInstruction: What is the first sentence of the document above? Reply with that sentence only.'
prompt_a = long_text + instr_a
prompt_b = long_text + instr_b
ntok = token_count(prompt_a)
print('reps:', reps, 'prompt_a tokens (tokenize, no chat template):', ntok)
while ntok and ntok > 64000 and reps > 1:
    reps -= 1
    long_text = (base_text + '\n\n') * reps
    prompt_a = long_text + instr_a
    prompt_b = long_text + instr_b
    ntok = token_count(prompt_a)
    print('reduced reps:', reps, 'tokens:', ntok)

DEV = f'/sys/class/drm/{args.drm_card}/device'
NV_SMI = shutil.which('nvidia-smi')

def read_int(p):
    try:
        return int(open(p).read().strip())
    except Exception:
        return None

def nv_metrics():
    if not NV_SMI:
        return None
    fields = 'utilization.gpu,memory.used,temperature.gpu,power.draw'
    try:
        out = subprocess.check_output([NV_SMI, '--query-gpu=' + fields, '--format=csv,noheader,nounits'],
                                      text=True, timeout=3).strip().splitlines()
        parts = [p.strip() for p in out[0].split(',')]
        if len(parts) < 4:
            return None
        def f(x):
            return float(x)
        return int(float(parts[0])), int(float(parts[1]) * 1048576), int(float(parts[2])), int(float(parts[3]))
    except Exception:
        return None

hw = None
for d in glob.glob(f'{DEV}/hwmon/hwmon*'):
    if os.path.exists(os.path.join(d, 'temp1_input')):
        hw = d
        break
print('hwmon:', hw)

class Sampler(threading.Thread):
    def __init__(self):
        super().__init__(daemon=True)
        self.stop = False
        self.gpu = []; self.vram = []; self.temp = []; self.power = []
    def run(self):
        while not self.stop:
            nv = nv_metrics()
            if nv is not None:
                g, v, t, p = nv
                self.gpu.append(g); self.vram.append(v); self.temp.append(t); self.power.append(p)
            else:
                g = read_int(f'{DEV}/gpu_busy_percent')
                v = read_int(f'{DEV}/mem_info_vram_used')
                if g is not None: self.gpu.append(g)
                if v is not None: self.vram.append(v)
                if hw:
                    t = read_int(os.path.join(hw, 'temp1_input'))
                    p = read_int(os.path.join(hw, 'power1_input'))
                    if t is not None: self.temp.append(t / 1000.0)
                    if p is not None: self.power.append(p / 1e6)
            time.sleep(1.0)

def run(label, prompt, max_tokens):
    print(f'\n=== {label} ===')
    body = {'model': 'qwen4', 'messages': [{'role': 'user', 'content': prompt}],
            'max_tokens': max_tokens, 'temperature': 0.0, 'seed': 42, 'stream': False,
            'chat_template_kwargs': {'enable_thinking': False}}
    s = Sampler(); s.start()
    t0 = time.time()
    try:
        d = post('/v1/chat/completions', body)
    finally:
        s.stop = True; s.join(timeout=3)
    dt = time.time() - t0
    u = d.get('usage', {}); tm = d.get('timings', {})
    msg = d['choices'][0]['message']; content = msg.get('content') or ''
    print(f"wall={dt:.1f}s prompt_tokens={u.get('prompt_tokens')} cached={u.get('prompt_tokens_details', {}).get('cached_tokens')} completion_tokens={u.get('completion_tokens')} finish={d['choices'][0].get('finish_reason')}")
    print(f"prefill: prompt_n={tm.get('prompt_n')} prompt_ms={tm.get('prompt_ms'):.0f} prompt_tok/s={tm.get('prompt_per_second', 0):.1f}")
    print(f"decode:  predicted_n={tm.get('predicted_n')} predicted_ms={tm.get('predicted_ms'):.0f} predicted_tok/s={tm.get('predicted_per_second', 0):.2f}")
    dn = tm.get('draft_n') or 0; da = tm.get('draft_n_accepted') or 0
    print(f"draft:   n={dn} accepted={da} rate={(da / dn if dn else 0):.2%}")
    def rng(lst): return f"{min(lst):.1f}-{max(lst):.1f}" if lst else "n/a"
    print(f"gpu_busy%={rng(s.gpu)} | vram_used={rng(s.vram)} | tempC={rng(s.temp)} | powerW={rng(s.power)} | samples={len(s.gpu)}")
    print(f"content_chars={len(content)} head={content[:160]!r}")

run('A: cold prefill ~62K + 128 decode', prompt_a, 128)
run('B: same prefix (prompt cache) + 256 decode at depth', prompt_b, 256)
