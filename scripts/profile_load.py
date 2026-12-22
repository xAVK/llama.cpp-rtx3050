#!/usr/bin/env python3
"""Sample GPU/CPU load, clocks, VRAM, temperature and power during prefill & decode.

Supports NVIDIA (nvidia-smi) and AMD (amdgpu sysfs, DRM_CARD default card1).
Env: LLAMA_BASE_URL (default http://127.0.0.1:8080), LLAMA_API_KEY (optional).
"""
import glob, json, os, shutil, subprocess, threading, time, urllib.request

DRM = f"/sys/class/drm/{os.environ.get('DRM_CARD', 'card1')}/device"
PORT = int(os.environ.get('LLAMA_PORT', '8080'))
BASE_URL = os.environ.get('LLAMA_BASE_URL', f"http://127.0.0.1:{PORT}").rstrip("/")
API_KEY = os.environ.get('LLAMA_API_KEY', '').strip()
URL = BASE_URL + "/v1/chat/completions"
HEADERS = {"Content-Type": "application/json"}
if API_KEY:
    HEADERS["Authorization"] = "Bearer " + API_KEY

NV_SMI = shutil.which('nvidia-smi')
GPU = f"{DRM}/gpu_busy_percent"
MEM = f"{DRM}/mem_busy_percent"
SCLK = f"{DRM}/pp_dpm_sclk"
HZ = 100
TEMP_PATH = (glob.glob(f'{DRM}/hwmon/hwmon*/temp1_input') or [''])[0]
POWER_PATH = (glob.glob(f'{DRM}/hwmon/hwmon*/power1_input') or [''])[0]


def rd(path):
    try:
        return open(path).read().strip()
    except Exception:
        return "?"


def num(path):
    v = rd(path)
    try:
        return int(v)
    except Exception:
        return -1


def current_sclk():
    for line in rd(SCLK).splitlines():
        if '*' in line:
            return line.split('*')[0].strip()
    return '?'


def nv_sample():
    if not NV_SMI:
        return None
    fields = ('utilization.gpu,utilization.memory,memory.used,clocks.current.graphics,'
              'temperature.gpu,power.draw')
    try:
        out = subprocess.check_output([NV_SMI, '--query-gpu=' + fields, '--format=csv,noheader,nounits'],
                                      text=True, timeout=3).strip().splitlines()
        p = [x.strip() for x in out[0].split(',')]
        if len(p) < 6:
            return None
        return {
            'gpu': float(p[0]), 'mem': float(p[1]), 'vram_mb': float(p[2]),
            'sclk': p[3] + ' MHz', 'temp': float(p[4]), 'power': float(p[5]),
        }
    except Exception:
        return None


def amd_sample():
    note = rd(SCLK)
    clk = '?'
    for line in note.splitlines():
        if '*' in line:
            clk = line.split('*')[0].strip()
            break
    temp = num(TEMP_PATH)
    power = num(POWER_PATH)
    return {
        'gpu': float(num(GPU)), 'mem': float(num(MEM)), 'vram_mb': num(f"{DRM}/mem_info_vram_used") / 1e6,
        'sclk': clk, 'temp': temp / 1000.0 if temp >= 0 else -1,
        'power': power / 1e6 if power >= 0 else -1,
    }


def cpu_times():
    p = open('/proc/stat').readline().split()
    v = list(map(int, p[1:]))
    return v[3] + v[4], sum(v)


def proc_times(pid):
    try:
        d = open(f'/proc/{pid}/stat').read()
        r = d.rfind(')')
        f = d[r + 2:].split()
        return int(f[11]) + int(f[12])
    except Exception:
        return None


def llama_pid():
    out = subprocess.run(['pgrep', '-n', '-f', 'llama-server'], capture_output=True, text=True).stdout.strip()
    return int(out) if out.isdigit() else None


def run_case(label, prompt, max_tokens, extra=None):
    body = {"model": "qwen4", "messages": [{"role": "user", "content": prompt}],
            "max_tokens": max_tokens, "temperature": 0.0, "stream": False,
            "chat_template_kwargs": {"enable_thinking": False}}
    if extra:
        body.update(extra)
    res = {}

    def work():
        req = urllib.request.Request(URL, data=json.dumps(body).encode(), headers=HEADERS)
        with urllib.request.urlopen(req, timeout=3600) as r:
            res['data'] = json.loads(r.read())

    pid = llama_pid()
    t0 = time.time()
    th = threading.Thread(target=work)
    th.start()
    samples = []
    prev_idle, prev_total = cpu_times()
    prev_proc = proc_times(pid) if pid else None
    prev_t = time.time()
    while th.is_alive():
        time.sleep(0.5)
        idle, total = cpu_times()
        now = time.time()
        p = proc_times(pid) if pid else None
        dt = now - prev_t
        cpu_busy = 100.0 * (1.0 - (idle - prev_idle) / max(1, total - prev_total))
        proc_pct = (100.0 * (p - prev_proc) / HZ / dt) if (p is not None and prev_proc is not None and dt > 0) else -1
        gpu = nv_sample() or amd_sample()
        samples.append((gpu['gpu'], gpu['mem'], cpu_busy, proc_pct, gpu['sclk'],
                        gpu['temp'], gpu['power'], gpu['vram_mb']))
        prev_idle, prev_total, prev_proc, prev_t = idle, total, p, now
    th.join()
    dt = time.time() - t0
    d = res.get('data', {})
    tm, u = d.get('timings', {}), d.get('usage', {})
    print(f"=== {label} === wall={dt:.1f}s prompt_tokens={u.get('prompt_tokens')} completion={u.get('completion_tokens')}")
    print(f"  prefill={tm.get('prompt_per_second', 0):.1f} tok/s decode={tm.get('predicted_per_second', 0):.2f} tok/s")
    if samples:
        g = [s[0] for s in samples if s[0] >= 0]
        m = [s[1] for s in samples if s[1] >= 0]
        c = [s[2] for s in samples]
        pc = [s[3] for s in samples if s[3] >= 0]
        tp = [s[5] for s in samples if s[5] >= 0]
        pw = [s[6] for s in samples if s[6] >= 0]
        vr = [s[7] for s in samples if s[7] >= 0]
        clk = sorted(set(s[4] for s in samples))
        print(f"  gpu_busy% avg={sum(g)/len(g):.1f} max={max(g) if g else -1} | mem_busy% avg={sum(m)/len(m):.1f} max={max(m) if m else -1}")
        print(f"  cpu_busy% sys avg={sum(c)/len(c):.1f} max={max(c):.1f} | llama_server cpu% avg={sum(pc)/len(pc):.0f} max={max(pc):.0f} (800% = 8 cores)")
        if tp:
            print(f"  temp C: avg={sum(tp)/len(tp):.1f} max={max(tp):.1f} | power W: avg={sum(pw)/len(pw):.1f} max={max(pw):.1f}")
        if vr:
            print(f"  VRAM: avg={sum(vr)/len(vr):.0f} MB max={max(vr):.0f} MB")
        print(f"  clocks: {clk}  | samples={len(samples)}")


code_prompt = ("Write a Python class `TTLCache` with thread-safe get/set/delete, per-key TTL, "
               "max capacity with LRU eviction, and a unittest suite. Return complete code only.")
long_text = ("The quick brown fox jumps over the lazy dog. " * 40 + "\n") * 8
long_prompt = ("Below is a log excerpt. Summarize in one sentence what happened.\n\n" + long_text +
               "\nQuestion: how many lines mention 'fox'? Answer with one number.")

run_case("DECODE code 512tok", code_prompt, 512)
run_case("PREFILL 3.2k prompt +4tok", long_prompt, 4)
