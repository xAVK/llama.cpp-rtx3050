# llama.cpp RTX 3050 - Qwen4-35B-A3B on 6 GB VRAM (CUDA + CPU experts)

A lightly patched **llama.cpp b13563** (upstream commit `cf11ccf`) for running **Qwen4-35B-A3B
UD-Q4_K_XL** on one **NVIDIA GeForce RTX 3050 6 GB** (GA107, sm_86) with the MoE experts in system
RAM.

> **Tested on one machine only.** All numbers below come from the single configuration listed here.
> Absolute speed will vary with CPU, RAM speed, NVIDIA driver/CUDA version and model quant; treat the
> relative gains as directional.

## Tested system

| Component | Configuration |
|---|---|
| GPU | NVIDIA GeForce RTX 3050 6 GB desktop (GA107, sm_86, PCI ID `10de:2584`), 6144 MiB VRAM, driver 595.71.05 / CUDA 13.2 |
| CPU | Intel Core i9-14900K (8 P-cores + 16 E-cores, 32 threads) |
| RAM | 64 GB DDR5-5600 (61.3 GiB usable) |
| OS | Ubuntu 26.04 LTS, kernel 7.0.0-22-generic |
| GPU unlock | [Zagitta/gpu-unlock](https://github.com/Zagitta/gpu-unlock) v2.0.0 with the GA107 `0x2584` patch enabled (see below) |
| Toolchain | `nvcc` 12.4.131, `gcc-13` / `g++-13` 13.4.0, CMake + Ninja |
| llama.cpp | b13563 (base commit `cf11ccf`), CUDA backend (`GGML_CUDA=ON`, `CMAKE_CUDA_ARCHITECTURES=86`, `GGML_NATIVE=ON`) |
| Model | [unsloth/Qwen4-35B-A3B-GGUF](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF), `UD-Q4_K_XL` (24.7 GB shard 1 + 11.5 GB PLE shard 2) |

## What is patched (2 files)

Diff against upstream b13563 (`cf11ccf`): **2 files changed, 46 insertions(+), 2 deletions(-)**. The
unified diff is in [`patches/rtx3050-b13563.patch`](patches/rtx3050-b13563.patch); apply it to a clean
b13563 checkout with `git apply patches/rtx3050-b13563.patch`.

| File | Change | Result here |
|---|---|---|
| `ggml/src/ggml-cpu/ggml-cpu.c` | **`LLAMA_MOE_TAIL_SKIP=<rank>`** env variable (0 = off, default). In a speculative verify window (2-8 tokens), a host/CPU expert that *every* token of the window routes at rank >= N is skipped (its output row is zeroed, other weights are not renormalised). Prompt batches (> 8 tokens) and single-token decode are untouched. Semantics follow [Strata](https://github.com/Niko1221/Strata) (`STRATA_ROUTE_TAIL_SKIP`) and [tandem.cpp](https://github.com/ewhacc/tandem.cpp) (`LLAMA_MOE_TAIL_SKIP`). | decode **+~16-17%** at `=5` (approximate output); `=7` gives only ~+3%, `=4` is faster but rejected as too aggressive |
| `ggml/src/ggml-cuda/internal-ops.cu` | replace `<immintrin.h>` with `<xmmintrin.h>` (the file only uses `_mm_pause()` on x86_64) | fixes the CUDA build with `gcc-13` + CUDA 12.4 on Ubuntu 26.04, where `<immintrin.h>` pulls AMX intrinsics unknown to `g++-13`; no runtime behaviour change |

Upstream `README.md` is preserved as `README.upstream.md`.

This repository is a single snapshot commit of the upstream **b13563** tree with the changes applied;
upstream git history is not included. To compare against upstream, fetch tag `b13563` from
`ggml-org/llama.cpp`:

```bash
git fetch --depth 1 https://github.com/ggml-org/llama.cpp.git tag b13563
```

## Build

Tested packages on Ubuntu 26.04: `build-essential cmake ninja-build nvidia-cuda-toolkit gcc-13 g++-13`
(other distributions: install CUDA 12.4+ and a matching host compiler).

```bash
cmake -S . -B build-cuda -G Ninja -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_C_COMPILER=/usr/bin/gcc-13 -DCMAKE_CXX_COMPILER=/usr/bin/g++-13 \
  -DGGML_CUDA=ON -DCMAKE_CUDA_COMPILER=/usr/bin/nvcc \
  -DCMAKE_CUDA_HOST_COMPILER=/usr/bin/g++-13 \
  -DCMAKE_CUDA_ARCHITECTURES=86 -DGGML_NATIVE=ON \
  -DLLAMA_CURL=OFF -DLLAMA_BUILD_TESTS=OFF -DLLAMA_BUILD_EXAMPLES=OFF
ninja -C build-cuda -j 30 llama-server
```

Notes:
- `sm_86` is the RTX 3050 (Ampere GA107) architecture. Remove `-DCMAKE_CUDA_ARCHITECTURES=86` or
  change it for a different GPU.
- CUDA 12.4 does not officially support the host `gcc-15` shipped by Ubuntu 26.04, hence `gcc-13` /
  `g++-13` for both host and CUDA host compilation. The `<xmmintrin.h>` change in the patch is needed
  for that combination.
- User-space only for llama.cpp itself; [gpu-unlock](#optional-gpu-unlock-for-ga107-10de2584) is an
  optional kernel/driver modification described below.

## Run

Example (also in [`scripts/run-qwen4-rtx3050.sh`](scripts/run-qwen4-rtx3050.sh)):

```bash
export LLAMA_DIR="$HOME/llama.cpp-rtx3050/build-cuda/bin"
export MODEL_DIR="$HOME/models/Qwen4-35B-A3B/UD-Q4_K_XL"
./scripts/run-qwen4-rtx3050.sh
```

The launcher defaults to the configuration below and accepts env overrides `LLAMA_DIR`, `MODEL_DIR`,
`THREADS`, `N_CPU_MOE`, `CTX`, `BATCH`, `UBATCH`, `DRAFT_N`, `HOST`, `PORT`, `LLAMA_MOE_TAIL_SKIP`
and `QWEN4_EXTRA_ARGS`. To expose the API on LAN with a key:

```bash
export LLAMA_API_KEY="$(cat /path/to/api-key-file)"
export HOST=0.0.0.0
export QWEN4_EXTRA_ARGS="--metrics"
./scripts/run-qwen4-rtx3050.sh
```

Why these flags (measured on the test system):

| Flag / env | Reason |
|---|---|
| `--n-cpu-moe 39` | experts of the first 39 MoE layers in RAM, dense layers + attention + KV + the remaining MoE layer on GPU. With 39 the server uses ~5.4-5.5 GiB of 6 GiB VRAM. `--n-cpu-moe 40` / 32K was slightly slower here (55.4 decode / 618.5 prefill). |
| `-ot "per_layer_token_embd.weight=CPU"` | keeps the 11.5 GB PLE / n-gram table in RAM, not VRAM |
| `--load-mode none` | faster than mmap here |
| `-t 8 -tb 8` | P-cores only on a hybrid CPU; much faster than 24 threads. `-tb` must stay equal to `-t`: MTP verify batches also use the batch thread count. |
| `-b 2048 -ub 2048` | best prefill here: +33% over `-ub 1024` (625.7 vs 464.6 tok/s on the 3.2K prompt) |
| `-fa on -ctk q8_0 -ctv q8_0` | flash attention on, Q8_0 KV cache; fits 64K context in 6 GB VRAM alongside 39 CPU expert layers |
| `--spec-type draft-mtp --spec-draft-n-max 2` | built-in MTP layer as drafter; `n-max 3` was slower |
| `--spec-draft-ngl all --spec-draft-n-ubatch 128 -ctkd q8_0 -ctvd q8_0` | MTP draft on GPU, small draft buffers and Q8_0 draft KV: saves VRAM, same speed |
| `LLAMA_MOE_TAIL_SKIP=5` | our CPU verify skip (approximate; see above). `=4` was faster but rejected; `=7` was much slower on the CUDA path |

Model files: download both `UD-Q4_K_XL` shards from
[unsloth/Qwen4-35B-A3B-GGUF](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF) into `MODEL_DIR`
(`scripts/run-qwen4-rtx3050.sh` defaults to `~/models/Qwen4-35B-A3B/UD-Q4_K_XL/`; point `-m` at shard
1, llama.cpp finds shard 2 by name).

On this setup the server uses ~5.4-5.5 GiB of 6 GiB VRAM (`nvidia-smi` showed 5.5-5.6 GiB used
including desktop/compositor overhead). Keep ~0.5 GiB free: a spill to system memory via CUDA
unified memory drops speed sharply. Optional vision: add
`--mmproj mmproj-F16.gguf --no-mmproj-offload` (projector stays in RAM).

## Optional: gpu-unlock for GA107 `[10de:2584]`

This machine also runs [Zagitta/gpu-unlock](https://github.com/Zagitta/gpu-unlock) v2.0.0 (GPL-2.0)
with the GA107 desktop ID enabled. Upstream v2.0.0 `recipes.c` did not list `0x2584`; the 2-line patch
from [issue #414](https://github.com/Zagitta/gpu-unlock/issues/414) /
[PR #380](https://github.com/Zagitta/gpu-unlock/pull/380) adds:

```c
#define GA107(id) { id, 0x177, &ga10x }
...
GA107(0x2584),
```

The patch is included as [`patches/gpu-unlock-ga107-0x2584.patch`](patches/gpu-unlock-ga107-0x2584.patch)
(under the GPL-2.0 license of gpu-unlock; it applies to `kernel/gpu_unlock/recipes.c` of v2.0.0). Build
the DKMS + firmware debs (`make deb`), install them with `dpkg -i` (plain `apt-get install` skipped
same-version packages on this machine), add `gpu_unlock.targets=all` to `GRUB_CMDLINE_LINUX_DEFAULT`,
run `update-grub` and reboot. Confirm the unlock in root `dmesg`:

```bash
sudo dmesg | grep gpu_unlock
# ... stage=claim device=0x2584 ...
# ... stage=host ss0=0x88888888 ss1=0x8 ...
# ... stage=handoff ret=0 ...
# ... gpu_unlock: unlocked
```

On this RTX 3050 6 GB (GA107) the unlock works, but for **Qwen4 UD-Q4_K_XL in llama.cpp it gave no
measurable speedup** (see the A/B table below). The project itself notes that quantized GGUF paths
gain only 0-15% (mostly long-context prefill), while dense FP16/BF16/TF32 GEMM workloads can gain
~1.6x on tensor cores; we did not run a dense BF16 model here. A full Qwen4 BF16 model is not
runnable on this machine: `unsloth/Qwen4-35B-A3B-GGUF` BF16 files total ~112.8 GB (main ~71.9 GB +
PLE ~41.0 GB), more than 61.3 GiB RAM + 6 GB VRAM.

Rollback: restore the `/etc/default/grub` and `/boot/grub/grub.cfg` backups (or remove
`gpu_unlock.targets=all`), run `sudo update-grub`, reboot; optionally purge `gpu-unlock-dkms` and
`gpu-unlock-firmware`. Back up GRUB files before editing.

## Results (single tested system)

### Decode tuning path - code prompt, thinking off, 512 tokens, greedy

| Configuration | Decode, tok/s |
|---|---:|
| Prebuilt CUDA b13563, `n-cpu-moe 39`, 64K, `ub 1024`, no tail skip | 47.5-49.6 (avg 48.7) |
| Patched CUDA, `TAIL_SKIP=7`, same config | 49.4-51.1 (avg 50.2, +~3%) |
| Patched CUDA, `TAIL_SKIP=5`, same config | 56.2-57.6 (avg 56.8, +~17%) |
| Patched CUDA, `TAIL_SKIP=5`, `ub 2048` (final config) | 56.6-58.4 (avg ~57.5; pre-unlock 57.7-58.4) |
| Patched CUDA, `TAIL_SKIP=4`, 39/64K | 58.0-59.6 (avg 59.0, +~21%, rejected as too approximate) |

Run-to-run variation was about +/-1-2 tok/s. Default thinking on (same code prompt): prebuilt CUDA
42-44 tok/s, patched `TAIL_SKIP=5` ~46.5-51 tok/s (avg ~49.5). MTP draft acceptance was 89-93%.

### Prefill - 3.2K-token prompt

| Configuration | Prefill, tok/s |
|---|---:|
| Prebuilt CUDA b13563, `ub 1024` | 464.6 |
| Patched CUDA, `TAIL_SKIP=5`, `ub 1024` | 464 |
| **Patched CUDA, `TAIL_SKIP=5`, `ub 2048` (final config)** | **625.7 (locked) / 627.8 (unlocked)** |
| Patched CUDA, `TAIL_SKIP=5`, `ub 2048`, `n-cpu-moe 40`, 32K | 618.5 |

`ub 2048` vs `ub 1024` gave about +33% prefill on the 3.2K prompt. During live long requests the
server also processed ~28K-token prompts at ~570 tok/s prefill, decodes at ~44 tok/s at that depth
(not a controlled benchmark, just observed).

### gpu-unlock A/B (same card, final config, `TAIL_SKIP=5`, 39/64K/ub2048)

| Metric | Locked (no `gpu_unlock.targets=all`) | Unlocked (GA107 patch, dmesg `ss0=0x88888888 ss1=0x8`) |
|---|---:|---:|
| Decode, code thinking off | 57.7-58.4 (avg ~57.9) | 55.98 / 55.67 / 58.60 (avg ~56.8) |
| Decode, default thinking | 49.5-51 | 51.0 / 51.6 |
| Prefill 3.2K | 625.7 | 627.8 |
| MTP acceptance | 89-93% | 90.4 / 89.1 / 92.7% |

The differences are within run-to-run noise. The unlock works at the driver level and is harmless
here; greedy outputs were unchanged in our checks. Keep it if you need dense BF16/TF32 CUDA
workloads; it does not speed up this quantized GGUF workload.

### Things that did not help here (not included in the patch)

- **DFlash2** Q4_K_M drafter `n=4`: 51.8-56.5 decode (avg 53.9), accept 53% - worse than MTP-2.
- **ngram** drafters (`ngram-simple`, `ngram-map-k`, `ngram-k4v`): worse on rewrite; `ngram-cache` +
  MTP reached 64.66 tok/s on rewrite (+14.6%) but collapsed normal code to 30-39 tok/s.
- **Probabilistic draft sampling** at T=0.8: 54.3-55.2 vs 55.6-57.9; `p-min 0.3` neutral,
  `p-min 0.7` worse (53.7).
- **CUDA MoE cache**: `--moe-cache-mib 1024` alone dropped decode to 26-29 tok/s; with
  `--moe-cache-cpu-share 0.95` avg ~56.9 (noise) and cost 1 GiB VRAM. No adaptive-depth flag exists in
  b13563.
- **`TAIL_SKIP=4`**: 59.0 avg (+~21%) but skipped too many experts; rejected for quality. `=7` gave
  only ~+3% on this setup.
- **`--n-cpu-moe 40` with 32K context**: 55.4 decode / 618.5 prefill - slightly slower than 39/64K.

## Scripts

Python 3 stdlib only. Unless noted, they expect a server on `http://127.0.0.1:8080` with model alias
`qwen4`; pass `LLAMA_BASE_URL` (root URL, e.g. `http://127.0.0.1:8080`) and `LLAMA_API_KEY` to talk
to another host or a key-protected server within the environment; no key is stored in the repo.

| Script | Purpose |
|---|---|
| `scripts/run-qwen4-rtx3050.sh` | example CUDA launcher with the flags above (`HOST`, `PORT`, `LLAMA_API_KEY` supported) |
| `scripts/bench_code.py` | code generation benchmark (thinking off, reasoning_effort low, warm repeat; decode/prefill/MTP stats) |
| `scripts/bench_qwen4.py` | default-thinking + 3.2K long-prompt prefill benchmark (`[port]` arg) |
| `scripts/bench_longctx.py` | ~62K-token cold prefill, prompt-cache reuse, decode at depth; samples NVIDIA via `nvidia-smi` or AMD sysfs (`--prompt-file`, `--base-url`, `--api-key`, `--drm-card`, `--target-tokens`) |
| `scripts/bench_rewrite.py` | copy/rewrite benchmark for testing drafters (`[port]` arg) |
| `scripts/profile_load.py` | samples GPU/CPU busy, clocks, VRAM, temperature, power during prefill and decode (NVIDIA `nvidia-smi` or AMD sysfs) |
| `scripts/gguf_types.py` | tensor-type census of a GGUF shard |

## References

- Upstream llama.cpp b13563: <https://github.com/ggml-org/llama.cpp/releases/tag/b13563>
- Qwen4-35B-A3B GGUF quants: <https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF>
- Tail-skip semantics: Strata `STRATA_ROUTE_TAIL_SKIP` (<https://github.com/Niko1221/Strata>) and
  tandem.cpp `LLAMA_MOE_TAIL_SKIP` (<https://github.com/ewhacc/tandem.cpp>)
- gpu-unlock: <https://github.com/Zagitta/gpu-unlock> (issue #414 / PR #380 for GA107 desktop
  `0x2584`)
- Previous RX 580 Vulkan fork (different GPU/backend): <https://github.com/xAVK/llama.cpp-rx580>

## Disclaimer

This is an experimental, unofficial fork. The changes are provided "as is", without warranty of any
kind (see `LICENSE`). `LLAMA_MOE_TAIL_SKIP` is approximate: it deliberately skips low-ranked experts
during speculative verification and can change model outputs. Speed and stability were measured on
one machine only (see above) and may differ elsewhere. gpu-unlock is a third-party kernel/driver
modification; it can make the system unbootable if misconfigured - back up GRUB and keep a rollback
path. Nothing here is affiliated with or endorsed by ggml-org/llama.cpp, NVIDIA, Unsloth, Zagitta or
the model authors. Test quality and stability on your own hardware before relying on it.

## License

MIT License - this repository is a fork of [llama.cpp](https://github.com/ggml-org/llama.cpp)
(see `LICENSE`; Copyright (c) 2023-2026 The ggml authors). The changes in this repository are
released under the same MIT terms. The optional gpu-unlock patch is provided under the GPL-2.0
license of [Zagitta/gpu-unlock](https://github.com/Zagitta/gpu-unlock); no warranty; use at your own
risk.
