#!/usr/bin/env bash
# Example launcher for Qwen4-35B-A3B UD-Q4_K_XL on one RTX 3050 6 GB (CUDA) + CPU experts.
# Increase N_CPU_MOE if the model does not fit in 6 GB VRAM on your system.
set -euo pipefail

LLAMA_DIR="${LLAMA_DIR:-$HOME/llama.cpp-rtx3050/build-cuda/bin}"
MODEL_DIR="${MODEL_DIR:-$HOME/models/Qwen4-35B-A3B/UD-Q4_K_XL}"
MODEL="$MODEL_DIR/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf"
THREADS="${THREADS:-8}"          # physical P-cores only on a hybrid CPU (keep -tb == -t)
export LLAMA_MOE_TAIL_SKIP="${LLAMA_MOE_TAIL_SKIP:-5}"
export LD_LIBRARY_PATH="$LLAMA_DIR:${LD_LIBRARY_PATH:-}"

# Optional extra args: QWEN4_EXTRA_ARGS="--metrics --host 0.0.0.0"
# API key: pass LLAMA_API_KEY in the environment (the server reads it directly).
read -r -a EXTRA <<< "${QWEN4_EXTRA_ARGS:-}"

exec "$LLAMA_DIR/llama-server" \
  -m "$MODEL" \
  -ngl 999 \
  --n-cpu-moe "${N_CPU_MOE:-39}" \
  -ot "per_layer_token_embd.weight=CPU" \
  --load-mode none \
  -fa on -ctk q8_0 -ctv q8_0 \
  -c "${CTX:-65536}" -np 1 \
  -b "${BATCH:-2048}" -ub "${UBATCH:-2048}" \
  -t "$THREADS" -tb "$THREADS" \
  --spec-type draft-mtp --spec-draft-n-max "${DRAFT_N:-2}" --spec-draft-ngl all \
  --spec-draft-n-ubatch 128 -ctkd q8_0 -ctvd q8_0 \
  --host "${HOST:-127.0.0.1}" --port "${PORT:-8080}" \
  --alias qwen4 --jinja \
  "${EXTRA[@]}" "$@"
