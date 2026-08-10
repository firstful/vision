#!/bin/bash
# Moondream2 worker entrypoint — ensure GGUFs present, then run llama-server.
#
# Idempotent: downloads F16 text + mmproj once, quantizes text to Q4_K_M once,
# then execs llama-server with OpenAI-compatible API on :8080.
set -euo pipefail

MODELS_DIR="${MODELS_DIR:-/opt/models}"
HF="https://huggingface.co/moondream/moondream2-gguf/resolve/main"
TEXT_F16="$MODELS_DIR/moondream2-text-model-f16.gguf"
MMPROJ_F16="$MODELS_DIR/moondream2-mmproj-f16.gguf"
TEXT_Q4="$MODELS_DIR/moondream2-text-model-Q4_K_M.gguf"

mkdir -p "$MODELS_DIR"

fetch() { # fetch <url> <dest>
    local url="$1" dest="$2"
    if [ ! -s "$dest" ]; then
        echo "[vision-worker] downloading $(basename "$dest") ..."
        curl -fL --retry 3 --retry-delay 5 -o "$dest.part" "$url"
        mv "$dest.part" "$dest"
    fi
}

LLAMA_SERVER="$(find /opt/llama -maxdepth 1 -name llama-server | head -1)"
LLAMA_QUANTIZE="$(find /opt/llama -maxdepth 1 -name llama-quantize | head -1)"
if [ -z "$LLAMA_SERVER" ]; then
    echo "[vision-worker] FATAL: llama-server not found under /opt/llama" >&2
    exit 1
fi
echo "[vision-worker] using $LLAMA_SERVER"

fetch "$HF/moondream2-text-model-f16.gguf" "$TEXT_F16"
fetch "$HF/moondream2-mmproj-f16.gguf" "$MMPROJ_F16"

if [ ! -s "$TEXT_Q4" ]; then
    if [ -z "$LLAMA_QUANTIZE" ]; then
        echo "[vision-worker] FATAL: llama-quantize not found; cannot build Q4_K_M" >&2
        exit 1
    fi
    echo "[vision-worker] quantizing text model to Q4_K_M (one-time) ..."
    "$LLAMA_QUANTIZE" "$TEXT_F16" "$TEXT_Q4" Q4_K_M
fi

echo "[vision-worker] models ready; starting llama-server"
# shellcheck disable=SC2086
exec "$LLAMA_SERVER" \
    --model "$TEXT_Q4" \
    --mmproj "$MMPROJ_F16" \
    $LLAMA_ARGS
