# Moondream2 vision worker — llama.cpp llama-server (Vulkan) for vision.ffilt.us.
#
# Uses the OFFICIAL prebuilt Vulkan release tar (no 30-40min source build in
# CI). Base = ubuntu:24.04 to match the tar's glibc. RADV Vulkan ICD comes
# from mesa-vulkan-drivers (auto-discovered — do NOT pin VK_ICD_FILENAMES).
#
# Models are NOT baked in: entrypoint downloads the GGUFs into the mounted
# model volume on first start and quantizes the text model to Q4_K_M
# (default per docs/WORKER-MOONDREAM-LLAMACPP.md §6).

FROM ubuntu:24.04

ARG LLAMACPP_TAG=b10344

RUN apt-get update && apt-get install -y --no-install-recommends \
        curl \
        ca-certificates \
        libgomp1 \
        mesa-vulkan-drivers \
        vulkan-tools \
    && rm -rf /var/lib/apt/lists/*

# Prebuilt Vulkan binaries (llama-server + llama-quantize + .so siblings).
RUN set -eux; \
    curl -fsSL -o /tmp/llama.tar.gz \
        "https://github.com/ggml-org/llama.cpp/releases/download/${LLAMACPP_TAG}/llama-${LLAMACPP_TAG}-bin-ubuntu-vulkan-x64.tar.gz"; \
    mkdir -p /opt/llama; \
    tar -xzf /tmp/llama.tar.gz -C /opt/llama --strip-components=1; \
    rm /tmp/llama.tar.gz; \
    find /opt/llama -maxdepth 2 -name 'llama-server' -o -name 'llama-quantize' | sort

# Model volume (hostPath on the GPU node — local disk, NOT NFS: the
# llama-vulkan lesson, models on NFS stall with nfs_file_read D-states).
#
# --chat-template-file is REQUIRED: the official moondream2-gguf carries NO
# tokenizer.chat_template metadata, so llama-server falls back to a default
# (llama3/ChatML) that lacks the <image> placeholder -> image embeddings are
# misplaced -> the model EOSes on the first token (observed live 2026-08-10,
# empty describe/kind/query output). The CORRECT format is the one the GGUF
# repo ships in moondream2.preset.json — `<image>\n\nQuestion: X\n\nAnswer:`
# (ChatML-style <|user|> wrappers are NOT in this vocab -> also EOS; verified
# empirically: preset format generates, ChatML doesn't). Template lives in
# worker/chat-template.txt.
ENV MODELS_DIR=/opt/models \
    LD_LIBRARY_PATH=/opt/llama \
    LLAMA_ARGS="--host 0.0.0.0 --port 8080 --ctx-size 4096 -ngl 99 --alias moondream2 --temp 0.1 --chat-template-file /opt/chat-template.txt"

COPY worker/entrypoint.sh /entrypoint.sh
COPY worker/chat-template.txt /opt/chat-template.txt
RUN chmod +x /entrypoint.sh

EXPOSE 8080
ENTRYPOINT ["/entrypoint.sh"]
