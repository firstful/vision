# Florence-2 detect worker — real bounding-box object detection for vision.ffilt.us.
#
# Moondream2 (llama.cpp) cannot free-form detect (prose, no coordinates — verified
# live 2026-08-10). This worker serves Florence-2-base-ft <OD> on CPU: open-vocabulary
# object detection (arbitrary object names), no GPU needed, ~2-4s per call on the
# AVX node (reed-a320ms2h).
#
# The model is BAKED into the image (snapshot_download at build time, ~1GB):
# no first-boot download, no hostPath, nonroot 65532, read-only rootfs.

FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    HF_HUB_DISABLE_TELEMETRY=1 \
    FLORENCE_MODEL_DIR=/opt/florence2

ARG MODEL_ID=microsoft/Florence-2-base-ft
ARG HF_HUB_ENABLE_HF_TRANSFER=0

# torch CPU wheel from the pytorch index; everything else from PyPI.
COPY detect-worker/requirements.txt /tmp/requirements.txt
RUN pip install --no-cache-dir -r /tmp/requirements.txt

# Bake the model weights (idempotent at build; layer-cached by digest).
RUN python -c "\
from huggingface_hub import snapshot_download; \
snapshot_download('${MODEL_ID}', local_dir='/opt/florence2')" \
    && du -sh /opt/florence2

COPY detect-worker/app.py /app/app.py

WORKDIR /app
USER 65532:65532

EXPOSE 8080
CMD ["uvicorn", "app:app", "--host", "0.0.0.0", "--port", "8080"]
