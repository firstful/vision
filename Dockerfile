# vision.ffilt.us API service — implements SPEC-VISION-API.md contract v2.
# Nonroot (65532), read-only rootfs, no shell tools needed at runtime.
FROM python:3.12-slim

WORKDIR /app

COPY service/requirements.txt service/requirements.txt
RUN pip install --no-cache-dir -r service/requirements.txt

COPY service/ service/
COPY reference/ reference/

ENV PORT=8080 \
    VISION_WORKER_BASE=http://vision-worker:8080 \
    VISION_MODEL=moondream2 \
    VISION_TIMEOUT=60 \
    VISION_MAX_EDGE=1024

RUN useradd -r -u 65532 -s /usr/sbin/nologin vision && \
    chown -R vision:vision /app
USER vision

EXPOSE 8080
CMD ["uvicorn", "service.app:app", "--host", "0.0.0.0", "--port", "8080"]
