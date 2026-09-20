# Podmetrix — headless web UI + analysis pipeline.
#
# App only: no model weights, no CUDA. Point it at any OpenAI-compatible
# vision endpoint (vLLM, llama.cpp, Ollama) with OPENAI_BASE_URL.
#
# ffmpeg/ffprobe are hard dependencies of the analyzer (keyframe sampling,
# RMS extraction, duration probing, reel assembly). Debian's shared ffmpeg is
# used deliberately — do not vendor a static build, the LGPL terms differ.
FROM python:3.12-slim

ENV PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    HF_HOME=/cache/huggingface

RUN apt-get update \
    && apt-get install -y --no-install-recommends ffmpeg curl \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

COPY requirements.txt ./
RUN pip install -r requirements.txt

COPY pyproject.toml ./
COPY podmetrix/ ./podmetrix/
RUN pip install --no-deps -e .

RUN useradd -u 1000 -m app \
    && mkdir -p /cache/huggingface /media \
    && chown -R app:app /cache /media
USER app

EXPOSE 8765
HEALTHCHECK --interval=30s --timeout=5s --start-period=10s \
    CMD curl -fsS http://127.0.0.1:8765/ || exit 1

CMD ["podmetrix-serve", "--host", "0.0.0.0", "--port", "8765"]
