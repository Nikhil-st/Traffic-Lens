# TrafficLens API image: ONNX Runtime CPU, no PyTorch (~400 MB).
# For NVIDIA GPUs, swap onnxruntime for onnxruntime-gpu on a CUDA base image; the code picks the GPU up itself.
FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1
RUN apt-get update \
 && apt-get install -y --no-install-recommends ffmpeg libglib2.0-0 \
 && rm -rf /var/lib/apt/lists/*

WORKDIR /app
COPY pyproject.toml README.md ./
COPY trafficlens ./trafficlens
RUN pip install ".[api]"

COPY configs ./configs
COPY models ./models
COPY demo ./demo
COPY samples/person-bicycle-car-detection.mp4 ./samples/
RUN useradd --create-home --uid 10001 app && mkdir -p /app/data && chown -R app /app/data
USER app

ENV TRAFFICLENS_CONFIG_DIR=/app/configs TRAFFICLENS_DATA_DIR=/app/data/jobs TRAFFICLENS_DEMO_DIR=/app/demo \
    TRAFFICLENS_SAMPLE_VIDEO=/app/samples/person-bicycle-car-detection.mp4
EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=3s CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/health')"
# PORT is set by most PaaS hosts (Render, Railway, Cloud Run); 8000 otherwise
CMD ["sh", "-c", "trafficlens serve --host 0.0.0.0 --port ${PORT:-8000}"]
