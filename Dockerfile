# Multi-variant adaptive CPU inference container for TerrainVision
# Build lightweight ONNX-only edge image (default):
#   docker build --build-arg RUNTIME_VARIANT=edge -t terrainvision-edge:onnx .
# Build full PyTorch + ONNX image:
#   docker build --build-arg RUNTIME_VARIANT=full -t terrainvision-edge:full .

ARG PYTHON_VERSION=3.12-slim
FROM python:${PYTHON_VERSION}

ARG RUNTIME_VARIANT=edge
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    RUNTIME_BACKEND=auto

WORKDIR /app/backend

COPY backend/requirements-edge.txt ./requirements-edge.txt
COPY backend/requirements.txt ./requirements.txt

RUN if [ "$RUNTIME_VARIANT" = "edge" ]; then \
      pip install --no-cache-dir fastapi uvicorn python-multipart psutil py-cpuinfo Pillow numpy; \
    else \
      pip install --no-cache-dir -r requirements.txt && \
      pip install --no-cache-dir -r requirements-edge.txt; \
    fi

RUN if [ "$RUNTIME_VARIANT" = "edge" ]; then \
      pip install --no-cache-dir onnxruntime; \
    fi

RUN if [ "$RUNTIME_VARIANT" = "edge" ]; then \
      pip install --no-cache-dir opencv-python-headless; \
    fi

# Optional browser-playable H.264 transcoding (disabled by default to keep edge image minimal)
ARG INSTALL_FFMPEG=false
RUN if [ "$INSTALL_FFMPEG" = "true" ]; then \
      apt-get update && apt-get install -y --no-install-recommends ffmpeg && rm -rf /var/lib/apt/lists/*; \
    fi

COPY backend/main.py ./main.py
COPY backend/model.py ./model.py
COPY backend/weights ./weights

RUN mkdir -p /app/backend/outputs && chmod 777 /app/backend/outputs

ENV PORT=8000
EXPOSE 8000 7860

HEALTHCHECK --interval=30s --timeout=5s --start-period=20s --retries=3 \
  CMD python -c "import os, urllib.request; p=os.environ.get('PORT','8000'); urllib.request.urlopen(f'http://127.0.0.1:{p}/health').read()"

CMD ["sh", "-c", "uvicorn main:app --host 0.0.0.0 --port ${PORT:-8000}"]
