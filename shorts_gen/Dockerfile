# GPU-accelerated build for local RTX / NVIDIA Container Toolkit deployment
FROM nvidia/cuda:12.8.0-cudnn-runtime-ubuntu22.04

ENV DEBIAN_FRONTEND=noninteractive \
    PYTHONUNBUFFERED=1 \
    GRADIO_ANALYTICS_ENABLED=False \
    PROFILE=gpu_local \
    MOUNT_UI=1 \
    PORT=7860

RUN apt-get update && apt-get install -y --no-install-recommends \
    python3.11 \
    python3.11-venv \
    python3-pip \
    ffmpeg \
    libgl1 \
    libglib2.0-0 \
    curl \
    && rm -rf /var/lib/apt/lists/*

RUN ln -sf /usr/bin/python3.11 /usr/bin/python && \
    python -m pip install --no-cache-dir --upgrade pip

WORKDIR /app

COPY shorts_gen/requirements.txt /app/shorts_gen/requirements.txt
RUN python -m pip install --no-cache-dir torch --index-url https://download.pytorch.org/whl/cu128 && \
    python -m pip install --no-cache-dir -r /app/shorts_gen/requirements.txt

COPY shorts_gen /app/shorts_gen
RUN mkdir -p /app/jobs

EXPOSE 7860

CMD ["uvicorn", "shorts_gen.app.api:app", "--host", "0.0.0.0", "--port", "7860"]
