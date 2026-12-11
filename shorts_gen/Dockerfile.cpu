# CPU-fast build for Hugging Face Spaces (port 7860, no CUDA)
FROM python:3.11-slim

ENV DEBIAN_FRONTEND=noninteractive \
    PYTHONUNBUFFERED=1 \
    GRADIO_ANALYTICS_ENABLED=False \
    PROFILE=cpu_fast \
    DEVICE=cpu \
    ENCODER=libx264 \
    PRESET=veryfast \
    SHORT_EDGE=720 \
    MOUNT_UI=1 \
    PORT=7860

RUN apt-get update && apt-get install -y --no-install-recommends \
    ffmpeg \
    fontconfig \
    fonts-liberation \
    fonts-dejavu-core \
    libglib2.0-0 \
    libgl1 \
    nodejs \
    curl \
    && fc-cache -f \
    && rm -rf /var/lib/apt/lists/*

RUN useradd -m -u 1000 user
WORKDIR /app

COPY shorts_gen/requirements.txt /app/shorts_gen/requirements.txt
RUN python -m pip install --no-cache-dir --upgrade pip && \
    python -m pip install --no-cache-dir torch --index-url https://download.pytorch.org/whl/cpu && \
    python -m pip install --no-cache-dir -r /app/shorts_gen/requirements.txt

COPY --chown=user:user shorts_gen /app/shorts_gen
RUN mkdir -p /app/jobs && chown -R user:user /app/jobs

USER user
EXPOSE 7860

CMD ["sh", "-c", "uvicorn shorts_gen.app.api:app --host 0.0.0.0 --port ${PORT:-7860} --proxy-headers --forwarded-allow-ips=*"]
