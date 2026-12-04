FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    HOST=0.0.0.0 \
    PORT=7860

RUN apt-get update && apt-get install -y --no-install-recommends \
    libglib2.0-0 \
    libgomp1 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

COPY requirements-deploy.txt .
RUN pip install --no-cache-dir -r requirements-deploy.txt

COPY configs/ configs/
COPY local-data/ local-data/
COPY evaluation/ evaluation/
COPY src/ src/
COPY frontend/ frontend/
COPY models/classifier.tflite models/detector.tflite models/detector_anchors.npy \
     models/classifier_metadata.json models/detector_metadata.json models/
COPY models/epillid/ models/epillid/

EXPOSE 7860

CMD ["sh", "-c", "uvicorn src.api.server:app --host 0.0.0.0 --port ${PORT:-7860}"]
