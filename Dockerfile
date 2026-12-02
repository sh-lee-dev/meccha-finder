# meccha finder - Cloud Run 배포용 이미지
FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    YOLO_CONFIG_DIR=/tmp/Ultralytics

# OpenCV가 쓰는 시스템 라이브러리
RUN apt-get update \
 && apt-get install -y --no-install-recommends libgl1 libglib2.0-0 \
 && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# GPU 없는 서버라 CPU 전용 PyTorch 먼저 설치 (이미지 크기를 크게 줄임)
RUN pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu

COPY requirements.txt .
RUN pip install -r requirements.txt

# 서버에 필요한 것만 복사
COPY src ./src
COPY frontend ./frontend
COPY schemas ./schemas
COPY best.pt ./best.pt

# Cloud Run이 PORT 환경변수로 포트를 알려줌 (기본 8080)
CMD ["sh", "-c", "python -m uvicorn src.api.main:app --host 0.0.0.0 --port ${PORT:-8080}"]
