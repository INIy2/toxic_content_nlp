FROM python:3.12-slim
WORKDIR /app
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false
RUN pip install --no-cache-dir faster-whisper onnxruntime fastapi uvicorn python-multipart aiogram python-dotenv
COPY src/ src/
COPY deploy/cpu.py deploy/cpu.py
USER 10001
