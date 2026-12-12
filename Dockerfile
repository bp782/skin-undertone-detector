FROM python:3.11-slim
RUN apt-get update && apt-get install -y --no-install-recommends libgl1 libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*
WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY app ./app
RUN useradd -m -u 1000 appuser && mkdir -p /data && chown appuser /data
USER appuser
ENV PORT=7860 DATA_DIR=/data
EXPOSE 7860
CMD uvicorn app.main:app --host 0.0.0.0 --port ${PORT} --workers 2
