FROM python:3.11-slim

ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PYTHONPATH=/app/src \
    MODEL_PATH=/models/model.joblib \
    ALERT_LOG_PATH=/data/alerts.jsonl

WORKDIR /app
RUN useradd --create-home --uid 1000 app

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY src ./src
# Created and chowned before the volumes are mounted so named volumes inherit the permissions.
RUN mkdir -p /models /data && chown app:app /models /data
USER app

EXPOSE 8000
CMD ["uvicorn", "pm.service:app", "--host", "0.0.0.0", "--port", "8000"]
