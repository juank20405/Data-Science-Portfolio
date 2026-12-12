# The container image of the scoring service. This file is shown in the notebook and was NOT built:
# building it needs a base image from a registry, and this project downloads nothing.
FROM python:3.13-slim

WORKDIR /app
COPY ml/p12_mlops/requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt fastapi==0.115.6

# the code: the service, the feature definitions of ML-01 it reuses, and the shared kit
COPY ml/mlkit ml/mlkit
COPY ml/p01_retention ml/p01_retention
COPY ml/p12_mlops ml/p12_mlops

ENV PYTHONPATH=/app/ml \
    MODEL_REGISTRY=/models \
    PYTHONUNBUFFERED=1

# do not run as root; the model registry is mounted read-only at /models
RUN useradd --create-home service
USER service

EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=3s CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/health')"
# uvicorn listens on 8000 unless told otherwise
CMD ["uvicorn", "p12_mlops.deploy.app_fastapi:app", "--host", "0.0.0.0", "--workers", "2"]
