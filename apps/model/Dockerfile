# Build from the repository root:  docker build -f apps/model/Dockerfile -t sentiment-model:v1 .
FROM python:3.12-slim

WORKDIR /app
COPY apps/model/requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY apps/model/main.py .
# The trained model is baked into the image: one image = one model version,
# so a rollback of the image is also a rollback of the model.
COPY models/sentiment.joblib /app/sentiment.joblib

ARG APP_VERSION=v1
ENV APP_VERSION=${APP_VERSION}

# Do not run as root inside the container.
RUN useradd --create-home appuser
USER appuser

EXPOSE 8000
CMD ["uvicorn", "main:app", "--host", "0.0.0.0", "--port", "8000"]
