# Build from the repository root:  docker build -f apps/web/Dockerfile -t sentiment-web:v1 .
FROM python:3.12-slim

WORKDIR /app
COPY apps/web/requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY apps/web/main.py .

ARG APP_VERSION=v1
ENV APP_VERSION=${APP_VERSION}

RUN useradd --create-home appuser
USER appuser

EXPOSE 8000
CMD ["uvicorn", "main:app", "--host", "0.0.0.0", "--port", "8000"]
