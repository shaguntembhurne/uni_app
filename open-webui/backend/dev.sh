#!/usr/bin/env bash

export CORS_ALLOW_ORIGIN="http://localhost:5173;http://localhost:8080"

# OpenTelemetry — MLflow integration
export ENABLE_OTEL=true
export ENABLE_OTEL_TRACES=true
export ENABLE_OTEL_METRICS=false
export ENABLE_OTEL_LOGS=false

export OTEL_SERVICE_NAME=open-webui
export OTEL_OTLP_SPAN_EXPORTER=http
export OTEL_EXPORTER_OTLP_ENDPOINT="http://127.0.0.1:5000/v1/traces"
export OTEL_EXPORTER_OTLP_HEADERS="x-mlflow-experiment-id=1"

PORT="${PORT:-8080}"

uvicorn open_webui.main:app \
    --port $PORT \
    --host 0.0.0.0 \
    --forwarded-allow-ips "${FORWARDED_ALLOW_IPS:-*}" \
    --ws-per-message-deflate "${UVICORN_WS_PER_MESSAGE_DEFLATE:-true}" \
    --reload