#!/usr/bin/env bash
# Rolling update demo: ship model v2 while requests keep flowing, then roll back.
# Run from the repository root after `make cluster deploy`.
set -euo pipefail

URL="http://localhost:8080/api/predict?text=great%20food"
LOG="$(mktemp)"

echo "== 1. Start a request loop in the background (5 requests per second)"
( while true; do
    curl -s -m 2 "$URL" | grep -o '"version":"v[0-9]*"' | tail -1 >>"$LOG" || echo FAILED >>"$LOG"
    sleep 0.2
  done ) &
LOOP=$!
trap 'kill $LOOP 2>/dev/null || true' EXIT   # the loop may already be stopped
sleep 3

echo "== 2. Build model v2, load it into the cluster, point the Deployment at it"
docker build -q -f apps/model/Dockerfile --build-arg APP_VERSION=v2 -t sentiment-model:v2 .
kind load docker-image sentiment-model:v2 --name yelp
kubectl set image deployment/model model=sentiment-model:v2
kubectl rollout status deployment/model --timeout=120s
kubectl get pods -l app=model -o wide
sleep 3

echo "== 3. Roll back to the previous version"
kubectl rollout history deployment/model
kubectl rollout undo deployment/model
kubectl rollout status deployment/model --timeout=120s
sleep 3
kill $LOOP

echo "== 4. Who answered during the whole exercise (FAILED must be absent)"
sort "$LOG" | uniq -c

# The demo passes only if no request failed during the update and the rollback.
if grep -q FAILED "$LOG"; then echo "Some requests failed."; exit 1; fi
echo "No request failed."
