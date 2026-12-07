#!/usr/bin/env bash
# Runs ON THE SERVER. Switches the app to a new image and rolls back if it does not start.
#
# Usage:  bash deploy/deploy.sh <full image name with tag>
# Example: bash deploy/deploy.sh 396415925015.dkr.ecr.eu-north-1.amazonaws.com/voxtrace:a661d60
#
# GitHub Actions calls this through AWS SSM after the image is pushed to ECR. You can also
# run it by hand. Running it twice with the same image is safe.
#
# It never prints application logs, because the GitHub Actions log of a public repository
# is public. Read the logs on the server with: sudo docker compose -f docker-compose.yml logs app

set -euo pipefail

IMAGE="${1:?Usage: deploy.sh <full image name with tag>}"
POLL_SECONDS="${POLL_SECONDS:-5}"   # seconds between health checks
POLL_TRIES="${POLL_TRIES:-60}"      # 60 x 5 s = 5 minutes

cd "$(dirname "$0")/.."             # the repo root, where docker-compose.yml and .env live

# -f docker-compose.yml skips docker-compose.override.yml, which is only for building on a PC.
COMPOSE=(docker compose -f docker-compose.yml)

REGISTRY="${IMAGE%%/*}"                    # 396415925015.dkr.ecr.eu-north-1.amazonaws.com
REGION="$(cut -d. -f4 <<<"$REGISTRY")"     # eu-north-1

# The image the server runs now. Empty if .env has no APP_IMAGE line yet.
PREVIOUS="$(grep '^APP_IMAGE=' .env | head -n1 | cut -d= -f2- | tr -d '\r' || true)"

# Change only the APP_IMAGE line of .env. The secrets in the same file are not touched.
set_image() {
  if grep -q '^APP_IMAGE=' .env; then
    sed -i "s|^APP_IMAGE=.*|APP_IMAGE=$1|" .env
  else
    printf '\nAPP_IMAGE=%s\n' "$1" >> .env
  fi
}

# Wait until the app container reports "healthy". Returns 1 if it turns unhealthy or times out.
wait_healthy() {
  local cid status
  for ((i = 1; i <= POLL_TRIES; i++)); do
    cid="$("${COMPOSE[@]}" ps -q app || true)"
    if [ -n "$cid" ]; then
      status="$(docker inspect --format '{{if .State.Health}}{{.State.Health.Status}}{{else}}none{{end}}' "$cid" || echo unknown)"
      echo "  health check $i: $status"
      if [ "$status" = "healthy" ]; then return 0; fi
      if [ "$status" = "unhealthy" ]; then return 1; fi
    fi
    sleep "$POLL_SECONDS"
  done
  return 1
}

echo "Deploying:  $IMAGE"
echo "Previous:   ${PREVIOUS:-none}"

# 1. Log in to ECR with the server's IAM role and download the new image.
#    Nothing in .env or in the running app changes if this fails.
aws ecr get-login-password --region "$REGION" \
  | docker login --username AWS --password-stdin "$REGISTRY" > /dev/null
APP_IMAGE="$IMAGE" "${COMPOSE[@]}" pull app

# 2. Remember the new image in .env (so a reboot or a later "up" keeps it) and restart the app.
set_image "$IMAGE"

# 3. Success, or roll back. A failed "up" counts as a failed deploy too.
if "${COMPOSE[@]}" up -d && wait_healthy; then
  echo "The new version is healthy."
  "${COMPOSE[@]}" exec -T caddy caddy reload --config /etc/caddy/Caddyfile \
    || echo "Warning: Caddy reload failed. Reload it by hand."
  if [ -n "$PREVIOUS" ] && [ "$PREVIOUS" != "$IMAGE" ]; then
    docker image rm "$PREVIOUS" > /dev/null 2>&1 || true   # free disk space
  fi
  docker image prune -f > /dev/null
  df -h / | tail -n 1
  exit 0
fi

echo "The new version did NOT become healthy."
if [ -n "$PREVIOUS" ] && [ "$PREVIOUS" != "$IMAGE" ]; then
  echo "Rolling back to $PREVIOUS"
  set_image "$PREVIOUS"
  "${COMPOSE[@]}" up -d
  if wait_healthy; then
    echo "Rollback worked. The old version is running again."
  else
    echo "Rollback is NOT healthy either. Check the server."
  fi
fi
exit 1