#!/usr/bin/env bash
set -euo pipefail
# Installed beside models/ and prebuilt/ by the Jetson deployment.
cd -- "$(dirname -- "$0")"
server="$PWD/prebuilt/llama-b11954"
runtime="$PWD/prebuilt/cudart-llama-b11954-bin-ubuntu-cuda-13.4-arm64"
export LD_LIBRARY_PATH="$server:$runtime"

exec "$server/llama-server" \
    --models-preset ./vision-models.ini --models-max 1 \
    --host 127.0.0.1 --port 8080 --metrics -lv 4
