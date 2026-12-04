#!/bin/sh
set -eu
root=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)
draft=${1:?"supply the local RadixArk DFlash2 directory"}
draft=$(cd "$draft" && pwd)
export SPLASH_DATA_DIR=${SPLASH_DATA_DIR:-"$root/splash-data"}
export SPLASH_QWEN4_SHADER_DIR="$root/decode-profile/strata-mapped/shaders"
python "$root/tokenizer_view.py"
cd "$root/splash-subset"
bundle=$(python -m install.local "$root/cache/splash-weights" --draft-model "$draft" --language-only --models "$SPLASH_DATA_DIR/models")
exec python -m server.server "$bundle" --model local/Qwen4-35B-A3B-Hybrid-MLX \
  --host 127.0.0.1 --port "${PORT:-8000}" --binary "$PWD/build/splash-strata-served-qsa" \
  --max-memory "${SPLASH_MEMORY:-24G}" --max-context "${SPLASH_CONTEXT:-40K}" \
  --expert-memory off --idle-release off --ple-memory 96M --max-concurrent-requests 1 \
  --verify-rows auto --no-webui --disable-ane --max-cache-disk 0 --max-cache-disk-writes 0
