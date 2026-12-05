#!/bin/sh
set -eu
root=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)
draft=${1:?"supply the local RadixArk DFlash2 directory"}
draft=$(cd "$draft" && pwd)
export SPLASH_DATA_DIR=${SPLASH_DATA_DIR:-"$root/splash-data"}
export SPLASH_QWEN4_SHADER_DIR="$root/decode-profile/strata-mapped/shaders"
# 57,329 tokens fit alongside the resident table on the tested 48 GiB M5 Pro.
case "${QWEN4_ENGRAM_RESIDENT:-0}" in
  0) ple_memory=2G; default_context=128K ;;
  1) ple_memory=off; default_context=57329 ;;
  *) echo "QWEN4_ENGRAM_RESIDENT must be 0 or 1" >&2; exit 2 ;;
esac
kv_format=${QWEN4_KV_FORMAT:-int8}
case "$kv_format" in
  int8|nvfp4|bf16) ;;
  *) echo "QWEN4_KV_FORMAT must be int8, nvfp4 or bf16" >&2; exit 2 ;;
esac
view=$(python "$root/tokenizer_view.py")
cd "$root/splash-subset"
binary="$PWD/build/splash-strata-served-qsa"
bundle=$(python - "$view" "$draft" "$binary" <<'PY'
from contextlib import redirect_stdout
from pathlib import Path
import sys

from install import local, paths

# Validate both towers with the same engine that will serve them.
paths.BINARY = Path(sys.argv[3])
with redirect_stdout(sys.stderr):
    try:
        bundle = local.prepare_local_model(sys.argv[1], sys.argv[2])
    except local.ModelError as error:
        sys.exit(str(error))
print(bundle)
PY
)
exec python -m server.server "$bundle" --model local/Qwen4-35B-A3B-Hybrid-MLX \
  --host 127.0.0.1 --port "${PORT:-8000}" --binary "$binary" \
  --max-memory "${SPLASH_MEMORY:-auto}" --max-context "${SPLASH_CONTEXT:-$default_context}" --max-image-pixels 1048576 \
  --kv-format "$kv_format" --expert-memory off --idle-release off --ple-memory "$ple_memory" --max-concurrent-requests 1 \
  --verify-rows auto --no-webui --disable-ane --max-cache-disk 0 --max-cache-disk-writes 0
