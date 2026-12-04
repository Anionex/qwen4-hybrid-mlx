"""Fetch the pinned donor shards and produce the Qwen4 mixed-precision MLX checkpoint."""
from pathlib import Path
import subprocess
import sys

if __name__ == "__main__":
    root = Path(__file__).resolve().parent
    for script in ("metadata.py", "headers.py", "download.py", "assemble.py", "sidecars.py", "verify_files.py"):
        subprocess.run([sys.executable, root / script], check=True)
