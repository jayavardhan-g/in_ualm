"""
Day 0 | Step 2 — Download model weights (clean version)

BEFORE RUNNING THIS SCRIPT, clean up old downloads:

    rm -rf ./models/
    rm -rf ~/.cache/huggingface/hub/models--parthiv11*
    rm -rf ~/.cache/huggingface/hub/models--openai--whisper*
    rm -rf ~/.cache/huggingface/hub/models--Qwen--Qwen2.5-7B*

Then run:
    python step2_download_models.py
"""

import subprocess
import sys
from pathlib import Path

BASE_DIR = Path("./models")
BASE_DIR.mkdir(exist_ok=True)

MODELS = [
    ("qwen_7b",       "Qwen/Qwen2.5-7B"),
    ("whisper_large", "openai/whisper-large-v3"),
    ("indic_whisper", "parthiv11/indic_whisper_nodcil"),
]

IGNORE = ["*.h5", "*.msgpack", "*.onnx", "tf_model*", "flax_model*",
          "rust_model.ot", "optimizer.pt", "pytorch_model*.bin"]

for name, repo_id in MODELS:
    dest = BASE_DIR / name
    print(f"\n{'='*60}")
    print(f"Downloading: {name}  ({repo_id})")
    print(f"Destination: {dest}")
    print(f"{'='*60}")

    cmd = [
        sys.executable, "-m", "huggingface_hub.commands.huggingface_cli",
        "download", repo_id,
        "--local-dir", str(dest),
    ]
    for pat in IGNORE:
        cmd += ["--exclude", pat]

    result = subprocess.run(cmd)
    if result.returncode != 0:
        print(f"[ERROR] Failed to download {name}")
        continue

    # Verify
    size = sum(f.stat().st_size for f in dest.rglob("*") if f.is_file())
    print(f"[DONE] {name}: {size/1e9:.1f} GB")

print(f"\n{'='*60}")
print("Summary:")
print(f"{'='*60}")
total = 0
for name, _ in MODELS:
    d = BASE_DIR / name
    if d.exists():
        size = sum(f.stat().st_size for f in d.rglob("*") if f.is_file())
        total += size
        print(f"  {name}/  {size/1e9:.1f} GB")
    else:
        print(f"  {name}/  MISSING")
print(f"  Total: {total/1e9:.1f} GB")