"""
Day 0 | Step 2 — Download model weights
Downloads or copies from HuggingFace cache into ./models/

How HuggingFace caching works:
  - Models are cached at ~/.cache/huggingface/hub/
  - snapshot_download() checks this cache FIRST and skips re-downloading
  - BUT it still copies files to local_dir if they aren't there yet
  - Our old check (if local_dir.exists()) was firing too early

This rewrite:
  - Checks if ./models/<name>/ has actual weight files (not just the folder)
  - If not, copies from HF cache (fast, no re-download) or downloads fresh
"""

from huggingface_hub import snapshot_download
from pathlib import Path
import os
import shutil

# ── Configuration ──────────────────────────────────────────
BASE_DIR = Path("./models")
BASE_DIR.mkdir(exist_ok=True)

MODELS = {
    "qwen_7b":       "Qwen/Qwen2.5-7B",
    "whisper_large": "openai/whisper-large-v3",
    "indic_whisper": "parthiv11/indic_whisper_nodcil",
}

WEIGHT_EXTENSIONS = {".safetensors", ".bin", ".pt", ".pth"}

IGNORE_PATTERNS = [
    "tf_model*", "*.h5",
    "flax_model*", "*.msgpack",
    "rust_model.ot",
    "*.onnx",
    "optimizer.pt",
    "pytorch_model*.bin",
]


def has_weights(directory: Path) -> bool:
    """Check if a directory actually contains model weight files > 1MB."""
    if not directory.exists():
        return False
    for f in directory.rglob("*"):
        if f.suffix in WEIGHT_EXTENSIONS and f.stat().st_size > 1_000_000:
            return True
    return False


def get_hf_cache_path(repo_id: str):
    """Find where HuggingFace cached this model locally."""
    hf_cache = Path(os.environ.get("HF_HOME", Path.home() / ".cache" / "huggingface")) / "hub"
    cache_name = "models--" + repo_id.replace("/", "--")
    cache_dir  = hf_cache / cache_name / "snapshots"

    if not cache_dir.exists():
        return None

    snapshots = sorted(cache_dir.iterdir(), key=lambda p: p.stat().st_mtime, reverse=True)
    for snap in snapshots:
        if has_weights(snap):
            return snap
    return None


# ── Download / copy ─────────────────────────────────────────
for name, repo_id in MODELS.items():
    local_dir = BASE_DIR / name

    if has_weights(local_dir):
        size = sum(f.stat().st_size for f in local_dir.rglob("*") if f.is_file())
        print(f"[SKIP] {name} already in ./models/ ({size/1e9:.1f} GB)")
        continue

    cache_path = get_hf_cache_path(repo_id)
    if cache_path:
        print(f"\n[COPY FROM CACHE] {name}")
        print(f"  Source: {cache_path}")
        print(f"  Dest:   {local_dir}")
        local_dir.mkdir(exist_ok=True)

        skip_suffixes = {".h5", ".msgpack", ".onnx"}
        skip_prefixes = {"tf_model", "flax_model", "rust_model"}

        for src_file in cache_path.rglob("*"):
            if not src_file.is_file():
                continue
            if src_file.suffix in skip_suffixes:
                continue
            if any(src_file.name.startswith(p) for p in skip_prefixes):
                continue

            dest_file = local_dir / src_file.relative_to(cache_path)
            dest_file.parent.mkdir(parents=True, exist_ok=True)
            if not dest_file.exists():
                shutil.copy2(src_file, dest_file)

        size = sum(f.stat().st_size for f in local_dir.rglob("*") if f.is_file())
        print(f"[DONE] Copied {size/1e9:.1f} GB to {local_dir}")

    else:
        print(f"\n[DOWNLOADING] {name} from HuggingFace: {repo_id}")
        local_dir.mkdir(exist_ok=True)
        snapshot_download(
            repo_id=repo_id,
            local_dir=str(local_dir),
            local_dir_use_symlinks=False,
            ignore_patterns=IGNORE_PATTERNS,
        )
        size = sum(f.stat().st_size for f in local_dir.rglob("*") if f.is_file())
        print(f"[DONE] Downloaded {size/1e9:.1f} GB to {local_dir}")


# ── Summary ─────────────────────────────────────────────────
print("\n==> All models ready. Directory structure:")
total = 0
for p in sorted(BASE_DIR.iterdir()):
    if p.is_dir():
        size = sum(f.stat().st_size for f in p.rglob("*") if f.is_file())
        total += size
        status = "OK" if has_weights(p) else "EMPTY"
        print(f"  [{status}]  {p.name}/  ({size/1e9:.1f} GB)")
print(f"\n  Total: {total/1e9:.1f} GB")