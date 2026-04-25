"""
Day 0 | Step 2 — Download model weights
Uses huggingface_hub to download models directly into ./models/
Avoids symlink issues in newer huggingface_hub versions by
copying files explicitly from cache after download.
"""

from huggingface_hub import snapshot_download, hf_hub_download
from pathlib import Path
import os, shutil

# ── Configuration ──────────────────────────────────────────
BASE_DIR = Path("./models")
BASE_DIR.mkdir(exist_ok=True)

MODELS = {
    "qwen_7b":       "Qwen/Qwen2.5-7B",
    "whisper_large": "openai/whisper-large-v3",
    "indic_whisper": "parthiv11/indic_whisper_nodcil",
}

IGNORE_PATTERNS = [
    "tf_model*", "*.h5",
    "flax_model*", "*.msgpack",
    "rust_model.ot",
    "*.onnx",
    "optimizer.pt",
    "pytorch_model*.bin",
]

WEIGHT_EXTENSIONS = {".safetensors", ".bin", ".pt", ".pth"}


def has_real_weights(directory: Path) -> bool:
    """Check directory has actual weight files (not symlinks) > 1MB."""
    if not directory.exists():
        return False
    for f in directory.rglob("*"):
        if f.suffix in WEIGHT_EXTENSIONS:
            # Must be a real file, not a broken/dangling symlink
            if f.is_file() and not f.is_symlink() and f.stat().st_size > 1_000_000:
                return True
    return False


def copy_real_files(src: Path, dst: Path):
    """
    Recursively copy all files from src to dst.
    Resolves symlinks so actual file content is copied, not the link.
    Skips TF / Flax / ONNX formats.
    """
    skip_suffixes  = {".h5", ".msgpack", ".onnx"}
    skip_prefixes  = {"tf_model", "flax_model", "rust_model"}

    for src_file in src.rglob("*"):
        if not src_file.is_file():
            continue
        if src_file.suffix in skip_suffixes:
            continue
        if any(src_file.name.startswith(p) for p in skip_prefixes):
            continue

        dst_file = dst / src_file.relative_to(src)
        dst_file.parent.mkdir(parents=True, exist_ok=True)

        if dst_file.exists() and dst_file.stat().st_size > 0:
            continue  # already copied

        # resolve() follows symlinks to get the actual file on disk
        real_src = src_file.resolve()
        if real_src.exists():
            shutil.copy2(real_src, dst_file)
            print(f"    copied: {src_file.name} ({real_src.stat().st_size/1e6:.0f} MB)")
        else:
            print(f"    [WARN] symlink target missing: {src_file} -> {real_src}")


# ── Main loop ────────────────────────────────────────────────
for name, repo_id in MODELS.items():
    local_dir = BASE_DIR / name
    local_dir.mkdir(exist_ok=True)

    if has_real_weights(local_dir):
        size = sum(
            f.stat().st_size for f in local_dir.rglob("*")
            if f.is_file() and not f.is_symlink()
        )
        print(f"[SKIP] {name} already in ./models/ ({size/1e9:.1f} GB)")
        continue

    print(f"\n[DOWNLOADING] {name}  ({repo_id})")

    # Step 1 — let HF download into its cache (or use existing cache)
    cache_dir = snapshot_download(
        repo_id=repo_id,
        ignore_patterns=IGNORE_PATTERNS,
        # Do NOT pass local_dir here — let it go to HF cache
    )
    print(f"  HF cache: {cache_dir}")

    # Step 2 — explicitly copy resolved files into ./models/<name>/
    print(f"  Copying real files to {local_dir} ...")
    copy_real_files(Path(cache_dir), local_dir)

    size = sum(
        f.stat().st_size for f in local_dir.rglob("*")
        if f.is_file() and not f.is_symlink()
    )
    print(f"[DONE] {name} → {size/1e9:.1f} GB in {local_dir}")


# ── Summary ─────────────────────────────────────────────────
print("\n==> All models ready. Directory structure:")
total = 0
for p in sorted(BASE_DIR.iterdir()):
    if not p.is_dir():
        continue
    size = sum(
        f.stat().st_size for f in p.rglob("*")
        if f.is_file() and not f.is_symlink()
    )
    total += size
    status = "OK" if has_real_weights(p) else "EMPTY"
    print(f"  [{status}]  {p.name}/  ({size/1e9:.1f} GB)")
print(f"\n  Total: {total/1e9:.1f} GB")