"""
Day 0 | Step 3 — Download datasets
Downloads:
  - Kathbath  : Hindi ASR benchmark (AI4Bharat)
  - FLEURS    : Multilingual speech (Google) — Hindi, Tamil, Telugu, English
  - AudioCaps : Audio captioning with English captions
"""

from datasets import load_dataset
from pathlib import Path
import json

# ── Configuration ──────────────────────────────────────────
DATA_DIR = Path("./data")
DATA_DIR.mkdir(exist_ok=True)

# ── 1. Kathbath — Hindi ASR ─────────────────────────────────
print("\n[1/3] Downloading Kathbath (Hindi ASR)...")
kathbath = load_dataset(
    "ai4bharat/kathbath",
    "hindi",                  # Hindi subset
    split="valid",          # start with test split for evaluation
    trust_remote_code=True,
)
kathbath.save_to_disk(str(DATA_DIR / "kathbath_hindi"))
print(f"     Kathbath Hindi: {len(kathbath)} samples")

# Also download train split for Day 3 fine-tuning
kathbath_train = load_dataset(
    "ai4bharat/kathbath",
    "hindi",
    split="train",
    trust_remote_code=True,
)
# Take first 5000 samples to keep Day 3 training fast
kathbath_train_5k = kathbath_train.select(range(min(5000, len(kathbath_train))))
kathbath_train_5k.save_to_disk(str(DATA_DIR / "kathbath_hindi_train_5k"))
print(f"     Kathbath Hindi train (5k): {len(kathbath_train_5k)} samples")

# ── 2. FLEURS — Multilingual ────────────────────────────────
print("\n[2/3] Downloading FLEURS (multilingual)...")
FLEURS_LANGS = {
    "hi_in": "Hindi",
    "ta_in": "Tamil",
    "te_in": "Telugu",
    "en_us": "English",
}

for lang_code, lang_name in FLEURS_LANGS.items():
    print(f"     Downloading FLEURS {lang_name} ({lang_code})...")
    fleurs = load_dataset(
        "google/fleurs",
        lang_code,
        split="validation",   # ~200–400 samples per language, enough for analysis
        trust_remote_code=True,
    )
    # Take 200 samples per language for analysis
    fleurs_subset = fleurs.select(range(min(200, len(fleurs))))
    fleurs_subset.save_to_disk(str(DATA_DIR / f"fleurs_{lang_code}"))
    print(f"     FLEURS {lang_name}: {len(fleurs_subset)} samples saved")

# ── 3. AudioCaps ────────────────────────────────────────────
print("\n[3/3] Downloading AudioCaps...")
audiocaps = load_dataset(
    "d0rj/audiocaps",
    split="train",
    trust_remote_code=True,
)
# Take 2500 samples (2000 train + 500 held-out test for Day 4)
audiocaps_subset = audiocaps.select(range(min(2500, len(audiocaps))))
audiocaps_subset.save_to_disk(str(DATA_DIR / "audiocaps_subset"))
print(f"     AudioCaps subset: {len(audiocaps_subset)} samples")

# ── Summary ─────────────────────────────────────────────────
print("\n==> Dataset download complete. Summary:")
datasets_info = {
    "kathbath_hindi_test":  len(kathbath),
    "kathbath_hindi_train": len(kathbath_train_5k),
    "fleurs_per_language":  200,
    "audiocaps_subset":     len(audiocaps_subset),
}
for name, count in datasets_info.items():
    print(f"  {name}: {count} samples")

# Save a manifest for reference
manifest_path = DATA_DIR / "manifest.json"
with open(manifest_path, "w") as f:
    json.dump(datasets_info, f, indent=2)
print(f"\nManifest saved to {manifest_path}")
