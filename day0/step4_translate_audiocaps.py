"""
Day 0 | Step 4 — Translate AudioCaps English captions → Hindi
Uses IndicTrans2 (AI4Bharat) to create the Hindi audio captioning dataset.
This runs on CPU or a single GPU and takes ~1–2 hours for 2500 samples.

Output: data/audiocaps_hindi/
  Each sample: { "audio": <path>, "caption_en": "...", "caption_hi": "..." }
"""

import torch
import json
from pathlib import Path
from datasets import load_from_disk, Dataset
from tqdm import tqdm
from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

# ── Configuration ──────────────────────────────────────────
DATA_DIR       = Path("./data")
OUTPUT_DIR     = DATA_DIR / "audiocaps_hindi"
OUTPUT_DIR.mkdir(exist_ok=True)
BATCH_SIZE     = 32        # Increase if you have GPU memory to spare
DEVICE         = "cuda" if torch.cuda.is_available() else "cpu"
INDICTRANS_MODEL = "ai4bharat/indictrans2-en-indic-1B"

# Split: 2000 training, 500 held-out test
TRAIN_SIZE = 2000
TEST_SIZE  = 500

# ── Load IndicTrans2 ────────────────────────────────────────
print(f"[1/4] Loading IndicTrans2 on {DEVICE}...")
tokenizer = AutoTokenizer.from_pretrained(
    INDICTRANS_MODEL,
    trust_remote_code=True,
)
model = AutoModelForSeq2SeqLM.from_pretrained(
    INDICTRANS_MODEL,
    trust_remote_code=True,
).to(DEVICE)
model.eval()
print("     IndicTrans2 loaded.")

# ── Load AudioCaps ──────────────────────────────────────────
print("[2/4] Loading AudioCaps subset...")
audiocaps = load_from_disk(str(DATA_DIR / "audiocaps_subset"))
print(f"     {len(audiocaps)} samples loaded.")

# ── Translation function ────────────────────────────────────
def translate_batch(captions: list[str]) -> list[str]:
    """Translate a batch of English captions to Hindi."""
    # IndicTrans2 expects a specific src_lang/tgt_lang format
    inputs = tokenizer(
        captions,
        return_tensors="pt",
        padding=True,
        truncation=True,
        max_length=256,
        src_lang="eng_Latn",
    ).to(DEVICE)

    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            forced_bos_token_id=tokenizer.lang_code_to_id["hin_Deva"],
            max_new_tokens=256,
            num_beams=4,
            early_stopping=True,
        )

    translations = tokenizer.batch_decode(outputs, skip_special_tokens=True)
    return translations

# ── Translate all captions ──────────────────────────────────
print("[3/4] Translating captions English → Hindi...")
all_captions_en = audiocaps["caption"]   # column name in AudioCaps
all_captions_hi = []

for i in tqdm(range(0, len(all_captions_en), BATCH_SIZE), desc="Translating"):
    batch = all_captions_en[i : i + BATCH_SIZE]
    translated = translate_batch(batch)
    all_captions_hi.extend(translated)

# ── Save translated dataset ─────────────────────────────────
print("[4/4] Saving translated dataset...")

# Build records
records = []
for i, sample in enumerate(audiocaps):
    records.append({
        "youtube_id":  sample.get("youtube_id", str(i)),
        "caption_en":  all_captions_en[i],
        "caption_hi":  all_captions_hi[i],
        # audio path if downloaded, else None
        "audio":       sample.get("audio", None),
    })

# Split into train and test
train_records = records[:TRAIN_SIZE]
test_records  = records[TRAIN_SIZE:TRAIN_SIZE + TEST_SIZE]

# Save as JSON (easy to inspect and reload)
with open(OUTPUT_DIR / "train.json", "w", encoding="utf-8") as f:
    json.dump(train_records, f, ensure_ascii=False, indent=2)

with open(OUTPUT_DIR / "test.json", "w", encoding="utf-8") as f:
    json.dump(test_records, f, ensure_ascii=False, indent=2)

# Print a few examples for sanity check
print("\n==> Translation complete. Sample outputs:")
for r in train_records[:5]:
    print(f"  EN: {r['caption_en']}")
    print(f"  HI: {r['caption_hi']}")
    print()

print(f"Train set: {len(train_records)} samples → {OUTPUT_DIR}/train.json")
print(f"Test set:  {len(test_records)} samples  → {OUTPUT_DIR}/test.json")
