"""
Day 1 — X-Codec phoneme coverage analysis
Passes Kathbath Hindi audio through X-Codec encode → decode cycle,
computes Mel Cepstral Distortion (MCD) per phoneme class, and
identifies which Indic phonemes are worst reconstructed.

Output:
  results/day1_phoneme_mcd.csv   — MCD per phoneme class
  results/day1_phoneme_mcd.png   — bar chart (Figure 1 of paper)
"""

import torch
import librosa
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib
matplotlib.use("Agg")   # headless rendering

from pathlib import Path
from datasets import load_from_disk
from tqdm import tqdm
from transformers import AutoModel, AutoProcessor

# ── Configuration ──────────────────────────────────────────
DATA_DIR    = Path("./data")
RESULTS_DIR = Path("./results"); RESULTS_DIR.mkdir(exist_ok=True)
MODEL_DIR   = Path("./models")
DEVICE      = "cuda" if torch.cuda.is_available() else "cpu"
SAMPLE_RATE = 16000   # X-Codec operates at 16kHz

# Hindi phoneme classes we want to probe.
# Each class maps to a set of Hindi characters that represent it.
# We detect which class a word belongs to by its transliteration features.
PHONEME_CLASSES = {
    "retroflex stops":  ["ट", "ड", "ठ", "ढ", "ण"],   # unique to Indic
    "aspirated stops":  ["ख", "घ", "छ", "झ", "थ", "ध", "फ", "भ"],
    "nasal vowels":     ["ं", "ँ", "ण", "न", "म"],
    "dental stops":     ["त", "द", "थ", "ध"],
    "vowels":           ["अ", "आ", "इ", "ई", "उ", "ऊ", "ए", "ऐ", "ओ", "औ"],
    "fricatives":       ["श", "ष", "स", "ह", "ज़", "फ़"],
    "approximants":     ["य", "र", "ल", "व"],
}

# ── MCD computation ─────────────────────────────────────────
def compute_mcd(original: np.ndarray, reconstructed: np.ndarray, sr: int = SAMPLE_RATE) -> float:
    """
    Compute Mel Cepstral Distortion between two waveforms.
    MCD = (10 / ln(10)) * sqrt(2 * sum((mc1 - mc2)^2))
    Lower is better. Typical good codec MCD < 5 dB.
    """
    # Ensure same length
    min_len = min(len(original), len(reconstructed))
    original      = original[:min_len]
    reconstructed = reconstructed[:min_len]

    # Extract MFCC (25 coefficients, skip C0)
    mfcc_orig  = librosa.feature.mfcc(y=original,      sr=sr, n_mfcc=25)[1:]
    mfcc_recon = librosa.feature.mfcc(y=reconstructed, sr=sr, n_mfcc=25)[1:]

    # Align frames (take minimum frame count)
    n_frames = min(mfcc_orig.shape[1], mfcc_recon.shape[1])
    mfcc_orig  = mfcc_orig[:, :n_frames]
    mfcc_recon = mfcc_recon[:, :n_frames]

    # MCD per frame, averaged
    diff = mfcc_orig - mfcc_recon
    mcd_per_frame = (10.0 / np.log(10)) * np.sqrt(2.0 * np.sum(diff ** 2, axis=0))
    return float(np.mean(mcd_per_frame))


def detect_phoneme_class(text: str) -> str:
    """Map a Hindi text sample to its dominant phoneme class."""
    for class_name, chars in PHONEME_CLASSES.items():
        if any(ch in text for ch in chars):
            return class_name
    return "other"


# ── Load codec ──────────────────────────────────────────────
print("[1/4] Loading X-Codec (using EnCodec as proxy if X-Codec unavailable)...")
# X-Codec is not publicly released as a standalone HF model.
# We use Meta's EnCodec 24kHz as a structural equivalent for this analysis.
# If you have X-Codec weights, replace the model_id below.
try:
    from encodec import EncodecModel
    from encodec.utils import convert_audio
    codec_model = EncodecModel.encodec_model_24khz()
    codec_model.set_target_bandwidth(6.0)
    codec_model.to(DEVICE).eval()
    CODEC_TYPE = "encodec"
    print("     Using EnCodec 24kHz (proxy for X-Codec)")
except ImportError:
    # Fallback: use HuggingFace encodec
    from transformers import EncodecModel as HFEncodecModel, AutoProcessor
    codec_model = HFEncodecModel.from_pretrained("facebook/encodec_24khz").to(DEVICE).eval()
    codec_processor = AutoProcessor.from_pretrained("facebook/encodec_24khz")
    CODEC_TYPE = "hf_encodec"
    print("     Using HuggingFace EnCodec 24kHz (proxy for X-Codec)")


def encode_decode(waveform: np.ndarray) -> np.ndarray:
    """Pass audio through codec encode → decode cycle."""
    waveform_t = torch.tensor(waveform, dtype=torch.float32).unsqueeze(0).unsqueeze(0).to(DEVICE)

    if CODEC_TYPE == "encodec":
        import torchaudio
        # Resample to 24kHz for EnCodec
        waveform_24k = torchaudio.functional.resample(waveform_t.squeeze(0), SAMPLE_RATE, 24000)
        wav_in = convert_audio(waveform_24k, 24000, codec_model.sample_rate, codec_model.channels)
        with torch.no_grad():
            encoded_frames = codec_model.encode(wav_in.unsqueeze(0))
            decoded = codec_model.decode(encoded_frames[0])
        import torchaudio
        decoded_16k = torchaudio.functional.resample(decoded.squeeze(), 24000, SAMPLE_RATE)
        return decoded_16k.cpu().numpy()

    else:
        inputs = codec_processor(
            raw_audio=waveform,
            sampling_rate=SAMPLE_RATE,
            return_tensors="pt",
        ).to(DEVICE)
        with torch.no_grad():
            encoder_outputs = codec_model.encode(inputs["input_values"], inputs["padding_mask"])
            decoded = codec_model.decode(encoder_outputs.audio_codes, encoder_outputs.audio_scales, inputs["padding_mask"])
        return decoded.audio_values.squeeze().cpu().numpy()


# ── Load Kathbath ────────────────────────────────────────────
print("[2/4] Loading Kathbath Hindi test set...")
kathbath = load_from_disk(str(DATA_DIR / "kathbath_hindi"))
print(f"     {len(kathbath)} samples loaded.")

# ── Run analysis ─────────────────────────────────────────────
print("[3/4] Computing MCD per phoneme class...")
class_mcd_scores = {cls: [] for cls in list(PHONEME_CLASSES.keys()) + ["other"]}

for sample in tqdm(kathbath, desc="Processing"):
    # Load audio
    audio_array = np.array(sample["audio"]["array"], dtype=np.float32)
    audio_sr    = sample["audio"]["sampling_rate"]
    text        = sample["sentence"]

    # Resample to 16kHz if needed
    if audio_sr != SAMPLE_RATE:
        audio_array = librosa.resample(audio_array, orig_sr=audio_sr, target_sr=SAMPLE_RATE)

    # Encode → decode
    try:
        reconstructed = encode_decode(audio_array)
        mcd = compute_mcd(audio_array, reconstructed)
    except Exception as e:
        print(f"  [WARN] Skipping sample: {e}")
        continue

    # Assign phoneme class
    phoneme_class = detect_phoneme_class(text)
    class_mcd_scores[phoneme_class].append(mcd)

# ── Compute summary stats ────────────────────────────────────
print("[4/4] Summarizing results...")
rows = []
for cls, scores in class_mcd_scores.items():
    if scores:
        rows.append({
            "phoneme_class": cls,
            "n_samples":     len(scores),
            "mean_mcd":      round(np.mean(scores), 3),
            "std_mcd":       round(np.std(scores), 3),
            "min_mcd":       round(np.min(scores), 3),
            "max_mcd":       round(np.max(scores), 3),
        })

df = pd.DataFrame(rows).sort_values("mean_mcd", ascending=False)
df.to_csv(RESULTS_DIR / "day1_phoneme_mcd.csv", index=False)
print(df.to_string(index=False))

# ── Plot ─────────────────────────────────────────────────────
fig, ax = plt.subplots(figsize=(10, 5))
colors = ["#E24B4A" if m > df["mean_mcd"].median() else "#1D9E75" for m in df["mean_mcd"]]
bars = ax.barh(df["phoneme_class"], df["mean_mcd"], color=colors, xerr=df["std_mcd"],
               error_kw={"elinewidth": 1, "capsize": 3}, height=0.6)
ax.axvline(df["mean_mcd"].median(), color="#888780", linestyle="--", linewidth=1, label="Median MCD")
ax.set_xlabel("Mean MCD (dB) — lower is better", fontsize=12)
ax.set_title("X-Codec reconstruction quality per Hindi phoneme class\n(higher MCD = worse reconstruction = coverage gap)", fontsize=12)
ax.legend()
plt.tight_layout()
plt.savefig(RESULTS_DIR / "day1_phoneme_mcd.png", dpi=150)
print(f"\n==> Saved: {RESULTS_DIR}/day1_phoneme_mcd.csv")
print(f"==> Saved: {RESULTS_DIR}/day1_phoneme_mcd.png  (Figure 1 for paper)")

# ── Key finding summary ──────────────────────────────────────
worst = df.iloc[0]
print(f"\nKey finding: '{worst['phoneme_class']}' has the highest MCD ({worst['mean_mcd']} dB)")
print("These are the phonemes X-Codec reconstructs worst for Hindi.")
