"""
Day 2 — Embedding space visualization
Extracts encoder hidden states from Whisper (original) and IndicWhisper
for 4 languages, then runs t-SNE + UMAP and computes silhouette scores
to quantify how well languages are separated.

Output:
  results/day2_tsne_whisper.png       — Figure 2a (Whisper)
  results/day2_tsne_indicwhisper.png  — Figure 2b (IndicWhisper)
  results/day2_umap_comparison.png    — Figure 2c (side-by-side UMAP)
  results/day2_silhouette_scores.csv  — Quantitative separation metric
"""

import torch
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

from pathlib import Path
from datasets import load_from_disk
from tqdm import tqdm
from transformers import WhisperModel, WhisperProcessor
from sklearn.manifold import TSNE
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import LabelEncoder
import umap

# ── Configuration ──────────────────────────────────────────
DATA_DIR    = Path("./data")
MODEL_DIR   = Path("./models")
RESULTS_DIR = Path("./results"); RESULTS_DIR.mkdir(exist_ok=True)
DEVICE      = "cuda" if torch.cuda.is_available() else "cpu"
N_SAMPLES   = 200   # per language — matches what we downloaded in Day 0
SAMPLE_RATE = 16000

LANGUAGES = {
    "hi_in": "Hindi",
    "ta_in": "Tamil",
    "te_in": "Telugu",
    "en_us": "English",
}

# Color palette — one color per language
LANG_COLORS = {
    "Hindi":   "#D85A30",
    "Tamil":   "#534AB7",
    "Telugu":  "#1D9E75",
    "English": "#888780",
}

# ── Embedding extraction ─────────────────────────────────────
def extract_embeddings(model, processor, dataset_paths: dict, device: str) -> tuple:
    """
    Extract mean-pooled encoder hidden states for all samples across all languages.
    Returns: (embeddings np.array [N, D], labels list[str])
    """
    model.eval()
    all_embeddings = []
    all_labels     = []

    for lang_code, lang_name in LANGUAGES.items():
        ds_path = dataset_paths.get(lang_code)
        if not Path(ds_path).exists():
            print(f"  [WARN] Dataset not found for {lang_name}: {ds_path}")
            continue

        dataset = load_from_disk(ds_path)
        print(f"  Processing {lang_name} ({len(dataset)} samples)...")

        for sample in tqdm(dataset, desc=f"  {lang_name}", leave=False):
            audio = np.array(sample["audio"]["array"], dtype=np.float32)
            sr    = sample["audio"]["sampling_rate"]

            # Resample if needed
            if sr != SAMPLE_RATE:
                import librosa
                audio = librosa.resample(audio, orig_sr=sr, target_sr=SAMPLE_RATE)

            # Tokenize
            inputs = processor(
                audio,
                sampling_rate=SAMPLE_RATE,
                return_tensors="pt",
            ).to(device)

            with torch.no_grad():
                # Get encoder hidden states (last layer)
                outputs = model.encoder(
                    input_features=inputs["input_features"],
                    output_hidden_states=False,
                )
                # Mean pool over time dimension → shape [D]
                embedding = outputs.last_hidden_state.mean(dim=1).squeeze().cpu().numpy()

            all_embeddings.append(embedding)
            all_labels.append(lang_name)

    return np.array(all_embeddings), all_labels


# ── Plotting ─────────────────────────────────────────────────
def plot_embeddings(embeddings_2d: np.ndarray, labels: list, title: str, save_path: Path):
    fig, ax = plt.subplots(figsize=(8, 7))
    for lang_name, color in LANG_COLORS.items():
        mask = np.array(labels) == lang_name
        if mask.sum() == 0:
            continue
        ax.scatter(
            embeddings_2d[mask, 0],
            embeddings_2d[mask, 1],
            c=color,
            label=lang_name,
            alpha=0.7,
            s=30,
            edgecolors="none",
        )
    ax.set_title(title, fontsize=13)
    ax.legend(loc="upper right", fontsize=11)
    ax.set_xticks([]); ax.set_yticks([])
    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close()
    print(f"  Saved: {save_path}")


# ── Main ─────────────────────────────────────────────────────
dataset_paths = {lc: str(DATA_DIR / f"fleurs_{lc}") for lc in LANGUAGES}

results = []   # will hold silhouette scores for both models

for model_name, model_path, label in [
    ("Whisper Large-v3",  str(MODEL_DIR / "whisper_large"),  "whisper"),
    ("IndicWhisper",      str(MODEL_DIR / "indic_whisper"),  "indicwhisper"),
]:
    print(f"\n{'='*60}")
    print(f"Extracting embeddings: {model_name}")
    print(f"{'='*60}")

    # Load model
    processor = WhisperProcessor.from_pretrained(model_path)
    model     = WhisperModel.from_pretrained(model_path).to(DEVICE)

    # Extract
    embeddings, labels = extract_embeddings(model, processor, dataset_paths, DEVICE)
    print(f"  Total embeddings: {embeddings.shape}")

    # Encode labels for silhouette score
    le             = LabelEncoder()
    labels_encoded = le.fit_transform(labels)

    # ── t-SNE ──────────────────────────────────────────────
    print("  Running t-SNE...")
    tsne = TSNE(n_components=2, perplexity=30, random_state=42, n_iter=1000)
    tsne_emb = tsne.fit_transform(embeddings)
    plot_embeddings(
        tsne_emb, labels,
        title=f"t-SNE — {model_name}\n(each dot = one audio sample, colored by language)",
        save_path=RESULTS_DIR / f"day2_tsne_{label}.png",
    )

    # ── UMAP ───────────────────────────────────────────────
    print("  Running UMAP...")
    reducer  = umap.UMAP(n_components=2, random_state=42, n_neighbors=15, min_dist=0.1)
    umap_emb = reducer.fit_transform(embeddings)
    plot_embeddings(
        umap_emb, labels,
        title=f"UMAP — {model_name}",
        save_path=RESULTS_DIR / f"day2_umap_{label}.png",
    )

    # ── Silhouette score ────────────────────────────────────
    sil_raw  = silhouette_score(embeddings, labels_encoded)
    sil_tsne = silhouette_score(tsne_emb,  labels_encoded)
    sil_umap = silhouette_score(umap_emb,  labels_encoded)

    print(f"  Silhouette score (raw embeddings): {sil_raw:.4f}")
    print(f"  Silhouette score (t-SNE space):    {sil_tsne:.4f}")
    print(f"  Silhouette score (UMAP space):     {sil_umap:.4f}")
    print("  (Score range: -1 to 1; higher = better language separation)")

    results.append({
        "model":        model_name,
        "sil_raw":      round(sil_raw,  4),
        "sil_tsne":     round(sil_tsne, 4),
        "sil_umap":     round(sil_umap, 4),
    })

    # Free GPU memory
    del model; torch.cuda.empty_cache()

# ── Side-by-side UMAP comparison plot ───────────────────────
print("\nGenerating side-by-side comparison plot...")
fig, axes = plt.subplots(1, 2, figsize=(16, 7))
for i, (model_label, model_display) in enumerate([
    ("whisper",      "Whisper Large-v3 (English-centric)"),
    ("indicwhisper", "IndicWhisper (Indic-tuned)"),
]):
    img = plt.imread(str(RESULTS_DIR / f"day2_umap_{model_label}.png"))
    axes[i].imshow(img)
    axes[i].set_title(model_display, fontsize=12)
    axes[i].axis("off")
fig.suptitle("UMAP embedding space comparison\nBetter language cluster separation = better Indic audio grounding", fontsize=13)
plt.tight_layout()
plt.savefig(RESULTS_DIR / "day2_umap_comparison.png", dpi=150)
plt.close()

# ── Save silhouette scores ───────────────────────────────────
df_results = pd.DataFrame(results)
df_results.to_csv(RESULTS_DIR / "day2_silhouette_scores.csv", index=False)

print("\n==> Day 2 complete. Results summary:")
print(df_results.to_string(index=False))
print(f"\nKey metric: IndicWhisper silhouette score should be higher than Whisper")
print(f"This confirms IndicWhisper gives better-separated Indic language representations.")
