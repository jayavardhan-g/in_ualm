# IndicUALM — Step-by-Step Run Guide

## Directory structure
```
indic_ualm/
├── day0/
│   ├── step1_install.sh              # Install all dependencies
│   ├── step2_download_models.py      # Download Qwen2.5-7B, Whisper, IndicWhisper
│   ├── step3_download_datasets.py    # Download Kathbath, FLEURS, AudioCaps
│   └── step4_translate_audiocaps.py  # EN → HI translation via IndicTrans2
├── day1/
│   └── day1_codec_analysis.py        # X-Codec phoneme MCD analysis
├── day2/
│   └── day2_embedding_analysis.py    # t-SNE / UMAP / silhouette scores
├── day3/
│   └── day3_adapter_finetune.py      # MLP adapter fine-tune (1 GPU)
├── day4/
│   ├── day4_lora_finetune.py         # LoRA fine-tune (4 GPUs)
│   └── deepspeed_zero2.json          # DeepSpeed config for Day 4
└── day5/
    └── day5_ablation_and_probing.py  # Probing + ablation + paper figures
```

---

## Day 0 — Setup (no GPU, ~3–6 hours)

```bash
# Step 1: Install dependencies
bash day0/step1_install.sh

# Step 2: Download model weights (~40 GB total)
python day0/step2_download_models.py

# Step 3: Download datasets (~5 GB total)
python day0/step3_download_datasets.py

# Step 4: Translate AudioCaps EN → HI (~1–2 hours on CPU)
python day0/step4_translate_audiocaps.py
```

---

## Day 1 — Codec phoneme analysis (inference only, ~3–4 hours)

```bash
python day1/day1_codec_analysis.py
# Output: results/day1_phoneme_mcd.csv
#         results/day1_phoneme_mcd.png  ← Figure 1 for paper
```

---

## Day 2 — Embedding space visualization (inference only, ~4–5 hours)

```bash
python day2/day2_embedding_analysis.py
# Output: results/day2_tsne_whisper.png
#         results/day2_tsne_indicwhisper.png
#         results/day2_umap_comparison.png  ← Figure 2 for paper
#         results/day2_silhouette_scores.csv
```

---

## Day 3 — MLP adapter fine-tuning (1 GPU, ~16 hours)

```bash
# Single GPU — no special launcher needed
python day3/day3_adapter_finetune.py
# Output: checkpoints/day3_adapter/mlp_adapter.pt
#         results/day3_wer_results.csv
```

---

## Day 4 — LoRA fine-tuning (4 GPUs, ~18–24 hours)

```bash
# Multi-GPU launch via torchrun
torchrun \
  --nproc_per_node=4 \
  --master_port=29500 \
  day4/day4_lora_finetune.py

# Or with DeepSpeed:
deepspeed \
  --num_gpus=4 \
  day4/day4_lora_finetune.py \
  --deepspeed day4/deepspeed_zero2.json

# Output: checkpoints/day4_lora/lora_weights/
#         checkpoints/day4_lora/adapter.pt
#         results/day4_captioning_results.csv
#         results/day4_sample_outputs.txt
```

---

## Day 5 — Ablation + probing analysis (inference only, ~3–4 hours)

```bash
python day5/day5_ablation_and_probing.py
# Output: results/day5_probing_results.csv
#         results/day5_probing_language_direction.png  ← Figure 3 for paper
#         results/day5_ablation_table.csv              ← Table 1 for paper
#         results/day5_failure_analysis.txt
#         results/day5_final_summary.txt
```

---

## Paper figures mapping

| Figure | File |
|--------|------|
| Figure 1 — Phoneme MCD | `results/day1_phoneme_mcd.png` |
| Figure 2 — UMAP comparison | `results/day2_umap_comparison.png` |
| Figure 3 — Probing accuracy | `results/day5_probing_language_direction.png` |
| Table 1 — Ablation results | `results/day5_ablation_table.csv` |

---

## Key dependencies

| Package | Version | Purpose |
|---------|---------|---------|
| torch | 2.2.0 | Core deep learning |
| transformers | 4.40.0 | Whisper, Qwen2.5 |
| peft | 0.10.0 | LoRA adapters |
| accelerate | 0.29.0 | Multi-GPU training |
| deepspeed | latest | ZeRO-2 optimization |
| jiwer | latest | WER computation |
| sacrebleu | latest | BLEU/METEOR |
| umap-learn | latest | UMAP dimensionality reduction |
| indic-nlp-library | latest | Indic text normalization |
