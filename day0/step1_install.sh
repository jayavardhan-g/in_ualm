#!/bin/bash
# ============================================================
# Day 0 | Step 1 — Install all dependencies
# Run this once before anything else
# ============================================================

set -e  # Exit immediately on any error

echo "==> Creating conda environment: indic_ualm"
conda create -n indic_ualm python=3.10 -y
conda activate indic_ualm

echo "==> Installing PyTorch with CUDA 12.1 (for H200)"
pip install torch==2.2.0 torchvision torchaudio --index-url https://download.pytorch.org/whl/cu121

echo "==> Installing HuggingFace stack"
pip install \
    transformers==4.40.0 \
    datasets==2.19.0 \
    accelerate==0.29.0 \
    peft==0.10.0 \
    evaluate==0.4.2 \
    huggingface_hub

echo "==> Installing audio processing libraries"
pip install \
    librosa==0.10.1 \
    soundfile \
    audioread \
    pyworld          # for phoneme-level MCD computation

echo "==> Installing NLP / Indic-specific libraries"
pip install \
    indic-nlp-library \
    sentencepiece \
    sacrebleu        # for BLEU evaluation
pip install sacremoses

echo "==> Installing analysis / visualization libraries"
pip install \
    scikit-learn \
    umap-learn \
    matplotlib \
    seaborn \
    pandas \
    numpy \
    tqdm \
    jiwer            # for WER computation

echo "==> Installing DeepSpeed for multi-GPU training"
pip install deepspeed

echo "==> Verifying GPU visibility"
python -c "import torch; print(f'GPUs available: {torch.cuda.device_count()}'); [print(f'  GPU {i}: {torch.cuda.get_device_name(i)}') for i in range(torch.cuda.device_count())]"

echo "==> All dependencies installed successfully"
