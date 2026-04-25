"""
Day 3 — MLP adapter fine-tuning
Swaps Whisper encoder → IndicWhisper, freezes the entire 7B LLM,
and fine-tunes only the MLP projection adapter on Hindi ASR pairs.
Evaluates WER before and after.

Train: 5,000 Kathbath Hindi samples (~3 hrs audio)
Expected duration: ~16 hrs on 1× H200

Output:
  checkpoints/day3_adapter/   — fine-tuned MLP adapter weights
  results/day3_wer_results.csv
"""

import os
import torch
import numpy as np
import pandas as pd
from pathlib import Path
from dataclasses import dataclass
from typing import Optional

from datasets import load_from_disk
from transformers import (
    WhisperModel, WhisperProcessor,
    AutoModelForCausalLM, AutoTokenizer,
    Trainer, TrainingArguments,
)
import torch.nn as nn
from jiwer import wer
from tqdm import tqdm

# ── Configuration ──────────────────────────────────────────
MODEL_DIR    = Path("./models")
DATA_DIR     = Path("./data")
RESULTS_DIR  = Path("./results"); RESULTS_DIR.mkdir(exist_ok=True)
CKPT_DIR     = Path("./checkpoints/day3_adapter"); CKPT_DIR.mkdir(parents=True, exist_ok=True)
DEVICE       = "cuda" if torch.cuda.is_available() else "cpu"
SAMPLE_RATE  = 16000

# Training hyperparameters
LEARNING_RATE = 1e-4
BATCH_SIZE    = 8
NUM_EPOCHS    = 3
WARMUP_STEPS  = 100
MAX_LENGTH    = 512     # max token length for LLM input


# ── MLP Adapter ──────────────────────────────────────────────
class MLPAdapter(nn.Module):
    """
    Projects IndicWhisper encoder output (dim=1280 for large)
    into the LLM embedding space (dim=3584 for Qwen2.5-7B).
    Two-layer MLP with GELU activation — same structure as UALM.
    """
    def __init__(self, encoder_dim: int = 1280, llm_dim: int = 3584):
        super().__init__()
        self.proj = nn.Sequential(
            nn.Linear(encoder_dim, llm_dim),
            nn.GELU(),
            nn.Linear(llm_dim, llm_dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.proj(x)


# ── Full model wrapper ────────────────────────────────────────
class UALMWithIndicWhisper(nn.Module):
    """
    UALM-style model with IndicWhisper encoder + MLP adapter + frozen LLM.
    Only the MLP adapter is trained in Day 3.
    """
    def __init__(
        self,
        encoder_path: str,
        llm_path: str,
        encoder_dim: int = 1280,
        llm_dim: int = 3584,
    ):
        super().__init__()

        # 1. IndicWhisper encoder — FROZEN
        self.encoder = WhisperModel.from_pretrained(encoder_path).encoder
        for param in self.encoder.parameters():
            param.requires_grad = False
        print("  IndicWhisper encoder loaded and frozen.")

        # 2. MLP adapter — TRAINABLE
        self.adapter = MLPAdapter(encoder_dim=encoder_dim, llm_dim=llm_dim)
        print("  MLP adapter initialized (trainable).")

        # 3. LLM — FROZEN
        self.llm = AutoModelForCausalLM.from_pretrained(
            llm_path,
            torch_dtype=torch.bfloat16,
            device_map="auto",         # auto-distributes across available GPUs
        )
        for param in self.llm.parameters():
            param.requires_grad = False
        print("  LLM loaded and frozen.")

        # Trainable param count
        trainable = sum(p.numel() for p in self.parameters() if p.requires_grad)
        total     = sum(p.numel() for p in self.parameters())
        print(f"  Trainable params: {trainable:,} / {total:,} ({100*trainable/total:.2f}%)")

    def forward(
        self,
        audio_features: torch.Tensor,     # [B, T, encoder_dim]
        input_ids: torch.Tensor,           # [B, seq_len] — text token ids
        attention_mask: Optional[torch.Tensor] = None,
        labels: Optional[torch.Tensor] = None,
    ):
        # Encode audio
        audio_embeds = self.encoder(audio_features).last_hidden_state  # [B, T', encoder_dim]

        # Project to LLM space
        audio_projected = self.adapter(audio_embeds)                   # [B, T', llm_dim]

        # Get text embeddings from LLM
        text_embeds = self.llm.model.embed_tokens(input_ids)           # [B, seq_len, llm_dim]

        # Concatenate: [audio_tokens | text_tokens]
        inputs_embeds = torch.cat([audio_projected, text_embeds], dim=1)  # [B, T'+seq_len, llm_dim]

        # Extend attention mask
        if attention_mask is not None:
            audio_mask   = torch.ones(audio_projected.shape[:2], device=attention_mask.device)
            attention_mask = torch.cat([audio_mask, attention_mask], dim=1)

        # Extend labels with -100 for audio positions (ignore loss on audio tokens)
        if labels is not None:
            audio_labels = torch.full(
                (labels.shape[0], audio_projected.shape[1]),
                fill_value=-100,
                dtype=labels.dtype,
                device=labels.device,
            )
            labels = torch.cat([audio_labels, labels], dim=1)

        return self.llm(
            inputs_embeds=inputs_embeds,
            attention_mask=attention_mask,
            labels=labels,
        )


# ── Dataset ──────────────────────────────────────────────────
class KathbathASRDataset(torch.utils.data.Dataset):
    """
    Wraps Kathbath Hindi dataset.
    Each item: audio waveform + transcription text.
    """
    def __init__(self, hf_dataset, whisper_processor, tokenizer, max_text_len: int = 128):
        self.dataset   = hf_dataset
        self.processor = whisper_processor
        self.tokenizer = tokenizer
        self.max_len   = max_text_len

    def __len__(self): return len(self.dataset)

    def __getitem__(self, idx):
        sample = self.dataset[idx]
        audio  = np.array(sample["audio"]["array"], dtype=np.float32)
        text   = sample["sentence"]

        # Process audio → Whisper input features
        audio_features = self.processor(
            audio,
            sampling_rate=SAMPLE_RATE,
            return_tensors="pt",
        ).input_features.squeeze(0)   # [80, 3000]

        # Tokenize text → labels
        text_tokens = self.tokenizer(
            text,
            max_length=self.max_len,
            truncation=True,
            padding="max_length",
            return_tensors="pt",
        )
        input_ids      = text_tokens["input_ids"].squeeze(0)
        attention_mask = text_tokens["attention_mask"].squeeze(0)

        return {
            "audio_features": audio_features,
            "input_ids":      input_ids,
            "attention_mask": attention_mask,
            "labels":         input_ids.clone(),   # ASR: predict the transcription
        }


# ── WER evaluation ────────────────────────────────────────────
@torch.no_grad()
def evaluate_wer(model, processor, tokenizer, dataset, n_samples: int = 200) -> float:
    """Greedy decode on n_samples and compute WER."""
    model.eval()
    refs, hyps = [], []

    for i in tqdm(range(min(n_samples, len(dataset))), desc="Evaluating WER"):
        sample = dataset[i]
        audio  = np.array(sample["audio"]["array"], dtype=np.float32)
        ref    = sample["sentence"]

        audio_features = processor(audio, sampling_rate=SAMPLE_RATE, return_tensors="pt").input_features.to(DEVICE)

        # Encode audio
        audio_embeds    = model.encoder(audio_features).last_hidden_state
        audio_projected = model.adapter(audio_embeds)

        # Greedy decode from LLM
        generated = model.llm.generate(
            inputs_embeds=audio_projected,
            max_new_tokens=128,
            do_sample=False,
        )
        hyp = tokenizer.decode(generated[0], skip_special_tokens=True)

        refs.append(ref)
        hyps.append(hyp)

    return wer(refs, hyps)


# ── Main training ─────────────────────────────────────────────
def main():
    # Load components
    print("\n[1/5] Loading IndicWhisper processor...")
    whisper_processor = WhisperProcessor.from_pretrained(str(MODEL_DIR / "indic_whisper"))

    print("[2/5] Loading LLM tokenizer...")
    tokenizer = AutoTokenizer.from_pretrained(str(MODEL_DIR / "qwen_7b"))
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    print("[3/5] Building model...")
    model = UALMWithIndicWhisper(
        encoder_path=str(MODEL_DIR / "indic_whisper"),
        llm_path=str(MODEL_DIR / "qwen_7b"),
    ).to(DEVICE)

    print("[4/5] Loading datasets...")
    train_ds = load_from_disk(str(DATA_DIR / "kathbath_hindi_train_5k"))
    test_ds  = load_from_disk(str(DATA_DIR / "kathbath_hindi"))

    train_dataset = KathbathASRDataset(train_ds, whisper_processor, tokenizer)
    test_dataset  = KathbathASRDataset(test_ds,  whisper_processor, tokenizer)

    # ── Baseline WER (before fine-tuning) ──────────────────
    print("\n[5/5] Evaluating baseline WER (frozen adapter)...")
    baseline_wer = evaluate_wer(model, whisper_processor, tokenizer, test_ds)
    print(f"  Baseline WER (no adapter training): {baseline_wer:.4f} ({baseline_wer*100:.1f}%)")

    # ── Training ────────────────────────────────────────────
    training_args = TrainingArguments(
        output_dir=str(CKPT_DIR),
        num_train_epochs=NUM_EPOCHS,
        per_device_train_batch_size=BATCH_SIZE,
        learning_rate=LEARNING_RATE,
        warmup_steps=WARMUP_STEPS,
        logging_steps=50,
        save_steps=500,
        save_total_limit=2,
        bf16=True,                     # BF16 on H200
        dataloader_num_workers=4,
        report_to="none",              # disable wandb
        remove_unused_columns=False,
    )

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
    )

    print("\nStarting MLP adapter fine-tuning...")
    trainer.train()

    # Save adapter weights only
    adapter_save_path = CKPT_DIR / "mlp_adapter.pt"
    torch.save(model.adapter.state_dict(), adapter_save_path)
    print(f"Adapter weights saved to {adapter_save_path}")

    # ── Post-training WER ───────────────────────────────────
    print("\nEvaluating WER after fine-tuning...")
    finetuned_wer = evaluate_wer(model, whisper_processor, tokenizer, test_ds)
    print(f"  Fine-tuned WER: {finetuned_wer:.4f} ({finetuned_wer*100:.1f}%)")

    # ── Save results ────────────────────────────────────────
    results_df = pd.DataFrame([
        {"model": "Baseline (frozen adapter)",  "WER": round(baseline_wer, 4)},
        {"model": "Fine-tuned MLP adapter",     "WER": round(finetuned_wer, 4)},
        {"model": "WER reduction",              "WER": round(baseline_wer - finetuned_wer, 4)},
    ])
    results_df.to_csv(RESULTS_DIR / "day3_wer_results.csv", index=False)
    print("\n==> Day 3 complete.")
    print(results_df.to_string(index=False))


if __name__ == "__main__":
    main()
