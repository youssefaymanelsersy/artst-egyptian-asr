"""Shared utilities for the ArTST Egyptian ASR pipeline.

Audio loading/resampling, training-time augmentation, the PyTorch dataset,
batch collation, batched decoding (greedy/beam), and WER/CER scoring.
"""
import os
import random

import jiwer
import librosa
import numpy as np
import soundfile as sf
import torch

from normalize import normalize

SR = 16000      # ArTST/SpeechT5 expects 16 kHz mono audio
MAX_GEN = 550   # char-level tokenizer: 30 s clips can exceed 400 output tokens


def load_audio(path: str) -> np.ndarray:
    """Load any audio file as mono float32 at 16 kHz."""
    try:
        wav, sr = sf.read(path, dtype="float32", always_2d=False)
    except Exception:                      # formats soundfile can't read (e.g. mp3)
        wav, sr = librosa.load(path, sr=None, mono=True)
    if wav.ndim > 1:
        wav = wav.mean(axis=1)
    if sr != SR:
        wav = librosa.resample(wav, orig_sr=sr, target_sr=SR)
    return wav.astype(np.float32)


def augment(wav: np.ndarray) -> np.ndarray:
    """Light augmentation used during training: random gain and additive Gaussian noise (SNR 15-30 dB)."""
    if random.random() < 0.5:
        wav = wav * random.uniform(0.6, 1.2)
    if random.random() < 0.3:
        snr_db = random.uniform(15, 30)
        power = np.mean(wav ** 2) + 1e-9
        noise = np.random.randn(len(wav)).astype(np.float32)
        wav = wav + noise * np.sqrt(power / 10 ** (snr_db / 10))
    return wav.astype(np.float32)


class ASRDataset(torch.utils.data.Dataset):
    """Rows of a manifest (path, duration, text) -> {"audio", "labels"}."""

    def __init__(self, df, data_root, tokenizer, train=False):
        self.df = df.reset_index(drop=True)
        self.root, self.tok, self.train = data_root, tokenizer, train
        self.lengths = self.df["duration"].tolist()   # used for length-grouped batching

    def __len__(self):
        return len(self.df)

    def __getitem__(self, i):
        row = self.df.iloc[i]
        wav = load_audio(os.path.join(self.root, row["path"]))
        if self.train:
            wav = augment(wav)
        return {"audio": wav, "labels": self.tok(row["text"]).input_ids}


def make_collator(processor):
    """Pad audio to the longest clip in the batch; pad labels with -100 (ignored by the loss)."""
    fe, tok = processor.feature_extractor, processor.tokenizer

    def collate(batch):
        feats = fe(audio=[b["audio"] for b in batch], sampling_rate=SR, padding=True,
                   return_attention_mask=True, return_tensors="pt")
        lab = tok.pad({"input_ids": [b["labels"] for b in batch]}, return_tensors="pt")
        labels = lab["input_ids"].masked_fill(lab["attention_mask"].ne(1), -100)
        return {"input_values": feats["input_values"],
                "attention_mask": feats["attention_mask"], "labels": labels}

    return collate


def score(refs, hyps):
    """Corpus-level WER/CER (%) after applying the same normalization to both sides."""
    R = [normalize(x) for x in refs]
    H = [normalize(x) for x in hyps]
    return {"wer": round(100 * jiwer.wer(R, H), 2), "cer": round(100 * jiwer.cer(R, H), 2)}


@torch.no_grad()
def transcribe(model, processor, wavs, beams=1, batch_size=8, device="cpu"):
    """Batched decoding of a list of 16 kHz waveforms. beams=1 is greedy, >1 is beam search."""
    model.eval()
    fe, tok = processor.feature_extractor, processor.tokenizer
    order = np.argsort([len(w) for w in wavs])        # similar lengths together -> less padding
    hyps = [None] * len(wavs)
    use_amp = device.startswith("cuda")
    for s in range(0, len(order), batch_size):
        idx = order[s:s + batch_size]
        feats = fe(audio=[wavs[i] for i in idx], sampling_rate=SR, padding=True,
                   return_attention_mask=True, return_tensors="pt").to(device)
        with torch.autocast("cuda", dtype=torch.float16, enabled=use_amp):
            ids = model.generate(input_values=feats["input_values"],
                                 attention_mask=feats["attention_mask"],
                                 max_length=MAX_GEN, num_beams=beams)
        for i, text in zip(idx, tok.batch_decode(ids, skip_special_tokens=True)):
            hyps[i] = text
    return hyps

