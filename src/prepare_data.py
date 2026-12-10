"""Build the Egyptian Arabic ASR dataset: audio files + train/dev/test manifests.

Sources
  * MGB-3 Egyptian broadcast speech (MightyStudent/Egyptian-ASR-MGB-3), clips stored in video order.
    Split by contiguous blocks with buffer gaps, so no video appears in two splits.
  * Egyptian-dialect-100k (ismailelsayedeltanja/Egyptian-dialect-100k): ~4 h top-up, TRAIN ONLY.

Example
  python src/prepare_data.py --out data --topup-hours 4
"""
import argparse
import csv
import io
import os
import sys
from collections import Counter, defaultdict

import librosa
import numpy as np
import soundfile as sf
from datasets import Audio, load_dataset
from transformers import SpeechT5Tokenizer

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from normalize import normalize  # noqa: E402

SR = 16000


def decode_audio(a):
    """HF Audio(decode=False) entry -> mono float32 waveform at 16 kHz."""
    wav, sr = sf.read(io.BytesIO(a["bytes"])) if a.get("bytes") else sf.read(a["path"])
    if wav.ndim > 1:
        wav = wav.mean(axis=1)
    if sr != SR:
        wav = librosa.resample(wav, orig_sr=sr, target_sr=SR)
    return wav.astype(np.float32)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default="data", help="output directory")
    ap.add_argument("--model", default="MBZUAI/artst_asr_v2", help="tokenizer used to reject unknown characters")
    ap.add_argument("--topup-hours", type=float, default=4.0)
    ap.add_argument("--dev-clips", type=int, default=116)
    ap.add_argument("--test-clips", type=int, default=116)
    ap.add_argument("--buffer", type=int, default=25, help="clips dropped between splits (~1 video)")
    ap.add_argument("--min-dur", type=float, default=1.0)
    ap.add_argument("--max-dur", type=float, default=30.5)
    ap.add_argument("--max-chars", type=int, default=550)
    args = ap.parse_args()

    os.makedirs(f"{args.out}/audio", exist_ok=True)
    os.makedirs(f"{args.out}/manifests", exist_ok=True)
    tok = SpeechT5Tokenizer.from_pretrained(args.model)
    unk = tok.unk_token_id
    char_ok = {}
    rows, dropped, bad_chars = [], Counter(), Counter()

    def add(wav, text_raw, split, source, uid):
        """Filter one clip; if kept, save audio and record a manifest row. Returns seconds kept."""
        text = normalize(text_raw)
        dur = len(wav) / SR
        if not text or not (args.min_dur <= dur <= args.max_dur) or len(text) > args.max_chars:
            dropped[f"{split}:length/empty"] += 1
            return 0.0
        for c in set(text) - {" "}:
            if c not in char_ok:
                char_ok[c] = unk not in tok(c, add_special_tokens=False).input_ids
        bad = {c for c in set(text) - {" "} if not char_ok[c]}
        if bad:
            dropped[f"{split}:unk_chars"] += 1
            bad_chars.update(bad)
            return 0.0
        sf.write(f"{args.out}/audio/{uid}.wav", wav, SR, subtype="PCM_16")
        rows.append({"path": f"audio/{uid}.wav", "duration": round(dur, 3), "text": text,
                     "text_raw": text_raw.replace("\n", " "), "source": source, "split": split})
        return dur

    # MGB-3: contiguous block split (train | buffer | dev | buffer | test)
    mgb = load_dataset("MightyStudent/Egyptian-ASR-MGB-3", split="train").cast_column("audio", Audio(decode=False))
    n, b = len(mgb), args.buffer
    splits = {
        "test": range(n - args.test_clips, n),
        "dev": range(n - args.test_clips - b - args.dev_clips, n - args.test_clips - b),
        "train": range(0, n - args.test_clips - b - args.dev_clips - b),
    }
    for split, idxs in splits.items():
        for i in idxs:
            ex = mgb[i]
            add(decode_audio(ex["audio"]), ex["sentence"], split, "mgb3", f"mgb3_{i:05d}")

    # Top-up: Egyptian-dialect-100k, training split only
    top = load_dataset("ismailelsayedeltanja/Egyptian-dialect-100k", split="train",
                       streaming=True).cast_column("audio", Audio(decode=False))
    kept = 0.0
    for j, ex in enumerate(top):
        if kept >= args.topup_hours * 3600:
            break
        kept += add(decode_audio(ex["audio"]), ex["text"], "train", ex["dataset_source"], f"egy100k_{j:06d}")

    fields = ["path", "duration", "text", "text_raw", "source", "split"]
    for split in ["train", "dev", "test"]:
        with open(f"{args.out}/manifests/{split}.csv", "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=fields)
            w.writeheader()
            w.writerows(r for r in rows if r["split"] == split)

    summary = defaultdict(lambda: [0, 0.0])
    for r in rows:
        summary[(r["split"], r["source"])][0] += 1
        summary[(r["split"], r["source"])][1] += r["duration"] / 3600
    for (split, src), (cnt, hrs) in sorted(summary.items()):
        print(f"{split:5s} | {src:45s} | {cnt:5d} clips | {hrs:5.2f} h")
    print(f"TOTAL: {len(rows)} clips | {sum(r['duration'] for r in rows) / 3600:.2f} h")
    print("Dropped:", dict(dropped), "| Unknown chars:", bad_chars.most_common(20))


if __name__ == "__main__":
    main()

