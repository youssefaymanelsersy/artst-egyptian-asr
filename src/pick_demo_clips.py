"""Find test clips where the fine-tuned model beats the baseline most, and save their audio for the demo.

Reads MGB-3 parquet files directly (no `datasets` dependency, works on Python 3.14).

Example
  python src/pick_demo_clips.py --predictions results/test_predictions_run2.csv --n 5 --out demo_clips
"""
import argparse
import glob
import io
import os
import sys

import jiwer
import librosa
import pandas as pd
import soundfile as sf
from huggingface_hub import snapshot_download

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from normalize import normalize  # noqa: E402

SR = 16000


def utt_wer(ref, hyp):
    return 100 * jiwer.wer(normalize(ref), normalize(str(hyp)))


def load_mgb3():
    """Download MGB-3 parquet shards and return one DataFrame in the same row order as training."""
    local = snapshot_download("MightyStudent/Egyptian-ASR-MGB-3", repo_type="dataset",
                              allow_patterns="data/*.parquet")
    files = sorted(glob.glob(f"{local}/data/*.parquet"))
    return pd.concat([pd.read_parquet(f) for f in files], ignore_index=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--predictions", required=True)
    ap.add_argument("--n", type=int, default=5)
    ap.add_argument("--max-dur", type=float, default=30.5)
    ap.add_argument("--out", default="demo_clips")
    args = ap.parse_args()

    df = pd.read_csv(args.predictions)
    df["wer_base"] = [utt_wer(r, h) for r, h in zip(df["text"], df["hyp_e0_beam4"])]
    df["wer_ft"] = [utt_wer(r, h) for r, h in zip(df["text"], df["hyp_ft_beam4"])]
    df["gain"] = df["wer_base"] - df["wer_ft"]
    best = df[df["duration"] <= args.max_dur].sort_values("gain", ascending=False).head(args.n)

    mgb = load_mgb3()
    print(f"MGB-3 rows: {len(mgb)} (expected 1159)")
    os.makedirs(args.out, exist_ok=True)

    for _, r in best.iterrows():
        idx = int(os.path.basename(r["path"]).split("_")[1].split(".")[0])   # audio/mgb3_01050.wav -> 1050
        row = mgb.iloc[idx]
        ok = normalize(row["sentence"]) == r["text"]                          # sanity check: same clip?
        wav, sr = sf.read(io.BytesIO(row["audio"]["bytes"]))
        if wav.ndim > 1:
            wav = wav.mean(axis=1)
        if sr != SR:
            wav = librosa.resample(wav, orig_sr=sr, target_sr=SR)
        name = f"{args.out}/demo_mgb3_{idx:05d}.wav"
        sf.write(name, wav, SR)
        print(f"\n{name}  ({r['duration']:.1f}s)  baseline WER {r['wer_base']:.0f}% -> fine-tuned {r['wer_ft']:.0f}%"
              f"  [{'match OK' if ok else 'TEXT MISMATCH - check'}]")
        print("  REF :", r["text"])
        print("  BASE:", normalize(str(r["hyp_e0_beam4"])))
        print("  FT  :", normalize(str(r["hyp_ft_beam4"])))


if __name__ == "__main__":
    main()
