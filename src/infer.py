"""Transcribe audio files with an ArTST model.

Example
  python src/infer.py --model artst-egy-best --beams 4 recording1.wav recording2.mp3
"""
import argparse
import os
import sys

import torch
from transformers import SpeechT5ForSpeechToText, SpeechT5Processor

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import load_audio, transcribe  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("audio", nargs="+", help="audio file(s)")
    ap.add_argument("--model", default="artst-egy-best", help="model path or HF id")
    ap.add_argument("--beams", type=int, default=4, help="1 = greedy decoding")
    args = ap.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    processor = SpeechT5Processor.from_pretrained(args.model)
    model = SpeechT5ForSpeechToText.from_pretrained(args.model).to(device)
    wavs = [load_audio(p) for p in args.audio]
    for path, text in zip(args.audio, transcribe(model, processor, wavs, beams=args.beams, device=device)):
        print(f"{path}\t{text}")


if __name__ == "__main__":
    main()

