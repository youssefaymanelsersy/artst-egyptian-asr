"""Evaluate an ASR model (WER/CER) and write a detailed error analysis.

Mode 1 - transcribe and score (needs the model; GPU recommended):
  python src/evaluate.py --model artst-egy-best --data data --split test --beams 4 --out results/finetuned
  python src/evaluate.py --model MBZUAI/artst_asr_v2 --data data --split test --out results/baseline

Mode 2 - analyse existing predictions (CPU only, e.g. the CSV produced on Kaggle):
  python src/evaluate.py --predictions results/test_predictions.csv --hyp-col hyp_ft_beam4 --out results/analysis_ft
"""
import argparse
import json
import os
import re
import sys
from collections import Counter

import jiwer
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from normalize import normalize  # noqa: E402
from common import score  # noqa: E402


def group_scores(df, hyp_col, mask_fn, labels):
    """Corpus-level WER/CER for each subgroup defined by mask_fn(df) -> Series of labels."""
    out = {}
    groups = mask_fn(df)
    for g in labels:
        sub = df[groups == g]
        if len(sub):
            out[g] = {"clips": len(sub), **score(sub["text"].tolist(), sub[hyp_col].tolist())}
    return out


def error_report(df, hyp_col, out_dir, top=20):
    """Counts substitutions/deletions/insertions, most frequent confusions, subgroup WERs, worst clips."""
    refs = [normalize(x) for x in df["text"]]
    hyps = [normalize(str(x)) for x in df[hyp_col].fillna("")]
    o = jiwer.process_words(refs, hyps)

    subs, dels, ins = Counter(), Counter(), Counter()
    for align, r, h in zip(o.alignments, o.references, o.hypotheses):
        for c in align:
            if c.type == "substitute":
                for k in range(c.ref_end_idx - c.ref_start_idx):
                    subs[(r[c.ref_start_idx + k], h[c.hyp_start_idx + k])] += 1
            elif c.type == "delete":
                dels.update(r[c.ref_start_idx:c.ref_end_idx])
            elif c.type == "insert":
                ins.update(h[c.hyp_start_idx:c.hyp_end_idx])

    df = df.copy()
    df["utt_wer"] = [100 * jiwer.wer(r, h) for r, h in zip(refs, hyps)]
    by_duration = group_scores(
        df, hyp_col,
        lambda d: pd.cut(d["duration"], [0, 10, 20, 31], labels=["<10s", "10-20s", "20-30s"]).astype(str),
        ["<10s", "10-20s", "20-30s"])
    by_codeswitch = group_scores(
        df, hyp_col,
        lambda d: d["text"].apply(lambda t: "code-switched" if re.search("[a-z]", str(t)) else "Arabic only"),
        ["Arabic only", "code-switched"])

    summary = {
        "overall": score(df["text"].tolist(), df[hyp_col].fillna("").tolist()),
        "error_counts": {"substitutions": o.substitutions, "deletions": o.deletions,
                         "insertions": o.insertions, "reference_words": sum(len(r) for r in o.references)},
        "by_duration": by_duration,
        "by_code_switching": by_codeswitch,
    }

    lines = [f"# Error analysis: `{hyp_col}`", "",
             f"**WER {summary['overall']['wer']}% | CER {summary['overall']['cer']}%** on {len(df)} clips", "",
             "| Error type | Count |", "|---|---|"]
    lines += [f"| {k} | {v} |" for k, v in summary["error_counts"].items()]
    for title, grp in [("By clip duration", by_duration), ("By code-switching", by_codeswitch)]:
        lines += ["", f"## {title}", "", "| Group | Clips | WER | CER |", "|---|---|---|---|"]
        lines += [f"| {g} | {v['clips']} | {v['wer']} | {v['cer']} |" for g, v in grp.items()]
    lines += ["", f"## Top {top} substitutions (reference → hypothesis)", "", "| Ref | Hyp | Count |", "|---|---|---|"]
    lines += [f"| {r} | {h} | {n} |" for (r, h), n in subs.most_common(top)]
    lines += ["", f"## Top {top} deleted words", ""] + [f"- {w} ({n})" for w, n in dels.most_common(top)]
    lines += ["", f"## Top {top} inserted words", ""] + [f"- {w} ({n})" for w, n in ins.most_common(top)]
    lines += ["", "## 10 worst clips", ""]
    for _, r in df.sort_values("utt_wer", ascending=False).head(10).iterrows():
        lines += [f"- **{r['utt_wer']:.0f}% WER** ({r['duration']:.1f}s)",
                  f"  - REF: {normalize(r['text'])}", f"  - HYP: {normalize(str(r[hyp_col]))}"]

    os.makedirs(out_dir, exist_ok=True)
    with open(f"{out_dir}/metrics.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)
    with open(f"{out_dir}/error_report.md", "w", encoding="utf-8") as f:
        f.write("\n".join(lines))
    df.to_csv(f"{out_dir}/predictions.csv", index=False)
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    print(f"Wrote {out_dir}/metrics.json, error_report.md, predictions.csv")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", required=True, help="output directory for metrics/report")
    ap.add_argument("--model", help="model path or HF id (mode 1)")
    ap.add_argument("--data", help="data directory with manifests/ and audio/ (mode 1)")
    ap.add_argument("--split", default="test")
    ap.add_argument("--beams", type=int, default=4)
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--predictions", help="existing predictions CSV (mode 2)")
    ap.add_argument("--hyp-col", default="hyp", help="hypothesis column in the predictions CSV")
    args = ap.parse_args()

    if args.predictions:
        df = pd.read_csv(args.predictions)
        error_report(df, args.hyp_col, args.out)
        return

    import torch
    from transformers import SpeechT5ForSpeechToText, SpeechT5Processor
    from common import load_audio, transcribe

    device = "cuda" if torch.cuda.is_available() else "cpu"
    processor = SpeechT5Processor.from_pretrained(args.model)
    model = SpeechT5ForSpeechToText.from_pretrained(args.model).to(device)
    df = pd.read_csv(f"{args.data}/manifests/{args.split}.csv")
    wavs = [load_audio(os.path.join(args.data, p)) for p in df["path"]]
    df["hyp"] = transcribe(model, processor, wavs, beams=args.beams,
                           batch_size=args.batch_size, device=device)
    error_report(df, "hyp", args.out)


if __name__ == "__main__":
    main()

