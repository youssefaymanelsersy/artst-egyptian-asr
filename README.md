# Egyptian Arabic ASR — Fine-tuning ArTST v2

Implementation of **Djanibekov et al., "Dialectal Coverage and Generalization in Arabic Speech Recognition" (ACL 2025)** for Egyptian Arabic: the released ArTST v2 checkpoint is fine-tuned on ~10 h of Egyptian speech and evaluated on a held-out MGB-3 broadcast segment.

**Model weights:** https://huggingface.co/youssefayman1/artst-egyptian-asr

**To Test The Fine-tuned Models:** https://artst-egyptian-asr.vercel.app/

## Results (MGB-3 Egyptian test, 116 clips / 0.81 h, never seen in training)

| Model | Decoding | WER ↓ | CER ↓ |
|---|---|---|---|
| ArTST v2 (MGB-2, zero-shot) | greedy | 48.86 | 28.09 |
| ArTST v2 (MGB-2, zero-shot) | beam 4 | 44.13 | 23.90 |
| **Fine-tuned (ours)** | greedy | 40.46 | 19.20 |
| **Fine-tuned (ours)** | **beam 4** | **38.02** | **18.70** |

Fine-tuning reduces WER by **6.1–8.4 points** and CER by **5.2–8.9 points** at equal decoding settings.

![Test results](results/figures/test_results.png)

**Learning-rate ablation.** The paper's fine-tuning peak LR (6e-5) destabilized the already ASR-trained checkpoint (dev WER 92.6% after epoch 1) and early stopping ended training before the LR decay phase (test WER 43.78, beam 4). Halving the LR to 3e-5 and running the full schedule gave **38.02**.

![Dev curves](results/figures/dev_curves.png)

**Error analysis** (beam 4, `results/analysis_*`):
- Deletions fall **919 → 424 (−54%)**: the MSA-trained baseline skips Egyptian words it cannot map; the fine-tuned model transcribes them. Insertions rise 351 → 608 (occasional over-generation). Total word errors −14%.
- Code-switched Arabic–English clips: WER 54.53 → 42.93 (only 10 clips — indicative, not conclusive).
- Many remaining "errors" are spelling variants of the same word (e.g. لاعيبه / لعيبه, في / فيه). Egyptian Arabic has no standard orthography — the official MGB-3 evaluation uses four reference transcriptions for this reason. With one reference, WER overstates the real error; CER is more forgiving.

![Error types](results/figures/error_types.png)

> Results are not directly comparable to the paper's MGB-3 numbers (they use multi-reference WER and the full original test set; part of the original YouTube audio is no longer available).

## Architecture

ArTST v2 is a SpeechT5-style encoder–decoder (151M parameters):

```
raw waveform (16 kHz)
 → speech pre-net: convolutional feature encoder (frozen during fine-tuning), ~20 ms frames
 → 12-layer Transformer encoder
 → 6-layer Transformer decoder with cross-attention (text pre-net = character embeddings)
 → text post-net: linear + softmax over 114 characters (SentencePiece char model)
```
Training objective: cross-entropy on the next character. Decoding: greedy or beam search (max 550 characters).

## Data

| Split | Source | Clips | Hours |
|---|---|---|---|
| train | MGB-3 Egyptian (clips 0–876) | 877 | 6.09 |
| train | Egyptian-dialect-100k (top-up, 4 sub-sources) | 5,624 | 3.99 |
| dev | MGB-3 (clips 903–1018) | 116 | 0.77 |
| test | MGB-3 (clips 1043–1158) | 116 | 0.81 |
| **total** | | **6,733** | **11.66** |

- MGB-3 clips are stored in video order; splits are contiguous blocks separated by 25-clip buffers to **reduce source leakage**. The downloaded data has no reliable video/source ID, so complete video-level separation cannot be verified. Dev/test are pure MGB-3.
- Filters: 1–30.5 s, ≤550 characters, no characters outside the model vocabulary (176 clips dropped, mostly <1 s).
- Text normalization (`src/normalize.py`), applied to training targets and to **both** reference and hypothesis before scoring: remove diacritics and tatweel, أ/إ/آ → ا, ة → ه, ى → ي, lowercase Latin, remove punctuation.
- Training augmentation: random gain (p=0.5) and additive Gaussian noise at 15–30 dB SNR (p=0.3).

## Training setup

| | Value |
|---|---|
| Initial checkpoint | `MBZUAI/artst_asr_v2` (ArTST v2 fine-tuned on MGB-2) |
| Optimizer | AdamW (β = 0.9, 0.98), no weight decay |
| LR schedule | Tri-stage: 10% warm-up, 40% hold, 50% exponential decay to 5% of peak |
| Peak LR | 3e-5 |
| Batch | 2 × 8 gradient accumulation = 16 |
| Epochs | 6 (2,442 steps), dev WER every half epoch, best checkpoint kept |
| Other | fp16, length-grouped batching, frozen conv feature encoder |
| Hardware | 1× NVIDIA T4 (Kaggle), ~1.5 h |

## Repository

```
app.py                  Gradio demo (upload/record, baseline vs fine-tuned, beam size, n-best)
src/normalize.py        Arabic text normalization
src/common.py           audio loading, augmentation, dataset, batching, decoding, scoring
src/prepare_data.py     build audio + train/dev/test manifests from Hugging Face
src/train.py            fine-tuning
src/evaluate.py         WER/CER + error report (or analyse an existing predictions CSV)
src/infer.py            command-line transcription
src/pick_demo_clips.py  test clips where fine-tuning helped most
src/plot_results.py     figures
notebooks/              the Kaggle notebooks that produced the reported results
results/                metrics, predictions, training logs, error reports, figures
```

## Reproducibility

The reported run uses seed 42, the frozen configuration in `results/results_run2.json`,
and the saved per-clip predictions in `results/test_predictions_run2.csv`. Raw audio and
model weights are intentionally excluded from Git because of their size and source terms.

For a new run, `prepare_data.py` writes `data/manifests/provenance.json`, recording the
source dataset IDs, requested dataset revisions, preparation arguments, tokenizer ID, and
output split summary. Pass immutable Hugging Face commit IDs with `--mgb3-revision` and
`--topup-revision` when making a final archival run. The manifests contain stable clip IDs
(`mgb3:<row>` and `egy100k:<stream-row>`) so selected examples can be audited without
committing audio.

## Usage

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

**Demo** (download the model from Hugging Face into `./artst-egy-best`, or set `FT_MODEL`):
```bash
hf download youssefayman1/artst-egyptian-asr --local-dir artst-egy-best
python app.py            # http://127.0.0.1:7860
```

**Transcribe files:**
```bash
python src/infer.py --model artst-egy-best --beams 4 audio1.wav audio2.wav
```

**Reproduce:**
```bash
python src/prepare_data.py --out data --topup-hours 4          # data
python src/train.py --data data --out artst-egy-best           # fine-tuning (GPU)
python src/evaluate.py --model artst-egy-best --data data --split test --beams 4 --out results/finetuned
python src/evaluate.py --model MBZUAI/artst_asr_v2 --data data --split test --beams 4 --out results/baseline
```
Error analysis without a GPU, from saved predictions:
```bash
python src/evaluate.py --predictions results/test_predictions_run2.csv --hyp-col hyp_ft_beam4 --out results/analysis_finetuned
```

Tested on Kaggle (Python 3.13, T4 GPU) and Ubuntu (Python 3.14, CPU inference). `prepare_data.py` uses `datasets==3.6.0`, which needs Python ≤ 3.13.

## Limitations

- Single-reference WER penalizes valid Egyptian spelling variants.
- Test set is small (116 clips) and broadcast-only; no gender, age or regional breakdown is available for these clips.
- More insertions after fine-tuning (occasional repetition under greedy decoding).
- Training data mixes broadcast (MGB-3) and short read/web clips (top-up).
- Clip-order buffers reduce but do not prove video/source separation because reliable source IDs are unavailable.

## License

The fine-tuned weights inherit ArTST's **CC BY-NC 4.0** (non-commercial) license. Datasets are subject to their original terms.

## References

1. A. Djanibekov, H. O. Toyin, R. Alshalan, A. Alitr, H. Aldarmaki, "Dialectal Coverage and Generalization in Arabic Speech Recognition," ACL 2025.
2. H. Toyin, A. Djanibekov, A. Kulkarni, H. Aldarmaki, "ArTST: Arabic Text and Speech Transformer," ArabicNLP 2023.
3. J. Ao et al., "SpeechT5: Unified-Modal Encoder-Decoder Pre-Training for Spoken Language Processing," ACL 2022.
4. A. Ali, S. Vogel, S. Renals, "Speech Recognition Challenge in the Wild: Arabic MGB-3," IEEE ASRU 2017.
5. Egyptian-dialect-100k, Hugging Face dataset `ismailelsayedeltanja/Egyptian-dialect-100k`.

