---
marp: true
theme: default
paginate: true
size: 16:9
style: |
  section { font-size: 26px; padding: 40px 60px; }
  h1 { color: #1f4e79; font-size: 40px; }
  table { font-size: 22px; }
  .small { font-size: 20px; color: #555; }
---

# Egyptian Arabic Speech Recognition
## Fine-tuning ArTST for the Egyptian dialect

Youssef Ayman · Karim Abdellatif — Speech Recognition System project, Phase 2

**Main paper:** Djanibekov et al., *Dialectal Coverage and Generalization in Arabic Speech Recognition*, ACL 2025
**Bonus:** Özyilmaz et al., *Overcoming Data Scarcity in Multi-Dialectal Arabic ASR via Whisper Fine-Tuning*, INTERSPEECH 2025

---

# Why these papers?

**ArTST (main)**
- Arabic-specialized speech–text model, not a generic multilingual one
- Studies dialects directly, Egyptian included
- Released checkpoints: pretraining took 4× A100 for 2–3 weeks, so we **fine-tune**
- Reports on **MGB-3**, the standard Egyptian benchmark

**Whisper-small (bonus)**
- Reproducible low-resource fine-tuning recipe, multilingual baseline

---

# Phase 1: key findings

| Finding | Evidence | What we did |
|---|---|---|
| Dialectal pretraining helps Egyptian | MGB-3 WER 37.1 → 33.2 (ArTST v1 → v2) | Start from ArTST **v2** |
| Joint multi-dialect training hurts Egyptian | 45.2 vs 36.4 WER (joint vs specialist) | Train an **Egyptian-only** model |
| Small Whisper struggles on Egyptian | 72% WER (low-resource setup) | Use it as the bonus comparison |
| Spelling variation inflates WER | Multi-reference scoring in MGB-3 | Normalize text, report CER too |

---

# Architecture: ArTST v2 (SpeechT5)

![w:1150](arch.png)

- Encoder–decoder Transformer, **151M parameters**, raw-waveform input
- Character-level output (114 symbols): any Egyptian spelling can be written
- Start: ArTST v2 fine-tuned on **MGB-2 (MSA news)** → adapt to Egyptian

---

# Data & preprocessing

![w:1150](pipeline.png)

| Split | Data | Hours |
|---|---|---|
| Train | MGB-3 (6.1 h) + Egyptian top-up (4.0 h) | 10.1 |
| Dev / Test | MGB-3 only, held-out videos | 0.77 / 0.81 |

<span class="small">Normalization on both sides before scoring: unify alef forms · taa marbuta → haa · alef maqsura → yaa · no diacritics · no punctuation</span>

---

# Training

![w:1000](../results/figures/dev_curves.png)

- AdamW, tri-stage LR, batch 16, 6 epochs, Kaggle T4 (~1.5 h), frozen feature encoder
- **Challenge:** the paper's LR (6e-5) broke the model (dev WER 92.6%) → halved to **3e-5**: **−5.8 test WER**

---

# Live demo

**Clip 1:** `demo_mgb3_01142` (4 s), baseline vs fine-tuned
**Clip 2:** `demo_mgb3_01152` (29 s), Egyptian grammar

| Said (Egyptian) | Baseline (MSA) | Fine-tuned |
|---|---|---|
| هيؤدي | سيؤدي | هيؤدي ✅ |
| ما بيبقاش | ما يبقي | ما بيبقاش ✅ |
| بيعتمد | يعتمد | بيعتمد ✅ |

<span class="small">Selected examples — overall numbers come from all 116 test clips.</span>

---

# Results (116 held-out MGB-3 clips)

![w:950](../results/figures/test_results.png)

**Beam 4: WER 44.1 → 38.0 · CER 23.9 → 18.7**

---

# Error analysis & challenges

![w:500](../results/figures/error_types.png)

- **Deletions −54%:** the baseline skipped Egyptian words; fine-tuned transcribes them
- Top "errors" are **spelling variants** of the same word, e.g. لاعيبه vs لعيبه
- This is why MGB-3 is officially scored against 4 reference transcriptions
- Code-switched clips: 54.5 → 42.9 WER (10 clips)

<span class="small">Challenges: no dialect labels in HF MASC · only 8 h of MGB-3 still online · GPU memory with 30 s clips · learning rate</span>

---

# Bonus: Whisper-small

Same 116 test clips, same normalization

| Model | Training data | WER | CER |
|---|---|---|---|
| ArTST v2, zero-shot | — | 44.13 | 23.90 |
| **ArTST v2, fine-tuned (ours)** | 10.1 h Egyptian | **38.02** | **18.70** |
| Whisper-small, fine-tuned | [DATA] | [X] | [Y] |

[One sentence: why one model does better]

---

# Conclusion

- Fine-tuning ArTST on ~10 h of Egyptian: **−6 to −8 WER, −5 to −9 CER**
- The model stops "translating" Egyptian into MSA
- **Limits:** single reference transcription, small test set, no gender/age labels
- **Future:** multi-reference scoring, more Egyptian data, language-model fusion

**Code:** github.com/youssefaymanelsersy/artst-egyptian-asr
**Model:** huggingface.co/youssefayman1/artst-egyptian-asr

# Questions?
