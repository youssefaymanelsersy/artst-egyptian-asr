"""Gradio demo: Egyptian Arabic ASR with ArTST v2 (baseline vs. our fine-tuned model)."""
import os
import numpy as np
import torch
import librosa
import gradio as gr
from transformers import SpeechT5ForSpeechToText, SpeechT5Processor

MODELS = {
    "ArTST v2 fine-tuned on Egyptian (ours)": os.environ.get("FT_MODEL", "./artst-egy-best"),
    "ArTST v2 zero-shot baseline (MGB-2)": "MBZUAI/artst_asr_v2",
}
SR = 16000
CHUNK = 25 * SR            # long recordings are split into 25 s chunks
MAX_GEN = 550              # char-level tokenizer needs long outputs
device = "cuda" if torch.cuda.is_available() else "cpu"
_cache = {}


def load(name):
    """Load (and cache) processor + model for the selected entry."""
    if name not in _cache:
        path = MODELS[name]
        proc = SpeechT5Processor.from_pretrained(path)
        model = SpeechT5ForSpeechToText.from_pretrained(path).to(device).eval()
        _cache[name] = (proc, model)
    return _cache[name]


@torch.no_grad()
def decode_chunk(proc, model, chunk, beams):
    """Return (n-best texts, normalized decoding scores for each).

    Scores rank hypotheses produced by this model; they are not calibrated
    probabilities and must not be interpreted as confidence.
    """
    inputs = proc(audio=chunk, sampling_rate=SR, return_tensors="pt").to(device)
    n_best = min(3, beams)
    out = model.generate(**inputs, max_length=MAX_GEN, num_beams=beams,
                         num_return_sequences=n_best,
                         output_scores=True, return_dict_in_generate=True)
    texts = proc.batch_decode(out.sequences, skip_special_tokens=True)
    if beams > 1:
        confs = out.sequences_scores.exp().tolist()   # geometric-mean token probability
    else:
        ts = model.compute_transition_scores(out.sequences, out.scores, normalize_logits=True)
        confs = [ts[0].exp().mean().item()]
    return texts, confs


def transcribe(audio_path, model_name, beams):
    if audio_path is None:
        return "Please upload or record audio.", "", ""
    wav, _ = librosa.load(audio_path, sr=SR, mono=True)
    proc, model = load(model_name)
    beams = int(beams)

    pieces, confs, alts = [], [], None
    chunks = [wav[s:s + CHUNK] for s in range(0, len(wav), CHUNK)]
    chunks = [c for c in chunks if len(c) >= SR // 2] or [wav]
    for c in chunks:
        texts, cs = decode_chunk(proc, model, c, beams)
        pieces.append(texts[0])
        confs.append(cs[0])
        if len(chunks) == 1:
            alts = list(zip(texts, cs))

    transcript = " ".join(pieces).strip()
    conf_txt = f"{float(np.mean(confs)):.3f} (normalized decoding score; not calibrated confidence) | " \
               f"{len(wav) / SR:.1f} s audio | decoding: {'greedy' if beams == 1 else f'beam {beams}'}"
    if alts and len(alts) > 1:
        alt_txt = "\n".join(f"{i + 1}. (score {c:.3f}) {t}" for i, (t, c) in enumerate(alts))
    elif alts:
        alt_txt = "Use beam size ≥ 2 to see alternative hypotheses."
    else:
        alt_txt = "Alternatives are shown for clips up to 25 s."
    return transcript, conf_txt, alt_txt


with gr.Blocks(title="Egyptian Arabic ASR — ArTST") as demo:
    gr.Markdown("## Egyptian Arabic Speech Recognition\n"
                "ArTST v2 (Djanibekov et al., ACL 2025) fine-tuned on ~10 h of Egyptian speech "
                "(MGB-3 + Egyptian-dialect data). Upload a file or record from the microphone.")
    with gr.Row():
        audio = gr.Audio(sources=["upload", "microphone"], type="filepath", label="Audio")
        with gr.Column():
            model_dd = gr.Dropdown(list(MODELS), value=list(MODELS)[0], label="Model")
            beams = gr.Slider(1, 8, value=4, step=1, label="Beam size (1 = greedy)")
            btn = gr.Button("Transcribe", variant="primary")
    out_text = gr.Textbox(label="Transcript", rtl=True, lines=4)
    out_conf = gr.Textbox(label="Decoding score (not calibrated confidence)")
    out_alts = gr.Textbox(label="Alternative hypotheses (n-best)", rtl=True, lines=4)
    btn.click(transcribe, [audio, model_dd, beams], [out_text, out_conf, out_alts])

if __name__ == "__main__":
    demo.launch()
