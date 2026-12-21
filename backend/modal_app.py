"""Modal entry point for the FastAPI inference service.

Deploy only after local verification:
  source ../.modal-venv/bin/activate
  python -m modal deploy modal_app.py
"""
from pathlib import Path

import modal

ROOT = Path(__file__).parent
app = modal.App("egyptian-arabic-asr")
model_cache = modal.Volume.from_name("egyptian-asr-hf-cache", create_if_missing=True)

image = (
    modal.Image.debian_slim(python_version="3.12")
    .apt_install("ffmpeg")
    .uv_pip_install(
        "fastapi[standard]==0.115.6",
        "python-multipart==0.0.20",
        "transformers==5.20.2",
        "torch==2.9.0",
        "sentencepiece==0.2.3",
        "librosa==1.0.1",
        "soundfile==0.14.0",
        "numpy==2.3.0",
    )
    .add_local_dir(ROOT / "app", remote_path="/root/app", copy=True)
    .workdir("/root")
    .env({
        "HF_HOME": "/root/.cache/huggingface",
        "WHISPER_MODEL_ID": "/root/.cache/huggingface/whisper-small-egyptian-masc",
        "CORS_ORIGINS": "http://localhost:5173,https://artst-egyptian-asr.vercel.app",
    })
)

@app.function(
    image=image,
    gpu="T4",
    timeout=300,
    scaledown_window=120,
    volumes={"/root/.cache/huggingface": model_cache},
    env={
        "CORS_ORIGINS": "http://localhost:5173,https://artst-egyptian-asr.vercel.app",
        "WHISPER_MODEL_ID": "/root/.cache/huggingface/whisper-small-egyptian-masc",
    },
)
@modal.asgi_app()
def fastapi_app():
    from app.main import app as api

    return api
