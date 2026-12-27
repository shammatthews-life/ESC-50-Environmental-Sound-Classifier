from __future__ import annotations

import os
import tempfile
from pathlib import Path
from typing import Annotated

import joblib
import numpy as np
import torch
import uvicorn
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import HTMLResponse, JSONResponse

from esc50.data import (
    CNN_SAMPLE_RATE,
    PANN_SAMPLE_RATE,
    read_metadata,
    read_wave,
)
from esc50.models import create_model
from esc50.training import mfcc_vector


PROJECT_ROOT = Path(__file__).resolve().parent
OUTPUT_DIR = PROJECT_ROOT / "outputs"
DATA_DIR = PROJECT_ROOT / "data"
PANN_CHECKPOINT = DATA_DIR / "checkpoints" / "Cnn14_mAP_0.431.pth"

app = FastAPI(
    title="ESC-50 Environmental Sound Classifier",
    description="Upload or record a sound and compare model predictions.",
)

_models: dict[str, object] = {}
_classes: list[str] | None = None


def load_classes() -> list[str]:
    global _classes
    if _classes is not None:
        return _classes

    dataset_root = DATA_DIR / "ESC-50-master"
    if (dataset_root / "meta" / "esc50.csv").is_file():
        _, classes = read_metadata(dataset_root)
    else:
        metadata = DATA_DIR / "ESC-50-master" / "meta" / "esc50.csv"
        if metadata.is_file():
            import csv

            with metadata.open("r", newline="", encoding="utf-8") as file:
                rows = list(csv.DictReader(file))
            classes = sorted({row["category"] for row in rows})
        else:
            classes = [f"class_{index}" for index in range(50)]
    _classes = classes
    return classes


def load_model(model_name: str):
    if model_name in _models:
        return _models[model_name]

    classes = load_classes()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    if model_name == "mfcc":
        checkpoint = OUTPUT_DIR / "mfcc_clean_snr10_fold_1.joblib"
        if not checkpoint.is_file():
            raise HTTPException(
                status_code=503,
                detail="MFCC checkpoint is not included. Train fold 1 first.",
            )
        bundle = joblib.load(checkpoint)
        _models[model_name] = {
            "bundle": bundle,
            "device": device,
        }
        return _models[model_name]

    if model_name not in {"cnn", "panns"}:
        raise HTTPException(status_code=400, detail=f"Unknown model: {model_name}")

    checkpoint = OUTPUT_DIR / f"{model_name}_aug_white_snr10_fold_1.pt"
    if not checkpoint.is_file():
        raise HTTPException(
            status_code=503,
            detail=f"{model_name.upper()} fold 1 checkpoint is unavailable.",
        )

    state = torch.load(checkpoint, map_location=device, weights_only=True)
    model = create_model(
        model_name,
        len(classes),
        device,
        PANN_CHECKPOINT,
        initialize_panns=model_name == "panns",
    )
    model.load_state_dict(state["state_dict"])
    model.eval()
    _models[model_name] = {
        "model": model,
        "device": device,
    }
    return _models[model_name]


def predict_mfcc(upload_path: Path) -> dict:
    loaded = load_model("mfcc")
    bundle = loaded["bundle"]
    classes = bundle["classes"]
    waveform = read_wave(upload_path, CNN_SAMPLE_RATE)
    features = mfcc_vector(waveform).reshape(1, -1)
    model = bundle["model"]
    predicted_index = int(model.predict(features)[0])
    return {
        "label": classes[predicted_index],
        "score": round(float(np.max(model.decision_function(features)[0])), 4),
        "score_type": "SVM decision score",
    }


def predict_neural(model_name: str, upload_path: Path) -> dict:
    loaded = load_model(model_name)
    model = loaded["model"]
    device = loaded["device"]
    sample_rate = PANN_SAMPLE_RATE if model_name == "panns" else CNN_SAMPLE_RATE
    waveform = torch.from_numpy(read_wave(upload_path, sample_rate)).unsqueeze(0)

    with torch.inference_mode():
        logits = model(waveform.to(device))
        probabilities = logits.softmax(dim=1)[0]

    predicted_index = int(probabilities.argmax().item())
    confidence = float(probabilities[predicted_index].item())
    classes = load_classes()
    top_count = min(5, len(probabilities))
    top_values, top_indices = torch.topk(probabilities, top_count)
    top = [
        {
            "label": classes[int(index)],
            "confidence": round(float(value), 4),
        }
        for value, index in zip(top_values, top_indices)
    ]
    return {
        "label": classes[predicted_index],
        "score": round(confidence, 4),
        "score_type": "Probability",
        "top": top,
    }


@app.get("/", response_class=HTMLResponse)
async def index() -> HTMLResponse:
    html = """
<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>ESC-50 Sound Classifier</title>
  <style>
    :root { color-scheme: dark; --accent: #5eead4; --panel: #172033; }
    body { margin: 0; font-family: Segoe UI, Arial, sans-serif; background: #0b1020; color: #f8fafc; }
    main { max-width: 860px; margin: 0 auto; padding: 32px 20px; }
    h1 { margin-top: 0; }
    .card { background: var(--panel); border: 1px solid #334155; border-radius: 16px; padding: 24px; }
    label { display: block; margin: 14px 0 6px; font-weight: 700; }
    input, select, button { width: 100%; box-sizing: border-box; padding: 12px; border-radius: 8px; }
    input, select { background: #0f172a; color: white; border: 1px solid #475569; }
    button { margin-top: 18px; border: 0; background: var(--accent); color: #082f49; font-weight: 800; cursor: pointer; }
    button:disabled { opacity: 0.6; cursor: wait; }
    #result { margin-top: 20px; white-space: pre-wrap; }
    .result-card { border-left: 5px solid var(--accent); padding: 14px; background: #0f172a; border-radius: 8px; }
    .tag { display: inline-block; margin: 4px 4px 4px 0; padding: 5px 9px; border-radius: 999px; background: #1e293b; }
  </style>
</head>
<body>
  <main>
    <h1>ESC-50 Environmental Sound Classifier</h1>
    <p>Upload a WAV, MP3, FLAC, or OGG sound. The app trims or pads it to five seconds and names one of 50 ESC-50 categories.</p>
    <div class="card">
      <form id="classifier">
        <label for="audio">Audio file</label>
        <input id="audio" name="audio" type="file" accept="audio/*" required>

        <label for="model">Model</label>
        <select id="model" name="model">
          <option value="panns">PANNs CNN14 - strongest measured model</option>
          <option value="cnn">Scratch log-mel CNN</option>
          <option value="mfcc">MFCC + SVM baseline</option>
        </select>

        <button id="submit" type="submit">Analyze sound</button>
      </form>
      <div id="result" aria-live="polite"></div>
    </div>
  </main>
  <script>
    const form = document.getElementById('classifier');
    const submit = document.getElementById('submit');
    const result = document.getElementById('result');
    form.addEventListener('submit', async (event) => {
      event.preventDefault();
      submit.disabled = true;
      result.textContent = 'Analyzing...';
      const body = new FormData(form);
      try {
        const response = await fetch('/predict', { method: 'POST', body });
        const data = await response.json();
        if (!response.ok) throw new Error(data.detail || 'Prediction failed');
        const top = data.top ? data.top.map(item =>
          '<span class="tag">' + item.label + ': ' + (item.confidence * 100).toFixed(1) + '%</span>'
        ).join('') : '';
        result.innerHTML = '<div class="result-card"><h2>' + data.label + '</h2>' +
          '<p>' + data.score_type + ': ' + (data.model === 'mfcc'
            ? data.score.toFixed(3)
            : (data.score * 100).toFixed(1) + '%') + '</p>' +
          top + '</div>';
      } catch (error) {
        result.textContent = error.message;
      } finally {
        submit.disabled = false;
      }
    });
  </script>
</body>
</html>
"""
    return HTMLResponse(html)


@app.post("/predict")
async def predict(
    audio: Annotated[UploadFile, File()],
    model: Annotated[str, Form()] = "panns",
) -> JSONResponse:
    suffix = Path(audio.filename or "sound.wav").suffix.lower() or ".wav"
    if suffix not in {".wav", ".mp3", ".flac", ".ogg", ".m4a", ".aac"}:
        raise HTTPException(status_code=400, detail="Unsupported audio format.")

    content = await audio.read()
    if len(content) > 25 * 1024 * 1024:
        raise HTTPException(status_code=413, detail="Audio file exceeds 25 MB.")
    if not content:
        raise HTTPException(status_code=400, detail="The uploaded file is empty.")

    with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as temporary:
        temporary.write(content)
        temporary_path = Path(temporary.name)

    try:
        if model == "mfcc":
            result = predict_mfcc(temporary_path)
        else:
            result = predict_neural(model, temporary_path)
        return JSONResponse({"model": model, **result})
    except HTTPException:
        raise
    except Exception as error:
        raise HTTPException(status_code=500, detail=f"Prediction failed: {error}") from error
    finally:
        temporary_path.unlink(missing_ok=True)


@app.get("/health")
async def health() -> dict:
    return {
        "status": "ok",
        "cuda": torch.cuda.is_available(),
        "device": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
    }


def main() -> None:
    host = os.getenv("HOST", "127.0.0.1")
    port = int(os.getenv("PORT", "8000"))
    uvicorn.run(app, host=host, port=port)


if __name__ == "__main__":
    main()