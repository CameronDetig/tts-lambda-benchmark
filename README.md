# TTS Lambda Benchmark

Interactive local UI and CPU benchmark comparing lightweight, reputable, non-Chinese open-source Text-to-Speech (TTS) models from Hugging Face for **AWS Lambda** suitability.

**Live Static Comparison (GitHub Pages):** https://camerondetig.github.io/tts-lambda-benchmark/

## Included Models

- **Piper TTS (`rhasspy/piper-voices`)** — Open Home Foundation (Switzerland/US)
- **KittenTTS Nano (`KittenML/kitten-tts-nano-0.8-int8`)** — KittenML / Stellon Labs (US)
- **Supertonic (`Supertone/supertonic-2`)** — Supertone Inc. (South Korea)
- **Kokoro-82M (`hexgrad/Kokoro-82M`)** — hexgrad (Independent Open-Source)
- **Gradium Phonon 31M (`gradium/phonon-31m-en`)** — Gradium (France)

## Running Locally

```bash
cd /Users/cameron/Repositories/tts-lambda-benchmark
.venv/bin/uvicorn backend.app:app --host 127.0.0.1 --port 8000
```

Then open [http://127.0.0.1:8000](http://127.0.0.1:8000) in your browser.

- Enter any text (or click a preset), then click **Generate** on individual models or **Synthesize All Models**.
- The first run for each model downloads its weights from Hugging Face into `.models_cache/` and reports both **Cold Load** and **Inference** times alongside **Real-Time Factor (RTF)**.
- Click **Download Matrix CSV** to export the full comparison table + your measured local metrics to a spreadsheet.

## GitHub Pages (Static Comparison Mode)

The `docs/` directory contains `docs/index.html`, pre-rendered `.wav` samples for 3 preset prompts across all 5 models (`docs/audio/`), and their measured CPU metrics (`docs/data/manifest.json`).

To enable GitHub Pages:
1. Go to your repository **Settings → Pages**.
2. Under **Build and deployment**, set **Source** to **Deploy from a branch**, select `main` and `/docs`, and click **Save**.

When hosted on GitHub Pages, the UI automatically runs in **Static GitHub Pages Mode** and prompts visitors to clone and run the repo locally if they want to synthesize custom text.

To regenerate the static samples after adding a new model:
```bash
PYTHONPATH=. .venv/bin/python scripts/generate_static.py
```

## Adding a New Model

The benchmark is designed to be extensible without touching the UI or FastAPI routes:

1. Add a `TTSModelSpec` entry to `MODEL_CATALOG` in `backend/models_catalog.py` with the model's metadata and `id`.
2. Subclass `BaseTTSRunner` in `backend/runners.py` (implementing `load()` and `synthesize_wav_bytes()`) and decorate it with `@register_runner("<model_id>")`.
3. Restart the server—the new model will automatically appear in the comparison table, playback controls, and CSV export.
