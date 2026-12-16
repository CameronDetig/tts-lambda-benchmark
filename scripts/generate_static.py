"""Generate static GitHub Pages assets (catalog, pre-rendered WAVs, and manifest)."""

from __future__ import annotations

import base64
import json
from pathlib import Path

from backend.models_catalog import get_catalog_dicts
from backend.runners import REGISTRY

ROOT_DIR = Path(__file__).resolve().parent.parent
DOCS_DIR = ROOT_DIR / "docs"
DATA_DIR = DOCS_DIR / "data"
AUDIO_DIR = DOCS_DIR / "audio"

PRESETS = [
    {
        "id": "numbers_dates",
        "label": "Numbers & Dates",
        "text": "Hello! On Tuesday, December 16th, 2026, our AWS Lambda function synthesized 42 requests in under 150 milliseconds.",
    },
    {
        "id": "conversational",
        "label": "Conversational",
        "text": "Welcome back! Your order number 8492 is out for delivery and should arrive by 3:30 PM.",
    },
    {
        "id": "technical",
        "label": "Technical",
        "text": "ONNX Runtime executes quantized neural networks efficiently on serverless CPU architectures.",
    },
]


def main() -> None:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    AUDIO_DIR.mkdir(parents=True, exist_ok=True)

    catalog = get_catalog_dicts()
    (DATA_DIR / "catalog.json").write_text(
        json.dumps({"models": catalog}, indent=2), encoding="utf-8"
    )

    manifest: dict = {"presets": PRESETS, "samples": {}}

    for preset in PRESETS:
        pid = preset["id"]
        preset_dir = AUDIO_DIR / pid
        preset_dir.mkdir(parents=True, exist_ok=True)
        manifest["samples"][pid] = {}

        for spec in catalog:
            mid = spec["id"]
            print(f"[{pid}] Synthesizing {mid}...")
            try:
                res = REGISTRY.synthesize(mid, preset["text"], spec["default_voice"])
                wav_path = preset_dir / f"{mid}.wav"
                wav_path.write_bytes(base64.b64decode(res.audio_base64))
                manifest["samples"][pid][mid] = {
                    "audio_url": f"audio/{pid}/{mid}.wav",
                    "voice": res.voice,
                    "cold_loaded": res.cold_loaded,
                    "load_time_s": res.load_time_s,
                    "inference_time_s": res.inference_time_s,
                    "audio_duration_s": res.audio_duration_s,
                    "rtf": res.rtf,
                    "sample_rate": res.sample_rate,
                }
                print(
                    f"  OK: infer={res.inference_time_s}s, dur={res.audio_duration_s}s, rtf={res.rtf}"
                )
            except Exception as exc:
                print(f"  ERROR ({mid}): {type(exc).__name__}: {exc}")
                manifest["samples"][pid][mid] = {"error": f"{type(exc).__name__}: {exc}"}

    (DATA_DIR / "manifest.json").write_text(
        json.dumps(manifest, indent=2), encoding="utf-8"
    )
    print(f"Wrote {DATA_DIR / 'catalog.json'} and {DATA_DIR / 'manifest.json'}")


if __name__ == "__main__":
    main()
