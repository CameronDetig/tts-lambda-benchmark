"""Structured metadata catalog for the lightweight TTS comparison matrix."""

from __future__ import annotations

from dataclasses import asdict, dataclass


@dataclass(frozen=True)
class TTSModelSpec:
    """Metadata describing a lightweight open-source TTS model."""

    id: str
    name: str
    hf_repo: str
    origin: str
    params: str
    disk_size: str
    cpu_rtf: str
    quality: str
    license: str
    lambda_packaging: str
    streaming: str
    default_voice: str
    voices: list[str]
    notes: str


MODEL_CATALOG: list[TTSModelSpec] = [
    TTSModelSpec(
        id="piper",
        name="Piper TTS (Lessac Medium)",
        hf_repo="rhasspy/piper-voices",
        origin="Open Home Foundation (Switzerland/US, Non-Profit)",
        params="~15M (VITS)",
        disk_size="~63 MB (.onnx + .json)",
        cpu_rtf="~0.05–0.10 (10–20× real-time)",
        quality="Decent (clear, slightly robotic)",
        license="MIT / GPL-3.0 (code); Per-voice (check MODEL_CARD)",
        lambda_packaging="Zip / Layer (<250 MB) or Container",
        streaming="Per-sentence",
        default_voice="en_US-lessac-medium",
        voices=["en_US-lessac-medium"],
        notes="Fastest cold start and lowest RAM footprint. Battle-tested in production.",
    ),
    TTSModelSpec(
        id="kittentts-nano",
        name="KittenTTS Nano (v0.8 INT8)",
        hf_repo="KittenML/kitten-tts-nano-0.8-int8",
        origin="KittenML / Stellon Labs (US, San Francisco)",
        params="~15M",
        disk_size="~25 MB (INT8 ONNX)",
        cpu_rtf="~0.08–0.15 (Single-thread CPU)",
        quality="Decent (impressive for <25 MB)",
        license="Apache 2.0",
        lambda_packaging="Zip / Layer (<250 MB) or Container",
        streaming="Utterance",
        default_voice="expr-voice-2-f",
        voices=["expr-voice-2-f", "expr-voice-2-m", "expr-voice-3-f", "expr-voice-3-m"],
        notes="Smallest overall footprint (~40–50 MB peak RAM). Clean Apache 2.0 license.",
    ),
    TTSModelSpec(
        id="supertonic",
        name="Supertonic (Supertone)",
        hf_repo="Supertone/supertonic-2",
        origin="Supertone Inc. (South Korea, HYBE)",
        params="~66M",
        disk_size="~400 MB (ONNX)",
        cpu_rtf="~0.10–0.25 (Flow-matching ONNX)",
        quality="High (natural, expressive)",
        license="MIT",
        lambda_packaging="Container Image (10 GB max)",
        streaming="Utterance / Chunked",
        default_voice="M1",
        voices=["M1", "M2", "F1", "F2"],
        notes="Very fast flow-matching ONNX model; supports 5 languages (v2) / 31 (v3).",
    ),
    TTSModelSpec(
        id="kokoro",
        name="Kokoro-82M (ONNX v1.0)",
        hf_repo="hexgrad/Kokoro-82M",
        origin="hexgrad (Independent Open-Source)",
        params="82M",
        disk_size="~350 MB (ONNX + voices.bin)",
        cpu_rtf="~0.50–0.60 (1 vCPU; faster multi-vCPU)",
        quality="Best in class (near-audiobook)",
        license="Apache 2.0",
        lambda_packaging="Container Image (10 GB max)",
        streaming="Utterance / Chunked",
        default_voice="af_heart",
        voices=["af_heart", "af_bella", "am_michael", "bf_emma", "bm_george"],
        notes="Best speech quality and text normalization (numbers, dates) in <100M tier.",
    ),
    TTSModelSpec(
        id="phonon",
        name="Gradium Phonon (31M EN)",
        hf_repo="gradium/phonon-31m-en",
        origin="Gradium (France, Kyutai spin-off)",
        params="31M",
        disk_size="~35–60 MB (q8)",
        cpu_rtf="<0.10 (Ultra-low TTFA)",
        quality="Good (conversational)",
        license="Apache 2.0 (31m-en); 40m+ is CC-BY-NC",
        lambda_packaging="Container Image (Rust runtime)",
        streaming="Frame-level streaming",
        default_voice="default",
        voices=["default"],
        notes="Engineered for ultra-low time-to-first-audio in real-time voice agents.",
    ),
]


def get_catalog_dicts() -> list[dict]:
    """Return the model catalog as JSON-serializable dictionaries."""
    return [asdict(spec) for spec in MODEL_CATALOG]
