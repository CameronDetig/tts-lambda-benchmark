"""Extensible, lazy-loading CPU runner registry for lightweight TTS models."""

from __future__ import annotations

import base64
import io
import os
import tempfile
import time
import wave
from abc import ABC, abstractmethod
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Callable

import numpy as np
import soundfile as sf
from huggingface_hub import hf_hub_download

CACHE_DIR = Path(__file__).resolve().parent.parent / ".models_cache"
CACHE_DIR.mkdir(parents=True, exist_ok=True)


@dataclass
class SynthesisResult:
    """Result payload returned by a TTS synthesis run."""

    model_id: str
    voice: str
    cold_loaded: bool
    load_time_s: float
    inference_time_s: float
    audio_duration_s: float
    rtf: float
    sample_rate: int
    audio_base64: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def wav_bytes_from_array(samples: np.ndarray, sample_rate: int) -> tuple[bytes, float]:
    """Encode a float/int numpy array as WAV bytes and return (bytes, duration_s)."""
    arr = np.asarray(samples, dtype=np.float32).squeeze()
    if arr.ndim > 1:
        arr = arr[0]
    buf = io.BytesIO()
    sf.write(buf, arr, sample_rate, format="WAV", subtype="PCM_16")
    duration_s = float(len(arr)) / float(sample_rate) if sample_rate > 0 else 0.0
    return buf.getvalue(), duration_s


class BaseTTSRunner(ABC):
    """Interface for pluggable TTS model runners.

    To add a new model:
    1. Add its metadata to `MODEL_CATALOG` in `backend/models_catalog.py`.
    2. Subclass `BaseTTSRunner`, implement `load()` and `synthesize_wav_bytes()`,
       and decorate with `@register_runner("<model_id>")`.
    """

    default_voice: str = "default"

    @abstractmethod
    def load(self) -> Any:
        """Load and return the underlying model/session object."""

    @abstractmethod
    def synthesize_wav_bytes(
        self, instance: Any, text: str, voice: str
    ) -> tuple[bytes, int, float]:
        """Return (wav_bytes, sample_rate, audio_duration_s)."""


_RUNNER_CLASSES: dict[str, type[BaseTTSRunner]] = {}


def register_runner(model_id: str) -> Callable[[type[BaseTTSRunner]], type[BaseTTSRunner]]:
    """Register a BaseTTSRunner subclass under a model_id."""

    def decorator(cls: type[BaseTTSRunner]) -> type[BaseTTSRunner]:
        _RUNNER_CLASSES[model_id] = cls
        return cls

    return decorator


@register_runner("piper")
class PiperRunner(BaseTTSRunner):
    default_voice = "en_US-lessac-medium"

    def load(self) -> Any:
        from piper_tts import PiperVoice

        onnx_path = hf_hub_download(
            repo_id="rhasspy/piper-voices",
            filename="en/en_US/lessac/medium/en_US-lessac-medium.onnx",
            cache_dir=str(CACHE_DIR),
        )
        json_path = hf_hub_download(
            repo_id="rhasspy/piper-voices",
            filename="en/en_US/lessac/medium/en_US-lessac-medium.onnx.json",
            cache_dir=str(CACHE_DIR),
        )
        return PiperVoice.load(onnx_path, config_path=json_path, use_cuda=False)

    def synthesize_wav_bytes(self, instance: Any, text: str, voice: str) -> tuple[bytes, int, float]:
        buf = io.BytesIO()
        with wave.open(buf, "wb") as wav_file:
            instance.synthesize_wav(text, wav_file)
        wav_bytes = buf.getvalue()
        buf.seek(0)
        with wave.open(buf, "rb") as wav_read:
            sample_rate = wav_read.getframerate()
            n_frames = wav_read.getnframes()
            duration_s = n_frames / float(sample_rate) if sample_rate else 0.0
        return wav_bytes, int(sample_rate), duration_s


@register_runner("kittentts-nano")
class KittenTTSRunner(BaseTTSRunner):
    default_voice = "expr-voice-2-f"

    def load(self) -> Any:
        from kittentts import KittenTTS

        return KittenTTS("KittenML/kitten-tts-nano-0.8-int8", cache_dir=str(CACHE_DIR))

    def synthesize_wav_bytes(self, instance: Any, text: str, voice: str) -> tuple[bytes, int, float]:
        samples = instance.generate(text, voice=voice)
        sample_rate = int(getattr(instance, "sample_rate", 24000))
        wav_bytes, duration_s = wav_bytes_from_array(samples, sample_rate)
        return wav_bytes, sample_rate, duration_s


@register_runner("supertonic")
class SupertonicRunner(BaseTTSRunner):
    default_voice = "M1"

    def load(self) -> Any:
        from supertonic import TTS as SupertonicTTS

        return SupertonicTTS(model="supertonic-2", auto_download=True)

    def synthesize_wav_bytes(self, instance: Any, text: str, voice: str) -> tuple[bytes, int, float]:
        style = instance.get_voice_style(voice_name=voice)
        wav, _ = instance.synthesize(text, voice_style=style, lang="en")
        sample_rate = int(getattr(instance, "sample_rate", 44100))
        wav_bytes, duration_s = wav_bytes_from_array(wav, sample_rate)
        return wav_bytes, sample_rate, duration_s


@register_runner("kokoro")
class KokoroRunner(BaseTTSRunner):
    default_voice = "af_heart"

    def load(self) -> Any:
        from kokoro_onnx import Kokoro

        onnx_path = hf_hub_download(
            repo_id="fastrtc/kokoro-onnx",
            filename="kokoro-v1.0.onnx",
            cache_dir=str(CACHE_DIR),
        )
        voices_path = hf_hub_download(
            repo_id="fastrtc/kokoro-onnx",
            filename="voices-v1.0.bin",
            cache_dir=str(CACHE_DIR),
        )
        return Kokoro(onnx_path, voices_path)

    def synthesize_wav_bytes(self, instance: Any, text: str, voice: str) -> tuple[bytes, int, float]:
        samples, sample_rate = instance.create(text, voice=voice, speed=1.0, lang="en-us")
        wav_bytes, duration_s = wav_bytes_from_array(samples, int(sample_rate))
        return wav_bytes, int(sample_rate), duration_s


@register_runner("phonon")
class PhononRunner(BaseTTSRunner):
    default_voice = "default"

    def load(self) -> Any:
        import ptts

        return ptts.TTS("hf://gradium/phonon-31m-en", lang="en", quant="q8")

    def synthesize_wav_bytes(self, instance: Any, text: str, voice: str) -> tuple[bytes, int, float]:
        with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tmp:
            tmp_path = tmp.name
        try:
            instance.save(tmp_path, text)
            data, sample_rate = sf.read(tmp_path, dtype="float32")
            wav_bytes, duration_s = wav_bytes_from_array(data, int(sample_rate))
            return wav_bytes, int(sample_rate), duration_s
        finally:
            if os.path.exists(tmp_path):
                os.remove(tmp_path)


class RunnerRegistry:
    """Holds lazily initialized TTS model instances in memory."""

    def __init__(self) -> None:
        self._instances: dict[str, Any] = {}
        self._runners: dict[str, BaseTTSRunner] = {}

    def is_loaded(self, model_id: str) -> bool:
        return model_id in self._instances

    def _get_or_load(self, model_id: str) -> tuple[BaseTTSRunner, Any, bool, float]:
        if model_id not in _RUNNER_CLASSES:
            raise ValueError(f"Unknown model_id: {model_id}")

        runner = self._runners.setdefault(model_id, _RUNNER_CLASSES[model_id]())
        if model_id in self._instances:
            return runner, self._instances[model_id], False, 0.0

        t0 = time.perf_counter()
        instance = runner.load()
        load_time = time.perf_counter() - t0
        self._instances[model_id] = instance
        return runner, instance, True, load_time

    def synthesize(self, model_id: str, text: str, voice: str | None = None) -> SynthesisResult:
        """Run CPU synthesis for the requested model and return audio + timing metrics."""
        runner, instance, cold_loaded, load_time_s = self._get_or_load(model_id)
        chosen_voice = voice or runner.default_voice

        t_inf0 = time.perf_counter()
        wav_bytes, sample_rate, audio_duration_s = runner.synthesize_wav_bytes(
            instance, text, chosen_voice
        )
        inference_time_s = time.perf_counter() - t_inf0

        rtf = inference_time_s / audio_duration_s if audio_duration_s > 0 else 0.0
        audio_b64 = base64.b64encode(wav_bytes).decode("ascii")

        return SynthesisResult(
            model_id=model_id,
            voice=chosen_voice,
            cold_loaded=cold_loaded,
            load_time_s=round(load_time_s, 3),
            inference_time_s=round(inference_time_s, 3),
            audio_duration_s=round(audio_duration_s, 3),
            rtf=round(rtf, 3),
            sample_rate=int(sample_rate),
            audio_base64=audio_b64,
        )


REGISTRY = RunnerRegistry()
