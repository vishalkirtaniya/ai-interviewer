"""M11: the interviewer's voice. Kokoro runs on this machine; finished audio is cached by text."""

import hashlib
import importlib.util
import io
import logging
import os
import re
import threading
import wave
from pathlib import Path
from typing import Protocol

from ai_interviewer.config import settings
from ai_interviewer.logging_utils import log_call

log = logging.getLogger(__name__)

# The v1.0 voice files start with a language and gender: af/am American, bf/bm British
_ENGLISH_PREFIXES = {"af": "en-us", "am": "en-us", "bf": "en-gb", "bm": "en-gb"}
_FENCE = re.compile(r"```.*?```", re.DOTALL)
_INLINE_CODE = re.compile(r"`([^`]*)`")
_URL = re.compile(r"https?://\S+")


class Speaker(Protocol):
    voice: str  # for example "af_heart"
    name: str  # model, voice and speed together; part of the cache key

    def available(self) -> bool: ...

    def synthesize(self, text: str) -> bytes:  # returns a WAV file
        ...


def prepare_text(text: str) -> str:
    """Make question text pleasant to hear: no code blocks, markup or web addresses."""
    text = _FENCE.sub(" The code is on screen. ", text)
    text = _INLINE_CODE.sub(r"\1", text)
    text = _URL.sub(" a link ", text)
    text = re.sub(r"[*#]+", " ", text).replace("_", " ")
    return " ".join(text.split())


def to_wav(samples, sample_rate: int) -> bytes:
    """Mono 16-bit WAV, which every browser can play."""
    import numpy as np

    pcm = (np.clip(samples, -1.0, 1.0) * 32767).astype("<i2")
    buf = io.BytesIO()
    with wave.open(buf, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(sample_rate)
        w.writeframes(pcm.tobytes())
    return buf.getvalue()


class KokoroSpeaker:
    def __init__(self, model_path: Path, voices_path: Path, voice: str, speed: float):
        if voice[:2] not in _ENGLISH_PREFIXES:
            raise ValueError(
                f"voice '{voice}' is not an English voice (names start with af_, am_, bf_ or bm_)"
            )
        if not 0.5 <= speed <= 2.0:
            raise ValueError("speed must be between 0.5 and 2.0")
        self.model_path, self.voices_path = Path(model_path), Path(voices_path)
        self.voice, self.speed = voice, speed
        self.lang = _ENGLISH_PREFIXES[voice[:2]]
        self.name = f"kokoro:{self.model_path.name}:{voice}:{speed}"
        self._engine = None
        self._load_lock = threading.Lock()

    def available(self) -> bool:
        return (
            self.model_path.is_file()
            and self.voices_path.is_file()
            and importlib.util.find_spec("kokoro_onnx") is not None
        )

    def _load(self):
        with self._load_lock:  # the model is loaded once, on first use
            if self._engine is None:
                from kokoro_onnx import Kokoro

                self._engine = Kokoro(str(self.model_path), str(self.voices_path))
            return self._engine

    def voices(self) -> list[str]:
        return sorted(self._load().get_voices())

    def synthesize(self, text: str) -> bytes:
        samples, rate = self._load().create(
            text, voice=self.voice, speed=self.speed, lang=self.lang
        )
        return to_wav(samples, rate)


class Voice:
    """A speaker plus an on-disk cache, so a question is synthesized once and replays are free."""

    def __init__(self, speaker: Speaker, cache_dir: Path, max_chars: int):
        self.speaker, self.cache_dir, self.max_chars = speaker, Path(cache_dir), max_chars
        self._synth_lock = threading.Lock()  # synthesis is heavy, so one at a time

    @property
    def available(self) -> bool:
        return self.speaker.available()

    def _path(self, spoken: str) -> Path:
        key = hashlib.sha256(f"{self.speaker.name}\n{spoken}".encode()).hexdigest()[:32]
        return self.cache_dir / f"{key}.wav"

    @log_call
    def audio(self, text: str) -> bytes:
        spoken = prepare_text(text)
        if not spoken:
            raise ValueError("there is nothing to say")
        if len(spoken) > self.max_chars:
            raise ValueError(f"the text is longer than {self.max_chars} characters")
        path = self._path(spoken)
        try:
            return path.read_bytes()
        except FileNotFoundError:
            pass
        with self._synth_lock:
            if path.exists():  # another request finished it while this one waited
                return path.read_bytes()
            data = self.speaker.synthesize(spoken)
            self.cache_dir.mkdir(parents=True, exist_ok=True)
            tmp = path.with_suffix(f".{os.getpid()}.{threading.get_ident()}.tmp")
            tmp.write_bytes(data)
            os.replace(tmp, path)  # readers never see a half-written file
            return data

    def warm(self, text: str) -> None:
        """Prepare audio ahead of time. Never raises: it runs in the background."""
        try:
            self.audio(text)
        except Exception:
            log.warning("could not prepare audio ahead of time", exc_info=True)


def default_voice() -> Voice | None:
    if not settings.TTS_ENABLED:
        return None
    speaker = KokoroSpeaker(
        settings.TTS_DIR / settings.TTS_MODEL_FILE,
        settings.TTS_DIR / settings.TTS_VOICES_FILE,
        settings.TTS_VOICE,
        settings.TTS_SPEED,
    )
    return Voice(speaker, settings.TTS_CACHE_DIR, settings.TTS_MAX_CHARS)
