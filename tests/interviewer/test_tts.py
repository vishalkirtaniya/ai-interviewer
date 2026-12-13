import threading
import time
import wave
from io import BytesIO

import numpy as np
import pytest

from ai_interviewer.config import settings
from ai_interviewer.tts import KokoroSpeaker, Voice, prepare_text, to_wav


class FakeSpeaker:
    def __init__(self, voice="af_heart", available=True, fail=False, delay=0.0):
        self.voice, self.name = voice, f"fake:{voice}"
        self._available, self.fail, self.delay = available, fail, delay
        self.calls: list[str] = []

    def available(self):
        return self._available

    def synthesize(self, text):
        self.calls.append(text)
        time.sleep(self.delay)
        if self.fail:
            raise RuntimeError("engine crashed")
        return to_wav(np.full(len(text) * 50, 0.1, dtype="float32"), 24000)


def test_text_is_cleaned_for_speaking():
    text = "Explain `top_k` sampling.\n\n```python\nx = 1\n```\n**Why** does it matter? See https://example.com/a_b"
    assert prepare_text(text) == (
        "Explain top k sampling. The code is on screen. Why does it matter? See a link"
    )
    assert prepare_text("   \n ") == ""


def test_wav_is_mono_16_bit_at_the_given_rate():
    data = to_wav(np.linspace(-2, 2, 2400, dtype="float32"), 24000)  # out of range gets clipped
    with wave.open(BytesIO(data)) as w:
        assert (w.getnchannels(), w.getsampwidth(), w.getframerate(), w.getnframes()) == (
            1,
            2,
            24000,
            2400,
        )


def test_audio_is_made_once_then_served_from_the_cache(tmp_path):
    speaker = FakeSpeaker()
    voice = Voice(speaker, tmp_path / "cache", 800)
    first = voice.audio("Why does this work?")
    assert voice.audio("Why  does this\nwork?") == first  # same words once cleaned
    assert speaker.calls == ["Why does this work?"]
    assert [p.suffix for p in (tmp_path / "cache").iterdir()] == [".wav"]  # no temp files left


def test_a_different_voice_or_text_is_a_different_recording(tmp_path):
    a, b = FakeSpeaker("af_heart"), FakeSpeaker("am_michael")
    Voice(a, tmp_path, 800).audio("Hello there")
    Voice(b, tmp_path, 800).audio("Hello there")
    Voice(a, tmp_path, 800).audio("Another question")
    assert len(a.calls) == 2 and len(b.calls) == 1
    assert len(list(tmp_path.glob("*.wav"))) == 3


def test_empty_and_overlong_text_is_refused_before_synthesis(tmp_path):
    speaker = FakeSpeaker()
    voice = Voice(speaker, tmp_path, 20)
    with pytest.raises(ValueError, match="nothing to say"):
        voice.audio("  ``  ")
    with pytest.raises(ValueError, match="longer than 20"):
        voice.audio("x" * 21)
    assert speaker.calls == []


def test_simultaneous_requests_for_the_same_text_synthesize_once(tmp_path):
    speaker = FakeSpeaker(delay=0.2)
    voice = Voice(speaker, tmp_path, 800)
    results = []
    threads = [
        threading.Thread(target=lambda: results.append(voice.audio("Same question")))
        for _ in range(4)
    ]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert len(speaker.calls) == 1 and len(set(results)) == 1 and len(results) == 4


def test_warm_never_raises(tmp_path):
    voice = Voice(FakeSpeaker(fail=True), tmp_path, 800)
    voice.warm("Anything")  # a crash in the background must not matter
    voice.warm("")


def test_the_speaker_checks_its_settings_and_files(tmp_path):
    missing = KokoroSpeaker(tmp_path / "m.onnx", tmp_path / "v.bin", "bf_emma", 1.0)
    assert not missing.available() and missing.lang == "en-gb" and "bf_emma" in missing.name
    assert KokoroSpeaker(tmp_path / "m", tmp_path / "v", "am_adam", 1.0).lang == "en-us"
    with pytest.raises(ValueError, match="English voice"):
        KokoroSpeaker(tmp_path / "m", tmp_path / "v", "jf_alpha", 1.0)
    with pytest.raises(ValueError, match="speed"):
        KokoroSpeaker(tmp_path / "m", tmp_path / "v", "af_heart", 5.0)
    both = tmp_path / "m.onnx", tmp_path / "v.bin"
    for f in both:
        f.write_bytes(b"x")
    assert KokoroSpeaker(*both, "af_heart", 1.0).available()


MODEL = settings.TTS_DIR / settings.TTS_MODEL_FILE
VOICES = settings.TTS_DIR / settings.TTS_VOICES_FILE


@pytest.mark.skipif(not (MODEL.exists() and VOICES.exists()), reason="voice model not downloaded")
def test_real_kokoro_speaks_a_question(tmp_path):
    speaker = KokoroSpeaker(MODEL, VOICES, settings.TTS_VOICE, settings.TTS_SPEED)
    assert settings.TTS_VOICE in speaker.voices()
    audio = Voice(speaker, tmp_path, 800).audio("Why does self-consistency improve accuracy?")
    with wave.open(BytesIO(audio)) as w:
        seconds = w.getnframes() / w.getframerate()
        samples = np.frombuffer(w.readframes(w.getnframes()), dtype="<i2")
    assert 2 < seconds < 15 and np.abs(samples).max() > 1000  # real speech, not silence
