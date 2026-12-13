import argparse
import time
from pathlib import Path

from ai_interviewer.config import settings
from ai_interviewer.tts import KokoroSpeaker, prepare_text


def main() -> None:
    ap = argparse.ArgumentParser(description="Try the interviewer's voice without the web app")
    ap.add_argument("text", nargs="*", help="what to say (or use --file)")
    ap.add_argument("--file", type=Path, help="read the text from a file")
    ap.add_argument(
        "--voice", default=settings.TTS_VOICE, help="for example af_heart or am_michael"
    )
    ap.add_argument("--speed", type=float, default=settings.TTS_SPEED, help="0.5 to 2.0")
    ap.add_argument("--out", type=Path, default=Path("speech.wav"), help="where to save the audio")
    ap.add_argument(
        "--list-voices", action="store_true", help="print the available voices and exit"
    )
    args = ap.parse_args()

    try:
        speaker = KokoroSpeaker(
            settings.TTS_DIR / settings.TTS_MODEL_FILE,
            settings.TTS_DIR / settings.TTS_VOICES_FILE,
            args.voice,
            args.speed,
        )
    except ValueError as exc:
        raise SystemExit(f"error: {exc}") from exc
    if not speaker.available():
        raise SystemExit("the voice model is not installed: run scripts/download_tts.py first")
    if args.list_voices:
        print("\n".join(speaker.voices()))
        return

    text = args.file.read_text(encoding="utf-8") if args.file else " ".join(args.text)
    spoken = prepare_text(text)
    if not spoken:
        raise SystemExit("give some text, or use --file")
    started = time.perf_counter()
    audio = speaker.synthesize(spoken)
    took = time.perf_counter() - started
    args.out.write_bytes(audio)
    print(f"saved {args.out} ({len(audio) / 1024:.0f} KB) with voice {args.voice} in {took:.1f}s")


if __name__ == "__main__":
    main()
