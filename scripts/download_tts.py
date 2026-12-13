import argparse
import urllib.error
import urllib.request
from pathlib import Path

from ai_interviewer.config import settings

RELEASE = "https://github.com/thewh1teagle/kokoro-onnx/releases/download/model-files-v1.0"
MODELS = {  # variant -> file name; int8 is about 90 MB, fp16 about 170 MB, fp32 about 325 MB
    "int8": "kokoro-v1.0.int8.onnx",
    "fp16": "kokoro-v1.0.fp16.onnx",
    "fp32": "kokoro-v1.0.onnx",
}


def download(url: str, target: Path, force: bool) -> None:
    if target.exists() and not force:
        print(f"already there: {target.name} ({target.stat().st_size / 1e6:.0f} MB)")
        return
    part = target.with_suffix(target.suffix + ".part")
    print(f"downloading {target.name} ...")
    try:
        with urllib.request.urlopen(url, timeout=60) as resp, open(part, "wb") as out:
            total = int(resp.headers.get("Content-Length", 0))
            done = 0
            while chunk := resp.read(1 << 20):
                out.write(chunk)
                done += len(chunk)
                if total:
                    print(f"\r  {done / 1e6:.0f} of {total / 1e6:.0f} MB", end="", flush=True)
        print()
        if total and done != total:
            raise OSError(f"got {done} bytes but expected {total}")
        part.replace(target)  # only a complete file gets its real name
    except (urllib.error.URLError, OSError) as exc:
        part.unlink(missing_ok=True)
        raise SystemExit(f"download failed: {exc}") from exc


def main() -> None:
    ap = argparse.ArgumentParser(description="Download the Kokoro voice model (once)")
    ap.add_argument(
        "--variant",
        choices=MODELS,
        default="int8",
        help="int8 is smallest and fastest on a CPU; fp32 is the full-size model",
    )
    ap.add_argument("--dir", type=Path, default=settings.TTS_DIR, help="where to save the files")
    ap.add_argument("--force", action="store_true", help="download again even if present")
    args = ap.parse_args()

    args.dir.mkdir(parents=True, exist_ok=True)
    model = MODELS[args.variant]
    download(f"{RELEASE}/{model}", args.dir / model, args.force)
    download(
        f"{RELEASE}/{settings.TTS_VOICES_FILE}", args.dir / settings.TTS_VOICES_FILE, args.force
    )
    print(f"\nsaved to {args.dir}")
    if model != settings.TTS_MODEL_FILE:
        print(f"to use it, add this line to .env:  TTS_MODEL_FILE={model}")


if __name__ == "__main__":
    main()
