from pathlib import Path

from fastapi.responses import FileResponse

STATIC = Path(__file__).resolve().parent.parent / "static"
_HEADERS = {
    "Content-Security-Policy": (
        "default-src 'self'; style-src 'self' 'unsafe-inline'; "
        "script-src 'self' 'unsafe-inline'; connect-src 'self'; frame-ancestors 'none'"
    ),
    "X-Content-Type-Options": "nosniff",
}


def page(name: str) -> FileResponse:
    return FileResponse(STATIC / name, headers=_HEADERS)
