import json
import time
import urllib.error
import urllib.request
from typing import Callable

from langchain_core.embeddings import Embeddings
from ai_interviewer.config import settings

RETRYABLE = {429, 500, 502, 503, 504}  # temporary problems worth retrying


class EmbeddingHTTPError(Exception):
    def __init__(self, code: int, detail: str):
        super().__init__(f"HTTP {code}: {detail}")
        self.code = code


def _http_post(payload: dict) -> dict:
    headers = {
        "Authorization": f"Bearer {settings.require_api_key()}",
        "Content-Type": "application/json",
        "HTTP-Referer": settings.APP_URL,
        "X-Title": settings.APP_NAME,
    }
    req = urllib.request.Request(
        settings.EMBEDDING_URL, data=json.dumps(payload).encode(), headers=headers, method="POST"
    )
    try:
        with urllib.request.urlopen(req, timeout=120) as resp:
            return json.loads(resp.read())
    except urllib.error.HTTPError as exc:
        raise EmbeddingHTTPError(exc.code, exc.read().decode("utf-8", "replace")[:300]) from exc


class OpenRouterEmbeddings(Embeddings):
    def __init__(
        self,
        model: str | None = None,
        dim: int | None = None,
        batch_size: int | None = None,
        max_retries: int | None = None,
        post: Callable[[dict], dict] | None = None,
        sleep: Callable[[float], None] = time.sleep,
    ):
        self.model = model or settings.EMBEDDING_MODEL
        self.dim = dim or settings.EMBEDDING_DIM
        self.batch_size = batch_size or settings.EMBED_BATCH_SIZE
        self._post = post or _http_post
        self.max_retries = settings.EMBED_MAX_RETRIES if max_retries is None else max_retries
        self._sleep = sleep

    def _request(self, texts: list[str]) -> list[list[float]]:
        payload = {"model": self.model, "input": texts}
        for attempt in range(self.max_retries + 1):
            try:
                data = self._post(payload)
                break
            except EmbeddingHTTPError as exc:
                if exc.code not in RETRYABLE or attempt == self.max_retries:
                    raise RuntimeError(f"embeddings request failed: {exc}") from exc
            except (urllib.error.URLError, TimeoutError, ConnectionError, OSError) as exc:
                if attempt == self.max_retries:
                    raise RuntimeError(f"embeddings request failed: {exc}") from exc
            self._sleep(2 ** (attempt + 1))
        items = sorted(data["data"], key=lambda item: item["index"])

        vectors = [item["embedding"] for item in items]
        if len(vectors) != len(texts):
            raise ValueError(f"asked for {len(texts)} embeddings, got {len(vectors)}")
        bad = {len(v) for v in vectors if len(v) != self.dim}
        if bad:
            raise ValueError(f"expected {self.dim}-dimensional vectors, got {sorted(bad)}")
        return vectors

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        vectors: list[list[float]] = []
        for start in range(0, len(texts), self.batch_size):
            vectors.extend(self._request(texts[start : start + self.batch_size]))
        return vectors

    def embed_query(self, text: str) -> list[float]:
        return self.embed_documents([text])[0]
