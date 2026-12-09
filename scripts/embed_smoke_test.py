import json  # builds the request and reads the reply
import math  # square roots for cosine similarity
import os  # reads the optional EMBEDDING_MODEL variable
import time  # measures how long the batch takes
import urllib.error  # HTTP error type
import urllib.request  # sends the request
from pathlib import Path  # file paths

from ai_interviewer.chunker import (
    THEORY_SECTION_TYPES,
    build_chunks,
)  # real chunks for the batch test
from ai_interviewer.clean import clean_lesson  # cleaner
from ai_interviewer.config import settings  # API key and app name
from ai_interviewer.manifest import load_manifest  # lesson list

MODEL = os.getenv("EMBEDDING_MODEL", "nvidia/nemotron-3.5-embed-1b:free")  # the model under test
EXPECTED_DIM = 2048  # the vector size we plan to build the index around
URL = "https://openrouter.ai/api/v1/embeddings"  # OpenRouter's embeddings endpoint
results: list[tuple[str, bool, str]] = []  # (check name, passed, detail)


def embed(
    texts: list[str], input_type: str | None = None
) -> tuple[list[list[float]], dict]:  # one embeddings request
    body: dict = {"model": MODEL, "input": texts}  # required fields
    if input_type:  # optional hint: search_query or search_document
        body["input_type"] = input_type  # only sent when asked
    headers = {  # request headers
        "Authorization": f"Bearer {settings.require_api_key()}",  # your key, never printed
        "Content-Type": "application/json",  # we send JSON
        "HTTP-Referer": settings.APP_URL,  # optional app attribution
        "X-Title": settings.APP_NAME,  # optional app attribution
    }
    req = urllib.request.Request(
        URL, data=json.dumps(body).encode(), headers=headers, method="POST"
    )  # build the request
    try:  # the call can fail
        with urllib.request.urlopen(req, timeout=120) as resp:  # send it
            data = json.loads(resp.read())  # parse the reply
    except urllib.error.HTTPError as exc:  # the server answered with an error
        detail = exc.read().decode("utf-8", "replace")[:400]  # the error body, shortened
        raise RuntimeError(f"HTTP {exc.code}: {detail}") from exc  # show what the server said
    items = sorted(data["data"], key=lambda item: item["index"])  # keep the input order
    return [item["embedding"] for item in items], data.get("usage", {})  # vectors and token usage


def cosine(a: list[float], b: list[float]) -> float:  # similarity from -1 to 1
    dot = sum(x * y for x, y in zip(a, b))  # dot product
    return dot / (
        math.sqrt(sum(x * x for x in a)) * math.sqrt(sum(y * y for y in b))
    )  # divide by both lengths


def record(name: str, passed: bool, detail: str) -> None:  # store and print one result
    results.append((name, passed, detail))  # remember it
    print(f"[{'PASS' if passed else 'FAIL'}] {name}: {detail}")  # show it now


def check_basics() -> None:  # tests 1 and 2: vector size and meaning
    related_a = (
        "Self-consistency samples several reasoning paths and takes a majority vote."  # topic A
    )
    related_b = "Run the model many times at higher temperature and pick the most common answer."  # same topic, different words
    unrelated = "Docker containers package an application with its dependencies."  # different topic
    vecs, usage = embed([related_a, related_b, unrelated])  # one request, three texts
    record("returns 3 vectors", len(vecs) == 3, f"got {len(vecs)}")  # count
    dim = len(vecs[0])  # actual vector size
    record(f"vector length is {EXPECTED_DIM}", dim == EXPECTED_DIM, f"got {dim}")  # size
    record(
        "all vectors same length",
        all(len(v) == dim for v in vecs),
        f"lengths {[len(v) for v in vecs]}",
    )  # consistency
    record(
        "values are finite numbers",
        all(math.isfinite(x) for v in vecs for x in v),
        "checked every value",
    )  # no NaN
    norm = math.sqrt(sum(x * x for x in vecs[0]))  # length of the first vector
    print(
        f"       info: first vector norm = {norm:.3f} (about 1.0 means already normalised); usage = {usage}"
    )  # for your notes
    near, far = cosine(vecs[0], vecs[1]), cosine(vecs[0], vecs[2])  # the two similarities
    record(
        "related pair closer than unrelated", near > far, f"related={near:.3f}, unrelated={far:.3f}"
    )  # the key meaning test


def check_input_type() -> None:  # test 3: does the query/document hint work and help?
    query = "How can I get more reliable answers by sampling multiple reasoning paths?"  # a search query
    docs = [  # one right answer, one near miss, one unrelated
        "Self-consistency samples several reasoning paths and takes a majority vote on the final answer.",
        "Chain-of-thought prompting asks the model to write its reasoning steps before the answer.",
        "Docker containers package an application with its dependencies.",
    ]
    for label, q_type, d_type in (
        ("without input_type", None, None),
        ("with input_type", "search_query", "search_document"),
    ):  # compare both ways
        try:  # the hint may be rejected by this model or provider
            q_vecs, _ = embed([query], q_type)  # embed the query
            d_vecs, _ = embed(docs, d_type)  # embed the documents
        except RuntimeError as exc:  # rejected or failed
            record(f"retrieval {label}", False, str(exc)[:200])  # report the reason
            continue  # try the next variant
        scores = [cosine(q_vecs[0], d) for d in d_vecs]  # similarity to each document
        record(
            f"retrieval {label}: right document ranks first",
            scores.index(max(scores)) == 0,
            "scores " + ", ".join(f"{s:.3f}" for s in scores),
        )  # ranking


def real_texts(
    n: int,
) -> tuple[list[str], str]:  # n real theory chunks, or made-up text if no manifest
    manifest = Path("data/manifest.csv")  # where fetch_corpus.py wrote it
    if not manifest.exists():  # not downloaded yet
        return [
            f"Synthetic chunk number {i}. " * 40 for i in range(n)
        ], "synthetic text (no manifest found)"  # stand-in
    texts: list[str] = []  # chunk texts
    for entry in load_manifest(manifest):  # every included lesson
        for chunk in build_chunks(
            clean_lesson(entry.path.read_text(encoding="utf-8")), entry
        ):  # its chunks
            if chunk.section_type in THEORY_SECTION_TYPES:  # theory chunks only
                texts.append(chunk.text)  # keep the text
        if len(texts) >= n:  # enough
            break  # stop early
    return texts[:n], f"{min(n, len(texts))} real theory chunks"  # the batch and a description


def check_batch() -> None:  # test 4: a realistic batch
    texts, label = real_texts(50)  # fifty chunks
    longest = max(len(t) for t in texts)  # longest text in characters
    start = time.time()  # start the clock
    try:  # one request with all of them
        vecs, usage = embed(texts)  # embed the batch
    except RuntimeError as exc:  # failed
        record("batch of 50 in one request", False, str(exc)[:300])  # report why
        return  # nothing more to check
    seconds = time.time() - start  # elapsed time
    record(
        "batch of 50 in one request",
        len(vecs) == len(texts),
        f"{label}; got {len(vecs)} vectors in {seconds:.1f}s; longest text {longest} chars; usage {usage}",
    )  # outcome
    record(
        "batch vectors all the right size",
        all(len(v) == EXPECTED_DIM for v in vecs),
        f"sizes {sorted({len(v) for v in vecs})}",
    )  # size check


def main() -> None:  # run everything
    print(f"model: {MODEL}\n")  # what is being tested
    for step in (check_basics, check_input_type, check_batch):  # the three groups
        try:  # a crash in one group should not hide the others
            step()  # run it
        except RuntimeError as exc:  # request failed
            record(step.__name__, False, str(exc)[:300])  # report it
        time.sleep(1)  # small pause between groups (free tiers have limits)
    failed = [name for name, ok, _ in results if not ok]  # failures
    print(f"\n{len(results) - len(failed)} passed, {len(failed)} failed")  # summary
    if failed:  # list them
        print("failed checks: " + "; ".join(failed))  # one line


if __name__ == "__main__":  # run when executed directly
    main()  # start
