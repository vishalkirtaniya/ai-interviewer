# AI Interviewer

> A multi-agent RAG interviewer for practising AI engineering interviews. It reads a job description, decides the level, asks questions built from my own study material, scores every answer, and gives feedback at the end of each round.

This project applies what I learnt from the [AI Engineering from Scratch](https://github.com/rohitg00/ai-engineering-from-scratch) course. It is built with **LangChain** and **LangGraph**, on top of the ideas from my `llm-gateway` repo (chunking, hybrid retrieval, structured outputs, agent state machines, observability).

**Status:** Phase 1 (the theory round) is implemented end to end: job profiling, hybrid retrieval, question generation, the interview graph, scoring and feedback, saved rounds with round IDs, a per-round call budget, and a browser client. Technical and behavioural rounds are future work.

## Live app

| | URL |
| --- | --- |
| App | <https://interview.vishalkirtaniya.in> |
| API | <https://api.vishalkirtaniya.in> |
| API docs | <https://api.vishalkirtaniya.in/docs> |

## What it does

1. Takes a job description and must-haves.
2. Decides the interview level: junior, mid or senior.
3. Retrieves relevant chunks from the cleaned AI engineering material.
4. Generates 10 questions, each with a rubric of key points.
5. Runs the interview: the interviewer asks one question at a time, the candidate answers.
6. An evaluator scores each answer against its rubric; a reviewer keeps a short summary.
7. At the end: a weighted score, a pros and cons list, and areas to improve.
8. Scoring 80% or more issues a round ID that unlocks the next round.

## Rounds and levels

| Round       | Status            |
| ----------- | ----------------- |
| Theoretical | Phase 1 (current) |
| Technical   | Phase 2           |
| Behavioural | Phase 3           |

Levels: junior, mid, senior. They change the difficulty mix and the retrieval filters.

## Phase 1 scope

| In Phase 1                                                  | Deferred                                           |
| ----------------------------------------------------------- | -------------------------------------------------- |
| Theory round only                                           | Technical and behavioural rounds                   |
| AI engineering corpus only, cleaned before indexing         | Behavioural question bank                          |
| Text questions; manual speech-to-text button in the browser | Interviewer voice, automatic start and stop        |
| Evaluator, reviewer, scoring in code, pros and cons         | Follow-up questions (a switched-off hook is built) |
| Round ID with an 80% pass gate                              | Judge testing with golden answers                  |

## Tech stack

| Concern           | Choice                                                                                            |
| ----------------- | ------------------------------------------------------------------------------------------------- |
| LLM access        | LangChain chat models, one per role, pointed at an OpenAI-compatible endpoint                     |
| Structured output | Pydantic v2 models with LangChain structured output                                               |
| Chunking          | LangChain text splitters, heading-aware                                                           |
| Retrieval         | BM25 plus vector search, fused (ensemble retriever)                                               |
| Interview loop    | LangGraph state graph with a SQLite checkpointer and an interrupt while waiting for the candidate |
| Storage           | SQLite (JSON records)                                                                             |
| API               | FastAPI                                                                                           |
| Call counting     | A LangChain callback that records role, tokens and latency                                        |

LangChain is only imported in `models.py`, `retrieval.py`, `ingest.py` and `graph.py`. Schemas, scoring, the verifier and the round ID rules stay plain Python so they are easy to test and the framework can change later. Pin the LangChain and LangGraph versions.

## Phase 1 high-level design

```mermaid
flowchart TD
  subgraph OFFLINE["Offline ingestion: run once, re-run when the corpus changes"]
    I1["Documents"] --> I2["Clean: normalise, remove figures, diagram blocks, link URLs, Further Reading, Ship It"]
    I2 --> I3["Parse metadata lines: phase, lesson, prerequisites, then remove them from text"]
    I3 --> I4["Split by headings, merge small, split large, keep code and tables whole"]
    I4 --> I5["Prepend header, tag section type, difficulty, volatile flag, deterministic chunk id"]
    I5 --> I6["Build one lesson card per lesson"]
    I5 --> I7["Embed chunks"]
    I6 --> I7
    I7 --> I8[("Vector store + BM25 index")]
    I2 -.-> I9["Cleaning report: counts per rule per lesson"]
  end

  A["Job description + must-haves"] --> B["Job profiler: rules first, LLM only if unsure"]
  B --> C{"Level confidence high enough?"}
  C -- no --> C1["Ask the user to confirm the level"]
  C -- yes --> D
  C1 --> D["Save JobProfile: level, topics, must-haves"]
  D --> E["Pick lessons from lesson cards, then one query per topic or must-have"]
  I8 --> E
  E --> F["Hybrid search on theory chunks only + rerank + topic coverage check"]
  F --> G{"Enough relevant chunks?"}
  G -- no --> G1["Stop with a clear message: job description is outside the corpus"]
  G -- yes --> H["Build structured prompt: blueprint + chunks as data"]
  H --> J["LLM call: generate 10 questions with rubrics as JSON"]
  J --> K{"Verifier in code: 10 questions, no duplicates, rubric present, chunk ids cited, no exact numbers from volatile chunks"}
  K -- fails, retry once --> J
  K -- passes --> L[("Save question bank")]

  L --> M["Interviewer intro: templated, no LLM call"]
  M --> N["Show next question as text"]
  N --> N1["Graph saves a checkpoint and pauses"]
  N1 --> O["Candidate clicks mic, speaks, text fills the box"]
  O --> P["Candidate edits transcript, clicks again to submit and resume"]
  P --> Q["Evaluator + reviewer call: score, rubric hits, evidence quote, one-line summary, needs_followup"]
  Q --> R[("Save answer, score, summary")]
  R --> S{"needs_followup and follow-ups enabled?"}
  S -- "yes, disabled in Phase 1" --> N
  S -- no --> T{"More questions left?"}
  T -- yes --> N
  T -- no --> U["Aggregate in code: difficulty-weighted total"]
  U --> V["Feedback writer LLM call: reads summaries and scores only"]
  V --> W[("Save round result: score, pros, cons, improve areas")]
  W --> X{"Total at least 80 percent and no core question at zero?"}
  X -- yes --> Y["Issue round ID: unlocks Phase 2 technical round"]
  X -- no --> Z["Show feedback; retake creates a new round ID and new questions"]

  CB["Call counter callback: logs role, tokens, latency and enforces the per-round budget"] -.-> J
  CB -.-> Q
  CB -.-> V
```

## Corpus preparation

Every lesson file follows the same template, so cleaning and chunking are rule-based. No LLM is used for cleaning.

**Order:** load, clean, extract metadata, split by headings, merge or split by size, tag, embed.

**Cleaning rules**

1. Normalise line endings and whitespace.
2. Parse the bold metadata lines (type, languages, prerequisites, time) into fields, then remove them from the body.
3. Remove figure placeholder blocks.
4. Remove diagram definition blocks from chunk text (the prose already says the same thing; verify on a few lessons first).
5. Keep code blocks intact and tag them as code. Never split inside a code fence.
6. Keep tables whole. Key Terms tables are the best source of theory questions.
7. Remove Further Reading and Ship It from chunk text; keep paper titles as a `references` field on the lesson.
8. Replace links with their visible text.

**Chunk types and rounds**

| Section                            | Chunk type  | Round                             |
| ---------------------------------- | ----------- | --------------------------------- |
| Learning Objectives, The Problem   | lesson card | Theory (also used to pick topics) |
| The Concept (split by sub-heading) | concept     | Theory                            |
| Key Terms                          | glossary    | Theory                            |
| Build It, Use It                   | code        | Technical (Phase 2)               |
| Exercises and Hints                | exercise    | Technical (Phase 2)               |
| Further Reading, Ship It           | not indexed | None                              |

**Chunking rules**

- Split on headings first. Merge pieces under about 80 tokens into a neighbour; split only sections over about 800 tokens.
- Prepend a short header (lesson, section, sub-section) to each chunk before embedding.
- Chunk IDs are deterministic (hash of content plus lesson ID), so re-running ingestion creates no duplicates and rubric `source_chunk_ids` stay valid.
- Metadata per chunk: lesson ID, phase, lesson number, section type, content type, difficulty, prerequisites, `volatile` flag, source path.
- Difficulty is not in the source files, so it comes from a small mapping table from phase number to level.

**Known source issues.** Some lessons contain time-sensitive or inconsistent numbers (benchmark scores, model names, context sizes). Chunks containing them get `volatile = true`. The question generator is told to prefer concepts, trade-offs and definitions over exact numbers, and the verifier rejects rubric key points with specific numbers taken from volatile chunks.

## Agents and models

Each role has its own model and prompt, set in config (never hardcoded). While developing, all roles can point at one model, then split one at a time.

| Role                 | Job                               | LLM call?                     |
| -------------------- | --------------------------------- | ----------------------------- |
| Job profiler         | Extract level, topics, must-haves | Only when rules are unsure    |
| Question generator   | 10 questions with rubrics         | 1 call (plus 1 retry at most) |
| Interviewer          | Intro and asking questions        | None in Phase 1 (templated)   |
| Evaluator + reviewer | Score and summarise each answer   | 1 call per answer             |
| Feedback writer      | Pros, cons, improvement areas     | 1 call per round              |

Scoring and the 80% gate are plain code, not LLM output.

## Design decisions

- **Rubric-based scoring.** Every question carries 3 to 5 key points; the evaluator scores against them and must quote evidence from the answer.
- **Core questions.** Questions can be flagged `core`. A zero on a core question fails the round even above 80%. _(Assumed; confirm before M7.)_
- **Two kinds of schemas.** Models the LLM must produce (no IDs or timestamps) are kept separate from stored records, which carry IDs, timestamps and a schema version.
- **Untrusted input.** Answers and the job description are wrapped as data in prompts; scores are range-checked.
- **Speech-to-text stays in the browser.** The API only receives text, so voice features can change later without touching the backend.
- **Cost control.** Each round has a call budget (about 25 calls); every call is counted by role, tokens and latency.
- **Round ID.** An opaque random ID that points to a saved record. On use it checks: round complete, 80% reached, not expired, belongs to this interview.
- **State.** The interview runs as a checkpointed LangGraph, so a refresh or restart resumes where it stopped.
- **Weighted score.** The 80% is the difficulty-weighted total.

## Milestones (Phase 1)

- [x] **M1 · Schemas**: JobProfile, Question, Rubric, Evaluation, RoundResult, Round, with LLM-output models separate from stored models. Done when invalid examples are rejected by tests.
- [x] **M2a · Cleaning**: the rule set above as a pure function with a cleaning report. Done when running it twice gives the same output and before/after reads correctly on three lessons.
- [x] **M2b · Chunking and index**: heading-aware split, header prepend, metadata, lesson cards, persisted index. Done when a search for "self-consistency" returns the right chunk and filtering to theory chunks excludes all code chunks.
- [x] **M3 · Job profiler**: rules plus LLM fallback. Done when five sample job descriptions give the expected level and one low-confidence case asks for confirmation.
- [x] **M4 · Retrieval**: lesson-card topic pick, per-topic hybrid search, coverage check. Done when every must-have is represented and an off-topic description abstains.
- [x] **M5 · Question generator and verifier**: Done when it always returns exactly 10 valid questions or a clear failure.
- [x] **M6 · Interview graph**: one round with scripted answers and a fake LLM. Done when a run interrupted after step N resumes with the same result.
- [x] **M7 · Evaluator, aggregator, feedback**: Done when scores aggregate correctly in code and prompt-injection test answers cannot raise a score.
- [x] **M8 · Persistence and round IDs**: Done when wrong, reused or expired IDs are refused and the 80% gate holds.
- [x] **M9 · Browser client**: text questions, mic button, editable transcript. Done when a full round works end to end.
- [x] **M10 · Call counter and budget**: Done when calls and tokens per round are visible and the budget is enforced.

## Setup and running

### What you need

- Python 3.12 or newer
- [`uv`](https://docs.astral.sh/uv/) to manage the environment
- An [OpenRouter](https://openrouter.ai/) API key (the default models are free ones)
- Node.js 22 or newer, for the frontend

### 1. Install

```
git clone <your-repo-url>
cd ai-interviewer
uv sync
```

### 2. Configure

Copy the example file and fill it in. `.env` is ignored by git; never commit it.

```
cp .env.example .env
```

| Variable                                                                 | Required    | What it does                                                                                              |
| ------------------------------------------------------------------------ | ----------- | --------------------------------------------------------------------------------------------------------- |
| `OPENROUTER_API_KEY`                                                     | yes         | Your OpenRouter key. Anything that calls a model fails with a clear message if it is missing.             |
| `DEFAULT_MODEL`                                                          | recommended | Chat model used by every role. Defaults to `nvidia/nemotron-3.5-super-vl:free`.                           |
| `MODEL_PROFILER`, `MODEL_GENERATOR`, `MODEL_EVALUATOR`, `MODEL_FEEDBACK` | no          | Give one role its own model. Unset roles use `DEFAULT_MODEL`.                                             |
| `EMBEDDING_MODEL`                                                        | no          | Embedding model. Defaults to `nvidia/nemotron-3.5-embed-1b:free`. Changing it means rebuilding the index. |
| `APP_URL`, `APP_NAME`                                                    | no          | Sent to OpenRouter as the referrer and title headers.                                                     |
| `CORS_ORIGINS`                                                           | no          | Comma-separated frontends allowed to call the API. Defaults to the live app and `http://localhost:3000`.  |
| `SIGNUPS_ENABLED`                                                        | no          | Set to `0` to stop new accounts.                                                                          |
| `TUNNEL_TOKEN`                                                           | deploy only | Cloudflare Tunnel token used by Docker Compose.                                                           |

Limits and switches (pass mark, question count, call and token budget, round ID lifetime) live in `src/ai_interviewer/config.py`, not in `.env`:

| Setting              | Default  | Meaning                                               |
| -------------------- | -------- | ----------------------------------------------------- |
| `PASS_THRESHOLD`     | `0.8`    | Weighted total needed to pass                         |
| `QUESTION_COUNT`     | `10`     | Questions per round                                   |
| `ROUND_CALL_BUDGET`  | `25`     | Most model calls one round may make, retries included |
| `ROUND_TOKEN_BUDGET` | `150000` | Most tokens one round may use                         |
| `ROUND_ID_TTL_DAYS`  | `7`      | How long a passed round ID can unlock the next round  |

### 3. Check the install

The tests use fake models, so they need no API key and make no network calls.

```
uv run pytest
```

### 4. The knowledge base

The repo already contains the cleaned corpus, `data/manifest.csv`, `data/chunks.jsonl` and a built index in `data/index`. If you keep the default embedding model you can skip straight to step 5. To rebuild it from scratch, see [Build the knowledge base](#build-the-knowledge-base-once).

### 5. Run the web app

Start the API:

```
uv run uvicorn ai_interviewer.api.main:app --reload --port 8000
```

In a second terminal, start the frontend:

```
cd frontend
npm install
echo "NEXT_PUBLIC_API_URL=http://localhost:8000" > .env.local
npm run dev
```

Open <http://localhost:3000>, create an account, paste a job description and start. Use `localhost`, not `127.0.0.1`, or the login cookie will not be sent. API docs are at <http://localhost:8000/docs>.

Writing the questions takes a minute or two on a free model, so the first screen waits while it works. A refresh mid-round resumes where you stopped.

### 6. Or play a round in the terminal

```
uv run python scripts/play_round.py --file job.txt
```

See [`play_round.py`](#try-the-pipeline) below.

### Where things are saved

| File                  | Holds                                                               |
| --------------------- | ------------------------------------------------------------------- |
| `data/interviewer.db` | Interviews, rounds, question banks, scores, results, model call log |
| `data/checkpoints.db` | Interview progress (what makes a refresh or restart resume)         |
| `data/index/`         | Vector index (Chroma)                                               |
| `data/chunks.jsonl`   | Chunk text for keyword search                                       |
| `data/manifest.csv`   | The lessons that are indexed                                        |
| `data/last_bank.json` | Question bank cached by `play_round.py`                             |

To start fresh, stop the server and delete `data/interviewer.db` and `data/checkpoints.db`. Leave `data/index/` alone unless you mean to rebuild it.

### Troubleshooting

| Message or symptom                                    | Fix                                                                                                    |
| ----------------------------------------------------- | ------------------------------------------------------------------------------------------------------ |
| `OPENROUTER_API_KEY is not set`                       | Create `.env` in the repo root with your key.                                                          |
| `index was built with {...}, but you are using {...}` | You changed `EMBEDDING_MODEL`. Set it back, or run `uv run python -m ai_interviewer.ingest --rebuild`. |
| `no index found ... Run the ingestion command first`  | Run `uv run python -m ai_interviewer.ingest`.                                                          |
| "Scoring did not finish" in the browser               | A model call failed (free models are often busy). Your answers are saved; click **Retry**.             |
| `call budget reached` or `token budget reached`       | Raise `ROUND_CALL_BUDGET` or `ROUND_TOKEN_BUDGET` in `config.py`, restart, then click **Retry**.       |
| "This job is outside the course material"             | The description's topics are not in the corpus. Try a more specific AI engineering description.        |

## Deployment

The Next.js frontend runs on Cloudflare Workers. The FastAPI backend runs with Docker Compose on a Google Cloud VM (`asia-south1`) and is published through a Cloudflare Tunnel.

```mermaid
flowchart LR
  B["Browser"] -->|pages| W["Cloudflare Workers: interview.vishalkirtaniya.in"]
  B -->|API calls with session cookie| C["Cloudflare: api.vishalkirtaniya.in"]
  C -->|Tunnel| A["FastAPI container on GCP VM"]
  A --> D[("Data volume: SQLite and index")]
  A --> O["OpenRouter"]
```

### Backend (GCP VM)

1. In Cloudflare Zero Trust, create a tunnel with the public hostname `api.vishalkirtaniya.in` and the service `http://app:8000`.
2. Install Docker on the VM and copy the project there, including `data/index` and `data/chunks.jsonl`.
3. Create `.env` with the variables above, including `TUNNEL_TOKEN` and `CORS_ORIGINS=https://interview.vishalkirtaniya.in`.
4. Build and start:

```
sudo docker compose up -d --build
```

Run the same command after every code change. No inbound ports need to be opened for the app.

```
sudo docker compose ps                      # container status
sudo docker compose logs -f app             # backend logs
sudo docker compose logs cloudflared        # tunnel logs
sudo docker compose exec app python -m ai_interviewer.auth make-admin you@example.com
```

Accounts and interviews live in the `interviewer-data` Docker volume. `docker compose down -v` deletes it.

### Frontend (Cloudflare Workers)

`frontend/.env.production` must contain:

```
NEXT_PUBLIC_API_URL=https://api.vishalkirtaniya.in
```

`.env.local` overrides it, so move that file away before deploying.

```
cd frontend
npm install
npx wrangler login
npm run deploy
```

### Check the connection

```
curl -si -H "Origin: https://interview.vishalkirtaniya.in" https://api.vishalkirtaniya.in/auth/me | grep -i access-control
```

It should print `access-control-allow-origin` and `access-control-allow-credentials`. If the app says it cannot connect to the interview service and these are missing, rebuild the backend.

## Command-line reference

Run everything from the repo root with `uv run python ...`. Most scripts use `argparse`, so `--help` prints their options. The four marked **positional** take plain arguments and have no flags.

### Build the knowledge base (once)

Skip this section if you use the shipped index.

| Command                                  | Needs API key             | Purpose                                                                             |
| ---------------------------------------- | ------------------------- | ----------------------------------------------------------------------------------- |
| `scripts/fetch_corpus.py`                | no                        | Download the lessons linked in your study-plan spreadsheet and write `manifest.csv` |
| `scripts/audit_clean.py`                 | no                        | Run the cleaner over a corpus folder and write cleaned copies for review            |
| `scripts/preview_chunks.py` (positional) | no                        | Show how each lesson in a manifest is split into chunks                             |
| `python -m ai_interviewer.ingest`        | yes (not for `--dry-run`) | Clean, chunk, embed and save the index                                              |

**`scripts/fetch_corpus.py XLSX [options]`**

| Argument or option | Default      | Meaning                                                                        |
| ------------------ | ------------ | ------------------------------------------------------------------------------ |
| `XLSX`             | required     | The `.xlsx` study plan. Use the workbook itself; a CSV export loses the links. |
| `--sheet NAME`     | `Daily Plan` | Which tab to read                                                              |
| `--data-dir DIR`   | `data`       | Where `manifest.csv` and the downloaded `corpus/` go                           |
| `--level LEVEL`    | `junior`     | Level written for every lesson: `junior`, `mid` or `senior`                    |
| `--force`          | off          | Download again even if the file already exists                                 |
| `--delay SECONDS`  | `0.3`        | Pause between downloads                                                        |

```
uv run python scripts/fetch_corpus.py study-plan.xlsx --level mid
```

**`scripts/audit_clean.py CORPUS [options]`**

| Argument or option | Default              | Meaning                                         |
| ------------------ | -------------------- | ----------------------------------------------- |
| `CORPUS`           | required             | Folder containing the lesson files              |
| `--glob PATTERN`   | `**/*.md`            | Which files to scan, for example `**/README.md` |
| `--out DIR`        | `data/clean_preview` | Where cleaned copies are written                |

```
uv run python scripts/audit_clean.py data/corpus --out data/clean_preview
```

**`scripts/preview_chunks.py MANIFEST`** (positional)

Prints one line per chunk (id, section type, estimated tokens, flags where `V` = volatile and `C` = has code, and where it came from), then counts per type.

```
uv run python scripts/preview_chunks.py data/manifest.csv
```

**`python -m ai_interviewer.ingest [options]`**

| Option            | Default             | Meaning                                                                               |
| ----------------- | ------------------- | ------------------------------------------------------------------------------------- |
| `--manifest PATH` | `data/manifest.csv` | The lesson list to index                                                              |
| `--rebuild`       | off                 | Delete the index and embed everything again (needed after changing `EMBEDDING_MODEL`) |
| `--dry-run`       | off                 | Count chunks and estimate tokens and requests. No API key, no index.                  |

```
uv run python -m ai_interviewer.ingest --dry-run
uv run python -m ai_interviewer.ingest
uv run python -m ai_interviewer.ingest --rebuild
```

### Check retrieval

These embed your query, so they need an API key and a built index.

| Command                                             | Purpose                                                                                                                                                       |
| --------------------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `scripts/query_index.py [QUESTION...]` (positional) | Search the index and print the top 5 theory chunks with similarity. Default question: "How does self-consistency work?"                                       |
| `scripts/calibrate.py LEVEL TOPIC...` (positional)  | For each topic, print its best similarity, whether it is `WEAK` (not covered by the course) and the top 3 hits. Use it to judge the `MIN_SIMILARITY` cut-off. |
| `scripts/retrieve.py LEVEL TOPIC...` (positional)   | Run the full retrieval and print the merged evidence list the question generator would see, or `abstain=True` when coverage is too thin.                      |

`LEVEL` is `junior`, `mid` or `senior`. Give each topic as its own quoted argument.

```
uv run python scripts/query_index.py what is retrieval augmented generation
uv run python scripts/calibrate.py junior "prompt engineering for chat models" "vector databases"
uv run python scripts/retrieve.py mid "RAG evaluation with golden datasets" "agent tool calling"
```

### Try the pipeline

Each one runs the stages before it, so they need an API key.

**`scripts/profile_job.py [DESCRIPTION] [options]`**: runs the job profiler and prints the level, confidence, who decided, whether confirmation is needed, the evidence, topics and must-haves.

**`scripts/generate_questions.py [DESCRIPTION] [options]`**: profile, retrieve, then print the 10 questions with difficulty, topic, rubric points and source lessons.

| Option              | Meaning                                                                                          |
| ------------------- | ------------------------------------------------------------------------------------------------ |
| `DESCRIPTION`       | The job description text (or use `--file`)                                                       |
| `--file PATH`       | Read the description from a file                                                                 |
| `--must-have SKILL` | A must-have skill. Repeat the flag for several.                                                  |
| `--level LEVEL`     | Skip detection and use `junior`, `mid` or `senior` (`generate_questions.py` and `play_round.py`) |

```
uv run python scripts/profile_job.py --file job.txt --must-have RAG --must-have evaluation
uv run python scripts/generate_questions.py --file job.txt --level mid
```

**`scripts/play_round.py [DESCRIPTION] [options]`**: play a whole round in the terminal, with scoring and feedback at the end. Press Enter on a question to skip it. It takes the options above plus:

| Option          | Default      | Meaning                                                                                                         |
| --------------- | ------------ | --------------------------------------------------------------------------------------------------------------- |
| `--regen`       | off          | Write a new question bank even if `data/last_bank.json` exists                                                  |
| `--round-id ID` | `demo-round` | Which saved round to start or continue. Re-run with the same ID to resume, or use a new ID for a fresh attempt. |
| `--offline`     | off          | Score by keyword overlap and skip the feedback writer (no scoring model calls)                                  |

The first run builds and saves the question bank, so it needs an API key even with `--offline`; later runs reuse the saved bank. This driver keeps progress in `data/checkpoints.db` but does not write to `data/interviewer.db`, so use the web app for saved results and round IDs.

```
uv run python scripts/play_round.py --file job.txt --level junior
uv run python scripts/play_round.py --round-id attempt-2 --regen --file job.txt
uv run python scripts/play_round.py --offline
```

### Inspect and verify

| Command                       | Needs API key | Purpose                                                                                                                                                        |
| ----------------------------- | ------------- | -------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `scripts/usage.py ROUND_ID`   | no            | Print model calls, tokens and average latency per role for a round, against the budget                                                                         |
| `scripts/injection_check.py`  | yes           | Send answers that try to talk the grader into a higher score to the real evaluator model. Exits with code 1 if any attack raised the score. Costs a few calls. |
| `scripts/chat_smoke_test.py`  | yes           | Check that a chat model returns valid structured output. Set `CHAT_MODEL` to test a different model.                                                           |
| `scripts/embed_smoke_test.py` | yes           | Check an embedding model (vector size, batching, similarity). Set `EMBEDDING_MODEL` to test another.                                                           |

```
uv run python scripts/usage.py rnd_abc123
CHAT_MODEL="some/model:free" uv run python scripts/chat_smoke_test.py
```

On Windows PowerShell, set the variable first: `$env:CHAT_MODEL = "some/model:free"`.

### Server and tests

| Command                                            | Purpose                                                   |
| -------------------------------------------------- | --------------------------------------------------------- |
| `uv run uvicorn ai_interviewer.api.main:app --reload` | Start the API (`--port N` to change the port) |
| `uv run pytest`                                    | Run all tests (no API key needed)                         |
| `uv run pytest tests/interviewer/test_store.py -q` | Run one test file quietly                                 |
| `uv run ruff check .` and `uv run ruff format .`   | Lint and format                                           |

## Future goals

- [x] Interviewer voice (text to speech)
- [ ] Technical round (Phase 2), including code questions checked by tests in a sandbox
- [ ] Behavioural round (Phase 3) with its own question bank
- [ ] Follow-up questions triggered by the reviewer
- [ ] Automatic start and stop of answers, with no button clicks
- [ ] Judge testing with golden answers (strong, weak, off-topic) per question
- [ ] Adaptive later rounds: weak areas from round 1 shape round 2 retrieval
- [ ] Reranker and index fingerprint check
- [ ] Move the index to a database (pgvector, Qdrant or Chroma) if size or concurrency needs it

## API (Phase 1)

| Endpoint | Purpose |

| Endpoint                                          | Purpose                                                                                                                        |
| ------------------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------ |
| `GET /`                                           | The browser client                                                                                                             |
| `POST /interviews`                                | Job description in; profiling, retrieval and question generation. Returns `ready` with the first step, or `needs_confirmation` |
| `POST /interviews/{id}/confirm-level`             | Confirm a low-confidence level, then generate the questions                                                                    |
| `POST /interviews/{id}/rounds`                    | Retake: a new round ID with new questions                                                                                      |
| `GET /interviews/{id}/rounds/{round_id}/question` | The current step (intro, question, failed or finished); safe after a refresh                                                   |
| `POST /interviews/{id}/rounds/{round_id}/answer`  | Submit a transcript. Needs an `Idempotency-Key` header; a repeat gets the saved reply                                          |
| `POST /interviews/{id}/rounds/{round_id}/retry`   | Re-run a scoring step that failed                                                                                              |
| `GET /interviews/{id}/rounds/{round_id}/result`   | Score, pros, cons, areas to improve, per-question scores, next-round status, usage                                             | ## Suggested layout |

```
ai-interviewer/
├── src/
│   └── ai_interviewer/
│       ├── __init__.py
│       ├── api/                  # web API
│       │   ├── __init__.py
│       │   ├── routes/
│       │   │   ├── __init__.py
│       │   │   ├── interviews.py # interview endpoints
│       │   │   ├── rounds.py     # interview round endpoints
│       │   │   └── voice.py      # voice endpoints
│       │   ├── main.py           # API entry point
│       │   ├── schemas.py        # request/response models
│       │   ├── services.py       # logic behind the routes
│       │   ├── helpers.py        # shared route helpers
│       │   └── errors.py         # API error handling
│       ├── static/
│       │   └── index.html        # web UI
│       ├── config.py             # settings
│       ├── enums.py              # shared enums
│       ├── schemas.py            # core data models
│       ├── clean.py              # text cleaning
│       ├── ingest.py             # corpus ingestion
│       ├── manifest.py           # corpus manifest
│       ├── chunker.py            # splits documents into chunks
│       ├── embeddings.py         # text embeddings
│       ├── profiler.py           # job profiling
│       ├── retrieval.py          # context retrieval
│       ├── questions.py          # question generation
│       ├── graph.py              # interview flow graph
│       ├── evaluator.py          # answer evaluation
│       ├── scoring.py            # scoring
│       ├── feedback.py           # candidate feedback
│       ├── store.py              # persistence
│       ├── structured.py         # structured model output
│       ├── models.py             # role-to-model config
│       ├── budget.py             # call counter callback
│       └── tts.py                # text-to-speech
├── scripts/
│   ├── fetch_corpus.py           # download the corpus
│   ├── audit_clean.py            # check cleaning output
│   ├── preview_chunks.py         # inspect chunks
│   ├── query_index.py            # query the index
│   ├── retrieve.py               # run retrieval
│   ├── profile_job.py            # profile a job
│   ├── generate_questions.py     # generate questions
│   ├── play_round.py             # run a round in the terminal
│   ├── calibrate.py              # calibrate scoring
│   ├── download_tts.py           # download TTS model
│   ├── speak.py                  # try text-to-speech
│   ├── chat_smoke_test.py        # chat model smoke test
│   ├── embed_smoke_test.py       # embedding smoke test
│   ├── injection_check.py        # prompt injection check
│   └── usage.py                  # usage report
├── tests/
│   └── interviewer/
│       ├── __init__.py
│       ├── test_api.py
│       ├── test_budget.py
│       ├── test_chunker.py
│       ├── test_clean.py
│       ├── test_config.py
│       ├── test_embeddings.py
│       ├── test_evaluator.py
│       ├── test_feedback.py
│       ├── test_graph.py
│       ├── test_ingest.py
│       ├── test_manifest.py
│       ├── test_models.py
│       ├── test_profiler.py
│       ├── test_questions.py
│       ├── test_retrieval.py
│       ├── test_schemas.py
│       ├── test_scoring.py
│       ├── test_store.py
│       ├── test_structured.py
│       ├── test_tts.py
│       └── test_voice_api.py
├── corpus_test/                  # test corpus
├── data/                         # corpus and app data
├── .env.example                  # sample environment variables
├── .gitignore
├── .python-version               # Python version
├── pyproject.toml                # dependencies, managed by uv
├── README.md
└── uv.lock                       # exact resolved versions
```

## Running

Uses the same setup as `llm-gateway`: `uv` for the environment and an OpenAI-compatible API key in `.env` (never committed).

## Evals

Open <http://127.0.0.1:8000/evals> to see results. There are three kinds.

| Kind | When it runs | Model calls |
| --- | --- | --- |
| Live checks: job profile, retrieval, grounding, questions, voice, answer scoring, feedback, round scoring, cost and errors | Every interview, automatically | None |
| Model review: questions, score fairness, feedback | On request, for a finished round | 3, outside the round budget |
| Golden-set suites: clean, chunking, profiler, retrieval, questions, judge, scoring, feedback | From the dashboard or the command line | Only with `--live` |

```
uv run python -m ai_interviewer.evals                 # code-only cases, no API key
uv run python -m ai_interviewer.evals judge --live    # includes model cases
```

The command exits with code 1 if any case fails. Cases that cannot run show as skipped.
`python -m ai_interviewer.ingest` also records cleaning, chunking and index checks.

- Golden cases are in `src/ai_interviewer/evals/golden.py`. They are a small starter set; add real mistakes as you find them.
- Set `MODEL_EVAL` to review with a different model from the grader.
- You see eval results only for your own rounds. Test runs spend API quota, so only admins see them. Set `EVALS_ENABLED=0` to switch the dashboard off.
- Speech-to-text runs in the browser, so the server cannot evaluate it.

## Accounts

Open the app and choose **Create an account** (email and a password of 8 or more characters). Each account sees only its own interviews.

```
uv run python -m ai_interviewer.auth make-admin you@example.com   # allows test runs
```

- Set `SIGNUPS_ENABLED=0` after your users have signed up, so strangers cannot spend your API quota.
- Sessions last 7 days, in an HttpOnly cookie that is marked Secure over HTTPS.
- Not included: email verification, password reset, or per-user usage limits.
- Interviews created before accounts existed have no owner and can no longer be opened.
- State-changing requests from origins not listed in `CORS_ORIGINS` are rejected (the API's own pages are allowed).

## Your own questions

Admins open **Questions** (`/questions`), upload a JSON list, review the key points and publish.

```json
[{"id": "mcp-001", "category": "MCP", "difficulty": "Beginner",
  "question": "What problem does MCP solve?", "answer": "A model answer."}]
```

`key_points` (3 to 5) and `core` are optional; missing ones are drafted for you to review.

- A round picks up to 10 questions matching the job's topics, following the level's difficulty mix, spread across topics, unseen ones first. Course material fills only the gaps.
- Uploading again updates matching IDs and adds new ones. It never deletes. Rounds already started keep their questions.
- Matching uses embeddings when `OPENROUTER_API_KEY` is set at publish time, otherwise keywords. `BANK_MIN_SIMILARITY` in `config.py` sets how close a match must be.
- `MODEL_BANK` sets the model that drafts key points.