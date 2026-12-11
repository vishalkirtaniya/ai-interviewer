# AI Interviewer

> A multi-agent RAG interviewer for practising AI engineering interviews. It reads a job description, decides the level, asks questions built from my own study material, scores every answer, and gives feedback at the end of each round.

This project applies what I learnt from the [AI Engineering from Scratch](https://github.com/rohitg00/ai-engineering-from-scratch) course. It is built with **LangChain** and **LangGraph**, on top of the ideas from my `llm-gateway` repo (chunking, hybrid retrieval, structured outputs, agent state machines, observability).

**Status:** Phase 1 (theory round) in design. Nothing below is built yet; the checklists show progress.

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
- [ ] **M7 · Evaluator, aggregator, feedback**: Done when scores aggregate correctly in code and prompt-injection test answers cannot raise a score.
- [ ] **M8 · Persistence and round IDs**: Done when wrong, reused or expired IDs are refused and the 80% gate holds.
- [ ] **M9 · Browser client**: text questions, mic button, editable transcript. Done when a full round works end to end.
- [ ] **M10 · Call counter and budget**: Done when calls and tokens per round are visible and the budget is enforced.

## Target schedule

| Day | Focus                                                            |
| --- | ---------------------------------------------------------------- |
| 1   | Setup, M1, model config, M2a, M2b, M4 start                      |
| 2   | M4, M3, M5, M6                                                   |
| 3   | M7, M8, call counter, command-line driver; first full round test |
| 4   | M9 browser client, bug fixes                                     |

## Future goals

- [ ] Technical round (Phase 2), including code questions checked by tests in a sandbox
- [ ] Behavioural round (Phase 3) with its own question bank
- [ ] Follow-up questions triggered by the reviewer
- [ ] Interviewer voice (text to speech)
- [ ] Automatic start and stop of answers, with no button clicks
- [ ] Judge testing with golden answers (strong, weak, off-topic) per question
- [ ] Adaptive later rounds: weak areas from round 1 shape round 2 retrieval
- [ ] Reranker and index fingerprint check
- [ ] Move the index to a database (pgvector, Qdrant or Chroma) if size or concurrency needs it

## Proposed API (Phase 1)

| Endpoint                                          | Purpose                                                                  |
| ------------------------------------------------- | ------------------------------------------------------------------------ |
| `POST /interviews`                                | Submit job description, run profiling, retrieval and question generation |
| `GET /interviews/{id}/rounds/{round_id}/question` | Next question                                                            |
| `POST /interviews/{id}/rounds/{round_id}/answer`  | Submit a transcript (with an idempotency key); resumes the graph         |
| `GET /interviews/{id}/rounds/{round_id}/result`   | Score, pros, cons, improve areas, round ID status                        |

## Suggested layout

```
app/interviewer/
  schemas.py        # M1
  clean.py          # M2a
  ingest.py         # M2b
  profiler.py       # M3
  retrieval.py      # M4
  questions.py      # M5
  graph.py          # M6
  evaluator.py      # M7
  scoring.py        # M7
  store.py          # M8
  models.py         # role-to-model config
  budget.py         # M10 call counter callback
tests/interviewer/
```

## Running

Uses the same setup as `llm-gateway`: `uv` for the environment and an OpenAI-compatible API key in `.env` (never committed).

```
uv run uvicorn app.main:app --reload
```

## Open items

- Confirm the `core` question rule.
- Write the phase-to-level mapping table (junior, mid, senior).
- Check the real folder layout of the course repo so ingestion can read phase and lesson numbers from paths.
