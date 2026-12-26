import json
from collections import Counter

from fastapi.testclient import TestClient
from langchain_core.messages import AIMessage

from ai_interviewer import bank
from ai_interviewer.api.main import create_app
from ai_interviewer.enums import Level

from .helpers_auth import sign_up
from .test_api import build, create


def item(i, difficulty="Beginner", category="Prompt Engineering"):
    return {
        "id": f"q{i}",
        "category": category,
        "difficulty": difficulty,
        "question": f"How does prompt technique number{i} help chat models?",
        "answer": "It gives clear context to the model. It shows worked examples first. "
        "It asks for a fixed output format.",
    }


def deck():
    return [
        item(i, d) for i, d in enumerate(["Beginner"] * 8 + ["Intermediate"] * 8 + ["Advanced"] * 4)
    ]


def admin(tmp_path):
    svc = build(tmp_path)
    client = sign_up(TestClient(create_app(svc)))
    svc.store.make_admin("user@example.com")
    return client, svc


def publish(client, items):
    out = client.post("/api/bank/uploads", json={"items": items}).json()
    if not out["upload_id"]:
        return out
    return client.post(f"/api/bank/uploads/{out['upload_id']}/publish", json={}).json()


def test_bad_files_are_refused_and_only_admins_upload(tmp_path):
    client, _ = admin(tmp_path)
    r = client.post("/api/bank/uploads", json={"items": [item(1), item(1)]})
    assert r.status_code == 422 and "used 2 times" in r.json()["detail"]
    other = sign_up(TestClient(client.app), "other@example.com")
    assert other.post("/api/bank/uploads", json={"items": deck()}).status_code == 403


def test_a_round_uses_your_questions_and_retakes_prefer_unseen(tmp_path):
    client, svc = admin(tmp_path)
    assert publish(client, deck())["published"] == 20
    assert publish(client, deck())["changed"] == 0
    first = create(client).json()
    ids = lambda rid: {q.draft.source_chunk_ids[0] for q in svc.store.get_bank(rid).questions}
    questions = svc.store.get_bank(first["round_id"]).questions
    assert all(s.startswith("bank:") for s in ids(first["round_id"]))
    assert Counter(q.draft.difficulty.value for q in questions) == {
        "easy": 5,
        "medium": 4,
        "hard": 1,
    }
    again = client.post(f"/interviews/{first['interview_id']}/rounds").json()
    assert len(ids(first["round_id"]) & ids(again["round_id"])) <= 4  # only 8 easy exist
    stages = {r["stage"] for r in svc.store.get_evals(first["round_id"])}
    assert "selection" in stages


def test_gaps_are_filled_by_generation(tmp_path):
    client, svc = admin(tmp_path)
    publish(client, deck()[:3])
    rid = create(client).json()["round_id"]
    sources = [q.draft.source_chunk_ids[0] for q in svc.store.get_bank(rid).questions]
    assert sum(s.startswith("bank:") for s in sources) == 3 and len(sources) == 10


def test_model_key_points_are_used_and_edits_are_checked(tmp_path):
    class Model:
        def invoke(self, messages):
            ids = [r["id"] for r in json.loads(messages[1].content.split("\n")[1])]
            points = ["gives clear context", "shows worked examples", "asks fixed output format"]
            return AIMessage(
                content=json.dumps(
                    {"items": [{"id": i, "key_points": points, "core": True} for i in ids]}
                )
            )

    _, svc = admin(tmp_path)
    items, problems = bank.parse_upload(deck())
    assert not problems
    svc.store.save_upload("up_1", bank.changes(items, {}), "drafting")
    bank.draft_points(svc.store, "up_1", Model())
    assert svc.store.get_upload("up_1")["items"][0]["source"] == "model"
    try:
        bank.publish(svc.store, "up_1", {"q0": {"key_points": ["one"]}})
    except ValueError as exc:
        assert "q0" in str(exc)
    assert svc.store.bank_questions() == []
    assert bank.publish(svc.store, "up_1", {})[0] == 20
    assert (
        bank.select(
            svc.store.bank_questions(), ["wedding cake floral design"], Level.MID, Counter()
        )
        == []
    )


def test_fallback_points_are_valid():
    assert bank.clean_points(bank._fallback_points(item(1)["answer"]))
