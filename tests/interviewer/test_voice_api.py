import pytest

from ai_interviewer.tts import Voice, prepare_text

from .test_api import answer, client_for, create, finish, start
from .test_graph import N
from .test_store import draft
from .test_tts import FakeSpeaker


def with_voice(tmp_path, max_chars=800, **speaker_kw):
    client, svc = client_for(tmp_path)
    speaker = FakeSpeaker(**speaker_kw)
    svc.voice = Voice(speaker, tmp_path / "cache", max_chars)
    return client, svc, speaker


def speech(client, iv, rid, step):
    return client.get(f"/interviews/{iv}/rounds/{rid}/speech", params={"step": step})


QUESTIONS = [prepare_text(q.text) for q in draft().questions]


def test_status_tells_the_page_whether_a_voice_exists(tmp_path):
    client, svc = client_for(tmp_path)
    assert client.get("/voice").json() == {"available": False, "voice": None}
    svc.voice = Voice(FakeSpeaker(), tmp_path / "c", 800)
    assert client.get("/voice").json() == {"available": True, "voice": "af_heart"}
    svc.voice = Voice(FakeSpeaker(available=False), tmp_path / "c", 800)
    assert client.get("/voice").json()["available"] is False


def test_the_intro_is_spoken_and_the_first_question_is_prepared_ahead(tmp_path):
    client, _, speaker = with_voice(tmp_path)
    iv, rid, out = start(client)
    r = speech(client, iv, rid, "intro")
    assert r.status_code == 200 and r.headers["content-type"] == "audio/wav"
    assert r.content[:4] == b"RIFF" and "private" in r.headers["cache-control"]
    assert speaker.calls == [prepare_text(out["step"]["message"]), QUESTIONS[0]]


def test_each_question_is_spoken_when_it_is_current_and_the_next_is_warmed(tmp_path):
    client, _, speaker = with_voice(tmp_path)
    iv, rid, _ = start(client)
    answer(client, iv, rid, "hello")
    assert speech(client, iv, rid, "0").status_code == 200
    assert speaker.calls == [QUESTIONS[0], QUESTIONS[1]]
    answer(client, iv, rid, "my answer", index=0)
    assert speech(client, iv, rid, "1").status_code == 200
    assert speaker.calls == [QUESTIONS[0], QUESTIONS[1], QUESTIONS[2]]  # question 1 was cached


def test_replaying_costs_nothing_and_the_last_question_warms_nothing(tmp_path):
    client, _, speaker = with_voice(tmp_path)
    iv, rid, _ = start(client)
    answer(client, iv, rid, "hello")
    for i in range(N - 1):
        answer(client, iv, rid, f"a{i}", index=i)
    first = speech(client, iv, rid, str(N - 1)).content
    again = speech(client, iv, rid, str(N - 1)).content
    assert first == again and speaker.calls == [QUESTIONS[N - 1]]


def test_only_the_step_on_screen_can_be_spoken(tmp_path):
    client, _, speaker = with_voice(tmp_path)
    iv, rid, _ = start(client)
    early = speech(client, iv, rid, "0")  # still at the intro
    assert early.status_code == 409 and early.json()["code"] == "stale"
    assert early.json()["step"]["kind"] == "intro"
    answer(client, iv, rid, "hello")
    for step in ("intro", "3", "1"):
        assert speech(client, iv, rid, step).status_code == 409
    assert speaker.calls == []  # nothing was synthesized for any of them


def test_a_finished_round_has_nothing_to_say(tmp_path):
    client, _, _ = with_voice(tmp_path)
    iv, rid, _ = start(client)
    finish(client, iv, rid)
    assert speech(client, iv, rid, str(N - 1)).status_code == 409


@pytest.mark.parametrize("step", ["abc", "-1", "1000", "intro1", ""])
def test_a_malformed_step_is_refused(tmp_path, step):
    client, _, _ = with_voice(tmp_path)
    iv, rid, _ = start(client)
    assert speech(client, iv, rid, step).status_code == 422


def test_without_a_voice_the_round_still_works_and_speech_is_503(tmp_path):
    client, _ = client_for(tmp_path)
    iv, rid, _ = start(client)
    r = speech(client, iv, rid, "intro")
    assert r.status_code == 503 and r.json()["code"] == "voice_unavailable"
    assert answer(client, iv, rid, "hello").json()["kind"] == "question"


def test_a_voice_whose_files_are_missing_is_503(tmp_path):
    client, _, _ = with_voice(tmp_path, available=False)
    iv, rid, _ = start(client)
    assert speech(client, iv, rid, "intro").status_code == 503


def test_speech_is_only_reachable_through_the_right_interview(tmp_path):
    client, _, speaker = with_voice(tmp_path)
    iv, rid, _ = start(client)
    other = create(client).json()["interview_id"]
    assert speech(client, other, rid, "intro").status_code == 404
    assert speech(client, iv, "rnd_nope", "intro").status_code == 404
    assert speaker.calls == []


def test_a_crashing_voice_is_a_502_and_the_round_carries_on(tmp_path):
    client, _, _ = with_voice(tmp_path, fail=True)
    iv, rid, _ = start(client)
    r = speech(client, iv, rid, "intro")
    assert r.status_code == 502 and r.json()["code"] == "voice_error"
    assert answer(client, iv, rid, "hello").json()["kind"] == "question"


def test_text_longer_than_the_limit_is_a_422(tmp_path):
    client, _, speaker = with_voice(tmp_path, max_chars=10)
    iv, rid, _ = start(client)
    assert speech(client, iv, rid, "intro").status_code == 422 and speaker.calls == []
