from fastapi.testclient import TestClient

from ai_interviewer.api.main import create_app
from ai_interviewer.api.routes import auth as routes

from .helpers_auth import sign_up
from .test_api import build, create


def test_everything_needs_a_session(tmp_path):
    client = TestClient(create_app(build(tmp_path)))
    assert create(client).status_code == 401
    assert client.get("/api/evals/overview").status_code == 401
    assert client.get("/", follow_redirects=False).headers["location"] == "/login"
    assert client.get("/evals", follow_redirects=False).headers["location"] == "/login"


def test_users_cannot_reach_each_others_interviews(tmp_path):
    svc = build(tmp_path)
    app = create_app(svc)
    alice = sign_up(TestClient(app), "alice@example.com")
    bob = sign_up(TestClient(app), "bob@example.com")
    out = create(alice).json()
    iv, rid = out["interview_id"], out["round_id"]
    base = f"/interviews/{iv}/rounds/{rid}"
    for r in (
        bob.get(f"{base}/question"),
        bob.get(f"{base}/result"),
        bob.get(f"{base}/speech?step=intro"),
        bob.post(f"{base}/retry"),
        bob.post(f"{base}/answer", json={"text": "x"}, headers={"Idempotency-Key": "12345678"}),
        bob.post(f"/interviews/{iv}/rounds"),
        bob.post(f"/interviews/{iv}/confirm-level", json={"level": "mid"}),
        bob.get(f"/api/evals/rounds/{rid}"),
        bob.post(f"/api/evals/rounds/{rid}/review"),
    ):
        assert r.status_code == 404, r.request.url
    assert bob.get("/api/evals/overview").json()["rounds"] == []
    assert alice.get(f"{base}/question").status_code == 200


def test_sign_out_sign_in_and_throttle(tmp_path):
    app = create_app(build(tmp_path))
    client = sign_up(TestClient(app))
    good = {"email": "USER@example.com ", "password": "correct horse"}
    assert client.post("/auth/signup", json=good).status_code == 409
    old = client.cookies.get("session")
    client.post("/auth/signout")
    client.cookies.set("session", old)  # a copied cookie must be dead after sign out
    assert client.get("/auth/me").status_code == 401
    client.cookies.clear()
    assert client.post("/auth/signin", json=good).status_code == 200
    routes.throttle = routes.auth.Throttle()
    bad = {**good, "password": "wrong password"}
    codes = [client.post("/auth/signin", json=bad).status_code for _ in range(6)]
    assert codes == [401] * 5 + [429]
