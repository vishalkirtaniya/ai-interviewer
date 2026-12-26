def sign_up(client, email="user@example.com"):
    r = client.post("/auth/signup", json={"email": email, "password": "correct horse"})
    assert r.status_code == 201, r.text
    return client
