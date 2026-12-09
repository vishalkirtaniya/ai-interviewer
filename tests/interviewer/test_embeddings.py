import pytest  # test framework

from ai_interviewer.embeddings import EmbeddingHTTPError, OpenRouterEmbeddings  # code under test


def fake_post_factory(dim=2, calls=None, shuffle=False):  # builds a fake network function
    def post(payload):  # replaces the real HTTP call
        if calls is not None:  # record each request
            calls.append(list(payload["input"]))  # the texts sent
        items = [
            {"index": i, "embedding": [float(len(t))] + [0.0] * (dim - 1)}
            for i, t in enumerate(payload["input"])
        ]  # first number = text length
        return {"data": list(reversed(items)) if shuffle else items}  # optionally out of order

    return post


def make(post, **kw):  # an embedder with no real sleeping
    return OpenRouterEmbeddings(
        model="m",
        dim=kw.pop("dim", 2),
        batch_size=kw.pop("batch_size", 3),
        post=post,
        sleep=kw.pop("sleep", lambda s: None),
        **kw,
    )


def test_batches_and_order():  # 7 texts in batches of 3, order preserved
    calls = []  # requests seen
    texts = ["a" * n for n in range(1, 8)]  # lengths 1..7
    vectors = make(fake_post_factory(calls=calls)).embed_documents(texts)  # embed them
    assert [len(c) for c in calls] == [3, 3, 1]  # batch sizes
    assert [v[0] for v in vectors] == [float(n) for n in range(1, 8)]  # same order as the input


def test_out_of_order_response_is_sorted():  # the server may reorder items
    vectors = make(fake_post_factory(shuffle=True)).embed_documents(
        ["a", "bb", "ccc"]
    )  # reversed response
    assert [v[0] for v in vectors] == [1.0, 2.0, 3.0]  # sorted back by index


def test_empty_input_makes_no_calls():  # nothing to do
    calls = []  # requests seen
    assert (
        make(fake_post_factory(calls=calls)).embed_documents([]) == [] and calls == []
    )  # no request


def test_embed_query_returns_one_vector():  # LangChain interface
    assert make(fake_post_factory()).embed_query("abcd") == [4.0, 0.0]  # a single vector


def test_retries_then_succeeds_with_growing_waits():  # 429 twice, then ok
    sleeps, state = [], {"n": 0}  # recorded waits and attempt counter
    good = fake_post_factory()  # a working function

    def flaky(payload):  # fails twice
        state["n"] += 1  # count attempts
        if state["n"] <= 2:  # first two attempts
            raise EmbeddingHTTPError(429, "slow down")  # rate limit
        return good(payload)  # then works

    vectors = make(flaky, sleep=sleeps.append).embed_documents(["a"])  # embed one text
    assert len(vectors) == 1 and state["n"] == 3 and sleeps == [2, 4]  # two waits, doubling


def test_gives_up_after_max_retries():  # a permanent 503
    state = {"n": 0}  # attempt counter

    def broken(payload):  # always fails
        state["n"] += 1  # count attempts
        raise EmbeddingHTTPError(503, "down")  # server error

    with pytest.raises(RuntimeError, match="503"):  # clear message
        make(broken, max_retries=2).embed_documents(["a"])  # three attempts in total
    assert state["n"] == 3  # first try plus two retries


def test_permanent_errors_are_not_retried():  # a wrong key never fixes itself
    state = {"n": 0}  # attempt counter

    def unauthorised(payload):  # always 401
        state["n"] += 1  # count attempts
        raise EmbeddingHTTPError(401, "bad key")  # permanent error

    with pytest.raises(RuntimeError, match="401"):  # clear message
        make(unauthorised).embed_documents(["a"])  # should fail at once
    assert state["n"] == 1  # no retries


def test_wrong_dimension_rejected():  # a model change must not slip through
    with pytest.raises(ValueError, match="expected 4-dimensional"):  # specific message
        make(fake_post_factory(dim=2), dim=4).embed_documents(
            ["a"]
        )  # server returns 2, we expect 4


def test_wrong_count_rejected():  # the server dropped an item
    def short(payload):  # returns one item too few
        return {"data": [{"index": 0, "embedding": [1.0, 0.0]}]}  # only one

    with pytest.raises(ValueError, match="asked for 2"):  # specific message
        make(short).embed_documents(["a", "b"])  # two texts sent


def selective_post_factory(
    bad_word, calls
):  # a fake server that refuses any request containing bad_word
    good = fake_post_factory()  # the normal behaviour

    def post(payload):  # replaces the real HTTP call
        calls.append(len(payload["input"]))  # record the request size
        if any(bad_word in t for t in payload["input"]):  # the screening trips
            raise EmbeddingHTTPError(
                422, "input rejected by content safety screening"
            )  # like the real server
        return good(payload)  # otherwise fine

    return post


def test_rejected_input_is_not_retried_and_raises_specific_error():  # a refusal is final for that text
    from ai_interviewer.embeddings import ContentRejectedError  # the new error type

    calls = []  # request sizes
    with pytest.raises(ContentRejectedError):  # strict method still raises
        make(selective_post_factory("BAD", calls)).embed_documents(
            ["fine", "BAD text"]
        )  # one bad text
    assert calls == [2]  # one request, no retries


def test_tolerant_embedding_isolates_only_the_bad_texts():  # the bad ones become None, the rest keep their vectors
    calls = []  # request sizes
    texts = [
        "aa",
        "BAD one",
        "bbbb",
        "cc",
        "dd",
        "BAD two",
        "ee",
        "ff",
    ]  # two bad texts among eight
    out = make(selective_post_factory("BAD", calls), batch_size=8).embed_documents_tolerant(
        texts
    )  # one batch of eight
    assert [v is None for v in out] == [
        False,
        True,
        False,
        False,
        False,
        True,
        False,
        False,
    ]  # exactly the bad ones
    assert (
        out[0] == [2.0, 0.0] and out[2] == [4.0, 0.0] and out[7] == [2.0, 0.0]
    )  # order and values preserved
    assert len(calls) < 2 * len(texts)  # splitting is cheaper than one request per text
