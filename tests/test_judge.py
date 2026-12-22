"""Judge tests, using a fake model so no real API call is made."""
from langchain_core.language_models.fake_chat_models import FakeListChatModel

from bench.judge import Judge, Claims

GOOD = '{"claims": ["Exercise improves sleep"]}'
BAD = "this is not json"


def test_good_json_works():
    judge = Judge()
    judge.judge = FakeListChatModel(responses=[GOOD])

    result = judge.ask("Break this into claims", Claims)

    assert result.claims == ["Exercise improves sleep"]


def test_bad_twice_then_good_works():
    judge = Judge()
    judge.judge = FakeListChatModel(responses=[BAD, BAD, GOOD])

    result = judge.ask("Break this into claims", Claims)

    assert result.claims == ["Exercise improves sleep"]


def test_always_bad_gives_none():
    judge = Judge()
    judge.judge = FakeListChatModel(responses=[BAD, BAD, BAD, BAD])

    result = judge.ask("Break this into claims", Claims)

    assert result is None
