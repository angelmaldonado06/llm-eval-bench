"""
Math check for Context Precision@K and Context Recall.

No real judge: a fake judge hands back fixed verdicts, so the only thing tested is the math.
Every expected score was computed by hand (shown in the comments), rounded to 2 decimals.
"""
import pytest

from bench.datasets import TestCase as Case
from bench.judge import ChunkRelevance, ChunkVerdict, ClaimSupport, ClaimVerdict
from bench.scorers import Scorers
from bench.system import Chunk, SystemOutput


class FakeJudge:
    """Returns the prepared replies in order, like the real Judge.ask would."""

    def __init__(self, replies):
        self.replies = list(replies)

    def ask(self, prompt, schema, **variables):
        return self.replies.pop(0)


def make_case(tags=("fact",), ground_truth="some ground truth", claims=()):
    return Case(id="q", question="a question?", doc="doc.pdf", ground_truth=ground_truth, claims=list(claims),
                tags=list(tags), source="s", source_pages=[1])


def make_output(num_chunks):
    return SystemOutput(answer="an answer", chunks=[Chunk(text=f"chunk {i}", page=1) for i in range(num_chunks)])


# (name, verdict for each chunk in rank order, hand-computed score)
PRECISION_CASES = [
    # (1/1 + 2/2 + 3/3) / 3 = 1.00
    ("easy", [True, True, True], 1.0),
    # only rank 4 is relevant: (1/4) / 1 = 0.25
    ("hard", [False, False, False, True], 0.25),
    # (1/1 + 2/3) / 2 = 0.83
    ("random-1", [True, False, True], 0.83),
    # (1/2 + 2/3 + 3/5) / 3 = 1.7667 / 3 = 0.59
    ("random-2", [False, True, True, False, True], 0.59),
]


@pytest.mark.parametrize("name, verdicts, expected", PRECISION_CASES)
def test_context_precision_math(name, verdicts, expected):
    reply = ChunkRelevance(verdicts=[ChunkVerdict(chunk=i, relevant=v) for i, v in enumerate(verdicts, 1)])
    scorers = Scorers(FakeJudge([reply]))

    result = scorers.context_precision_at_k(make_case(), make_output(len(verdicts)))

    assert result.status == "ok"
    assert result.value == expected


# (name, is each ground truth claim supported by the chunks, hand-computed score)
RECALL_CASES = [
    # 2 of 2 claims supported = 1.00
    ("easy", [True, True], 1.0),
    # 1 of 3 = 0.33
    ("hard", [True, False, False], 0.33),
    # 1 of 2 = 0.50
    ("random-1", [True, False], 0.5),
    # 3 of 4 = 0.75
    ("random-2", [True, True, True, False], 0.75),
]


@pytest.mark.parametrize("name, supported, expected", RECALL_CASES)
def test_context_recall_math(name, supported, expected):
    claim_names = [f"claim {i}" for i in range(len(supported))]
    reply = ClaimSupport(verdicts=[ClaimVerdict(claim=c, supported=s) for c, s in zip(claim_names, supported)])
    scorers = Scorers(FakeJudge([reply]))

    result = scorers.context_recall(make_case(claims=claim_names), make_output(3))

    assert result.status == "ok"
    assert result.value == expected


def test_recall_without_claims_is_an_error():
    # the fake judge has no replies, so this also proves the judge is not asked
    scorers = Scorers(FakeJudge([]))

    result = scorers.context_recall(make_case(), make_output(3))

    assert result.status == "error"
    assert result.value is None


def test_unanswerable_is_skipped():
    # the fake judge has no replies: if a scorer called it, pop() would fail, so this also proves it is never asked
    scorers = Scorers(FakeJudge([]))
    case = make_case(tags=("unanswerable",), ground_truth=None)

    for result in [scorers.context_precision_at_k(case, make_output(3)), scorers.context_recall(case, make_output(3))]:
        assert result.status == "skipped"
        assert result.value is None


def test_app_crash_is_an_error_not_a_skip():
    # a crashed app has an empty answer: faithfulness must call that an error, not a skipped refusal
    scorers = Scorers(FakeJudge([]))
    crashed = SystemOutput(error_message="boom")

    results = [
        scorers.context_precision_at_k(make_case(), crashed),
        scorers.context_recall(make_case(), crashed),
        scorers.faithfulness(make_case(), crashed),
        scorers.answer_correctness(make_case(), crashed),
    ]

    for result in results:
        assert result.status == "error"
        assert result.value is None


def test_refusal_is_skipped_for_faithfulness():
    scorers = Scorers(FakeJudge([]))
    refusal = SystemOutput(answer="I don't know based on the provided documents.", chunks=[Chunk(text="t", page=1)])

    result = scorers.faithfulness(make_case(), refusal)

    assert result.status == "skipped"
