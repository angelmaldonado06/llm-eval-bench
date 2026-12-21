"""Runner cache tests, using a fake app so no real RAG app is called."""
from bench.runner import Runner
from bench.system import RAGSystem, SystemOutput
from bench.datasets import TestCase as Case  # alias: pytest tries to collect classes named Test*


class FakeSystem(RAGSystem):
    """Counts how many times the app was actually called."""

    def __init__(self, app_version: str = "v1", crash: bool = False):
        super().__init__(name="fake", app_version=app_version)
        self.crash = crash
        self.calls = 0

    def run(self, test_case: Case) -> SystemOutput:
        self.calls += 1
        if self.crash:
            return SystemOutput(error_message="boom")
        return SystemOutput(answer="fake answer", latency=0.1)


def make_case(id: str = "q1", question: str = "What is the notice period?") -> Case:
    return Case(id=id, question=question, doc="x.pdf", tags=["test"])


def test_same_version_reuses_cache(tmp_path):
    system = FakeSystem()
    runner = Runner(system, cache_dir=str(tmp_path))

    first = runner.run([make_case()])
    second = runner.run([make_case()])

    assert system.calls == 1  # second run came from the cache
    assert second["q1"] == first["q1"]  # and gives back the same answer


def test_new_app_version_calls_app_again(tmp_path):
    old_app = FakeSystem(app_version="v1")
    new_app = FakeSystem(app_version="v2")

    Runner(old_app, cache_dir=str(tmp_path)).run([make_case()])
    Runner(new_app, cache_dir=str(tmp_path)).run([make_case()])  # same folder, new version

    assert old_app.calls == 1
    assert new_app.calls == 1  # v2 did not reuse v1's answer


def test_crashed_answer_is_not_cached(tmp_path):
    system = FakeSystem(crash=True)
    runner = Runner(system, cache_dir=str(tmp_path))

    first = runner.run([make_case()])
    runner.run([make_case()])

    assert first["q1"].error_message == "boom"  # the crash is still returned
    assert system.calls == 2  # so the second run tried again
    assert list(tmp_path.glob("*.json")) == []  # nothing was saved
