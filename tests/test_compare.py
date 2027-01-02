import pytest

from bench.compare import compare, load_run


def make_run(run_id, scores, unreliable=False, judge="gpt-6-luna", dataset_version="golden_v2"):
    """A minimal run with one metric "m". scores is a list of (status, value), one per question."""
    results = []
    for i, (status, value) in enumerate(scores):
        results.append({"id": f"q{i}", "scores": {"m": {"value": value, "status": status, "reason": None}}})
    return {
        "run_id": run_id,
        "header": {"dataset_version": dataset_version, "judge": {"model": judge}},
        "results": results,
        "summary": {"unreliable": unreliable},
    }


def ok(*values):
    return [("ok", v) for v in values]


# the rule

def test_identical_runs_pass():
    result = compare(make_run("a", ok(1.0, 0.5)), make_run("b", ok(1.0, 0.5)))
    assert result["metrics"]["m"]["difference"] == 0
    assert result["metrics"]["m"]["status"] == "PASS"
    assert result["overall"] == "PASS"


def test_big_drop_fails():
    result = compare(make_run("a", ok(1.0, 1.0)), make_run("b", ok(0.5, 0.5)))
    assert result["metrics"]["m"]["difference"] == -0.5
    assert result["metrics"]["m"]["status"] == "FAIL"
    assert result["overall"] == "FAIL"


def test_small_drop_passes():
    result = compare(make_run("a", ok(1.0, 1.0)), make_run("b", ok(0.96, 0.96)))
    assert result["metrics"]["m"]["status"] == "PASS"


def test_improvement_has_a_positive_difference():
    result = compare(make_run("a", ok(0.5, 0.5)), make_run("b", ok(1.0, 1.0)))
    assert result["metrics"]["m"]["difference"] == 0.5
    assert result["metrics"]["m"]["status"] == "PASS"


# the matching

def test_question_not_ok_in_both_runs_is_left_out():
    run_a = make_run("a", [("ok", 1.0), ("ok", 0.0), ("ok", 1.0)])
    run_b = make_run("b", [("ok", 1.0), ("error", None), ("skipped", None)])
    result = compare(run_a, run_b)
    assert result["metrics"]["m"]["matched"] == 1
    assert result["missing_questions"]["m"] == ["q1", "q2"]
    assert result["metrics"]["m"]["average_a"] == 1.0


def test_question_missing_from_run_b_is_left_out():
    result = compare(make_run("a", ok(1.0, 1.0)), make_run("b", ok(1.0)))
    assert result["metrics"]["m"]["matched"] == 1
    assert result["missing_questions"]["m"] == ["q1"]


def test_nothing_matched_is_an_error():
    run_a = make_run("a", [("ok", 1.0), ("skipped", None)])
    run_b = make_run("b", [("skipped", None), ("ok", 1.0)])
    result = compare(run_a, run_b)
    assert result["metrics"]["m"]["status"] == "ERROR"
    assert result["overall"] == "FAIL"


def test_one_failing_metric_fails_overall():
    run_a = make_run("a", ok(1.0))
    run_b = make_run("b", ok(1.0))
    run_a["results"][0]["scores"]["n"] = {"value": 1.0, "status": "ok", "reason": None}
    run_b["results"][0]["scores"]["n"] = {"value": 0.0, "status": "ok", "reason": None}
    result = compare(run_a, run_b)
    assert result["metrics"]["m"]["status"] == "PASS"
    assert result["metrics"]["n"]["status"] == "FAIL"
    assert result["overall"] == "FAIL"


# the checks

def test_unreliable_runs_are_named_in_the_warnings():
    good = make_run("a", ok(1.0))
    bad = make_run("b", ok(1.0), unreliable=True)
    assert compare(good, bad)["warnings"] == ["run_b is flagged as unreliable"]
    assert compare(bad, good)["warnings"] == ["run_a is flagged as unreliable"]
    assert len(compare(bad, bad)["warnings"]) == 2


def test_different_judges_warn_but_still_compare():
    result = compare(make_run("a", ok(1.0)), make_run("b", ok(1.0), judge="other-judge"))
    assert result["warnings"] == ["the run used different judges"]
    assert result["overall"] == "PASS"


def test_different_datasets_raise():
    with pytest.raises(ValueError):
        compare(make_run("a", ok(1.0)), make_run("b", ok(1.0), dataset_version="golden_v1"))


def test_load_run_stops_on_a_missing_file():
    with pytest.raises(SystemExit):
        load_run("runs/does_not_exist.json")
