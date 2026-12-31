from datetime import datetime

from bench.run import build_report, build_summary


def result(status, value=None):
    """One question with a single metric, so each test only sets up what it checks."""
    return {"id": "q", "scores": {"m": {"value": value, "status": status, "reason": None}}}


def test_averages_use_only_ok_values():
    results = [result("ok", 1.0), result("ok", 0.5), result("skipped"), result("error")]
    assert build_summary(results)["averages"]["m"] == 0.75


def test_average_is_none_when_nothing_was_scored():
    results = [result("skipped"), result("error")]
    assert build_summary(results)["averages"]["m"] is None


def test_errors_and_skipped_are_counted():
    results = [result("ok", 1.0), result("skipped"), result("skipped"), result("error")]
    summary = build_summary(results)
    assert summary["errors"]["m"] == 1
    assert summary["skipped"]["m"] == 2


def test_unreliable_above_5_percent_errors():
    results = [result("ok", 1.0)] * 18 + [result("error")] * 2  # 10%
    assert build_summary(results)["unreliable"] is True


def test_not_unreliable_at_or_below_5_percent_errors():
    results = [result("ok", 1.0)] * 19 + [result("error")]  # exactly 5%
    assert build_summary(results)["unreliable"] is False


def test_skipped_questions_do_not_count_toward_the_error_rate():
    # 2 errors out of 30 attempted is 6.7%. Counting the 100 skipped would hide it (1.5%).
    results = [result("ok", 1.0)] * 28 + [result("error")] * 2 + [result("skipped")] * 100
    assert build_summary(results)["unreliable"] is True


def test_unreliable_is_flagged_if_any_one_metric_is_bad():
    good = {"value": 1.0, "status": "ok", "reason": None}
    bad = {"value": None, "status": "error", "reason": None}
    results = [{"id": "q", "scores": {"a": good, "b": bad}}]  # b: 1 error out of 1
    assert build_summary(results)["unreliable"] is True


def test_fixed_now_gives_a_fixed_run_id():
    report = build_report({"app": "x"}, [result("ok", 1.0)], now=datetime(2026, 12, 5, 14, 30, 0))
    assert report["run_id"] == "2026-12-05_14-30-00"


def test_report_has_header_results_and_summary():
    header = {"app": "x"}
    results = [result("ok", 1.0)]
    report = build_report(header, results)
    assert report["header"] == header
    assert report["results"] == results
    assert report["summary"]["averages"]["m"] == 1.0
