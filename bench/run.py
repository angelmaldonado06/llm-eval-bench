import argparse
import json
import os
from systems import get
from bench.datasets import load_dataset
from bench.runner import Runner
from bench.scorers import Scorers
from bench.judge import Judge
from datetime import datetime

def build_summary(results):
    """
    turns the per-question results into the report summary, one metric at a time.
    Reads only the status and value of each score, so it needs no judge and no app.
    averages = mean of the ok values (None if there are none)
    errors / skipped = how many questions had that status
    unreliable = one flag for the whole run, true if any metric has
                 errors / (ok + errors) above 5%
    """
    summary = {"averages": {}, "errors": {}, "skipped": {}, "unreliable": False}

    for name in results[0]["scores"]:
        statuses = [r["scores"][name]["status"] for r in results]
        values = [r["scores"][name]["value"] for r in results
                  if r["scores"][name]["status"] == "ok"]

        ok = statuses.count("ok")
        errors = statuses.count("error")

        summary["averages"][name] = sum(values) / len(values) if values else None
        summary["errors"][name] = errors
        summary["skipped"][name] = statuses.count("skipped")

        # skipped questions are not counted: only the ones this metric tried
        if ok + errors > 0 and errors / (ok + errors) > 0.05:
            summary["unreliable"] = True

    return summary

def build_report(header: dict, results:list[dict], now: datetime | None = None) -> dict:
    summary = build_summary(results)
    now = now or datetime.now()  

    run_report = {
        "run_id":now.strftime("%Y-%m-%d_%H-%M-%S"),
        "header":header,
        "results":results,
        "summary": summary
    }

    return run_report

def save_report(run_report: dict) -> str:
    # AskMyPDF does os.chdir(root), so a relative "runs/" would point into ask-my-pdf.
    # Anchor to the repo root from this file instead
    repo_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    runs_dir = os.path.join(repo_root, "runs")
    os.makedirs(runs_dir, exist_ok=True)

    path = os.path.join(runs_dir, run_report["run_id"] + ".json")
    with open(path, "w") as f:
        json.dump(run_report, f, indent=2)
    return path


def main():
    """
    Runs one registered app over its dataset, scores every answer, then saves and prints the run report.
    Nothing here names a specific app: a new app only needs a registry entry and an adapter.
    """

    parser = argparse.ArgumentParser()
    parser.add_argument("--app", type=str, default="ask-my-pdf", help="app in registry you want to test")
    args = parser.parse_args()

    entry = get(args.app)
    test_cases = load_dataset(entry["dataset_path"])

    adapter = entry["adapter_class"](
        root=entry["settings"]["root"],
        app_version=entry["app_version"]
    )

    runner = Runner(system=adapter)
    outputs = runner.run(test_cases=test_cases)
    judge=Judge()
    scorer = Scorers(judge=judge)

    header={
        "app":args.app,
        "app_version":entry["app_version"],
        "description":entry["description"],
        "dataset_version":os.path.splitext(os.path.basename(entry["dataset_path"]))[0],
        "judge":judge.get_judge()
    }
    
    results = []
    for test_case in test_cases:
        output = outputs[test_case.id]

        context_precision_at_k= scorer.context_precision_at_k(test_case, output)
        context_recall= scorer.context_recall(test_case, output)
        faithfulness= scorer.faithfulness(test_case, output)
        answer_correctness= scorer.answer_correctness(test_case, output)

        results.append({
            "id": test_case.id,
            "system_output": output.model_dump(),
            "scores": {
                "context_precision@k": context_precision_at_k.model_dump(),
                "context_recall": context_recall.model_dump(),
                "faithfulness": faithfulness.model_dump(),
                "answer_correctness": answer_correctness.model_dump()
            }
        })
    run_report = build_report(header, results)
    path = save_report(run_report)

    print(f"saved {path}")
    summary = run_report["summary"]
    for name, average in summary["averages"].items():
        print(f"{name}: average={average}, errors={summary['errors'][name]}, skipped={summary['skipped'][name]}")
    if summary["unreliable"]:
        print("WARNING: this run is unreliable (a metric has more than 5% errors)")

if __name__ == "__main__":
    main()