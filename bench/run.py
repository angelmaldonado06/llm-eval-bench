import argparse
import json
import os
from systems import get
from bench.datasets import load_dataset
from bench.runner import Runner
from bench.scorers import Scorers
from bench.judge import Judge
from datetime import datetime

'''
 
write build_report() and save_report()

build_report():
{
  "run_id": "2026-12-05_14-30-00",
  "header": {
    "app": "ask-my-pdf",
    "app_version": "v2",
    "description": "what changed in this version",
    "dataset_version": "golden_v1",
    "judge": {"model": "gpt-4o-mini", "temperature": 0.0}
  },
  "results": [
    {
    "id": "lease-01",
    "system_output": {
        "answer": "..",
        "chunks": [{"text": "...", "page": 3}],
        "latency": 0.0,
        "error_message": null
    },
    "scores": {
        "context_precision@k": {"value": 0.0, "status": "ok", "reason": null},
        "context_recall": {"value": null, "status": "skipped", "reason": "unanswerable question, no ground truth"},
        "faithfulness": {"value": null, "status": "error", "reason": "the judge did not reply, ..."},
        "answer_correctness": {"value": 0.0, "status": "ok", "reason": null}
      }
    },
    { "id": "lease-02", "...": "..." }   <- shorthand: one more full entry like the one above, one per question
  ],
  "summary": {
    "averages": {"context_precision@k": 0.0, "context_recall": 0.0, "faithfulness": 0.0, "answer_correctness": 0.0},
    "errors":  {"context_precision@k": 0, "context_recall": 0, "faithfulness": 0, "answer_correctness": 0},
    "skipped": {"context_precision@k": 0, "context_recall": 0, "faithfulness": 0, "answer_correctness": 0},
    "unreliable": false
  }
}

summary, for each metric, looking at the status of that metric in every result:
    averages = mean of the values with status ok (None if there are none)
    errors = count of status error
    skipped = count of status skipped
    unreliable (one flag for the whole run) = true if any metric has errors / (ok + errors) above 5%

build_report() reads the clock once: that one moment is the run_id (filename-safe, no colons).
It takes an optional "now" so tests can pass a fixed time.

save_report()
- only writes the report to runs/<run_id>.json

'''

def build_summary(results):
    """
    Turns the per-question results into the report summary, one metric at a time.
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

def build_report(header: dict, results:list[dict]) -> dict:
    summary = build_summary(results)

    run_report = {
        "run_id":datetime.now().strftime("%Y-%m-%d_%H-%M-%S"),
        "header":header,
        "results":results,
        "summary": summary

    }

    return run_report

def save_report(run_report: dict) -> str:
    # AskMyPDF does os.chdir(root), so a relative "runs/" would point into ask-my-pdf.
    # Anchor to the repo root from this file instead (same trick as the Runner).
    repo_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    runs_dir = os.path.join(repo_root, "runs")
    os.makedirs(runs_dir, exist_ok=True)

    path = os.path.join(runs_dir, run_report["run_id"] + ".json")
    with open(path, "w") as f:
        json.dump(run_report, f, indent=2)
    return path


def main():
    """
    parse --app and --dataset
    call registry.get() if app version is misisng refuse to run
    load the dataset,
    run the runner
    run the scorers
    call build report 
    call save report
    print short summary 
    """

    parser = argparse.ArgumentParser()
    parser.add_argument("--app", type=str, default="ask-my-pdf", help="app in registry you want to test")
    args = parser.parse_args()

    entry = get(args.app)
    test_cases = load_dataset(entry["dataset_path"])

    ask_my_pdf_adapter = entry["adapter_class"](
        root=entry["settings"]["root"],
        app_version=entry["app_version"]
    )

    runner = Runner(system=ask_my_pdf_adapter)

    outputs = runner.run(test_cases=test_cases) #dict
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
    for name, average in run_report["summary"]["averages"].items():
        print(f"{name}: average={average}, errors={run_report['summary']['errors'][name]}, skipped={run_report['summary']['skipped'][name]}")
    if run_report["summary"]["unreliable"]:
        print("WARNING: this run is unreliable (a metric has more than 5% errors)")

if __name__ == "__main__":
    main()