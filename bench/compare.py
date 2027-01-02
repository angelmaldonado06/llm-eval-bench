import argparse, os, json, sys

def compare(run_a: dict, run_b: dict) -> dict:
    output = {}
    if run_a["header"]["dataset_version"] != run_b["header"]["dataset_version"]:
        raise ValueError("the runs use different datasets, so they can't be compared")

    output["run_a"] = run_a["run_id"]
    output["run_b"] = run_b["run_id"]
    output["dataset_version"] = run_a["header"]["dataset_version"]
    output["warnings"] = []

    if run_a["summary"]["unreliable"]:
        output["warnings"].append("run_a is flagged as unreliable")
    if run_b["summary"]["unreliable"]:
        output["warnings"].append("run_b is flagged as unreliable")

    if run_a["header"]["judge"] != run_b["header"]["judge"]:
        output["warnings"].append("the run used different judges")

    results_b = {result["id"]: result for result in run_b["results"]}

    output["metrics"] = {}
    output["missing_questions"] = {}
    for metric in run_a["results"][0]["scores"]:
        sum_a = 0
        sum_b = 0
        matched = 0
        missing = []

        for result_a in run_a["results"]:
            result_b = results_b.get(result_a["id"])

            if result_b and result_a["scores"][metric]["status"] == "ok" and result_b["scores"][metric]["status"] == "ok":
                matched += 1
                sum_a += result_a["scores"][metric]["value"]
                sum_b += result_b["scores"][metric]["value"]
            else:
                missing.append(result_a["id"])

        output["missing_questions"][metric] = missing

        if matched == 0:
            output["metrics"][metric] = {
                "average_a": None, "average_b": None, "difference": None,
                "matched": 0,
                "status": "ERROR",
                "ci_low": None, "ci_high": None      # Phase 2
            }
            continue

        average_a = sum_a / matched
        average_b = sum_b / matched
        difference = average_b - average_a

        if difference < -0.05:
            status = "FAIL"
        else:
            status = "PASS"

        output["metrics"][metric] = {
            "average_a": average_a, "average_b": average_b, "difference": difference,
            "matched": matched,
            "status": status,
            "ci_low": None, "ci_high": None      # Phase 2
        }

    if all(m["status"] == "PASS" for m in output["metrics"].values()):
        output["overall"] = "PASS"
    else:
        output["overall"] = "FAIL"

    return output


def load_run(path: str) -> dict:
    try:
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f)
    except (FileNotFoundError, json.JSONDecodeError):
        sys.exit(f"Error: could not read the run file {path}")


def save_comparison(comparison: dict) -> str:
    repo_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    compare_dir = os.path.join(repo_root, "runs", "compare")
    os.makedirs(compare_dir, exist_ok=True)

    path = os.path.join(compare_dir, comparison["run_a"] + "_vs_" + comparison["run_b"] + ".json")
    with open(path, "w") as f:
        json.dump(comparison, f, indent=2)
    return path


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--run_a", type=str, required=True, help="path of the baseline run report")
    parser.add_argument("--run_b", type=str, required=True, help="path of the new run report")
    args = parser.parse_args()

    run_a = load_run(args.run_a)
    run_b = load_run(args.run_b)

    try:
        comparison = compare(run_a, run_b)
    except ValueError as error:
        sys.exit(f"Error: {error}")

    path = save_comparison(comparison)

    print(f"saved {path}")
    for warning in comparison["warnings"]:
        print(f"WARNING: {warning}")
    for name, result in comparison["metrics"].items():
        print(f"{name}: difference={result['difference']}, matched={result['matched']}, {result['status']}")
        print(f"  left out: {len(comparison['missing_questions'][name])} questions")
    print(f"overall: {comparison['overall']}")


if __name__ == "__main__":
    #python -m bench.compare --run_a runs/<baseline>.json --run_b runs/<new>.json
    main()
