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


def load_run():
    raise NotImplementedError("TODO")

def main():
    """
    reads the two paths from the command line
    laods the json into dicts
    calls comapre
    then saves and prints
    
    
    """
    raise NotImplementedError("TODO")


if __name__ == "__main__":
    main()