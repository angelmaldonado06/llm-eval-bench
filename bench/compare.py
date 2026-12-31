

def compare(run_a: dict, run_b: dict) -> dict:
    """
    {
        "run_id": "2026-12-05_14-30-00",
        "header": {
            "app": "ask-my-pdf",
            "app_version": "v2",
            "description": "what changed in this version",
            "dataset_version": "golden_v1",
            "judge": `"judge": {"model": "gpt-6-luna"}` (no temperature, and no comma at the end of the line)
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
                    "context_recall": {"value": 0.0, "status": "ok", "reason": null},
                    "faithfulness": {"value": 0.0, "status": "ok", "reason": null},
                    "answer_correctness": {"value": 0.0, "status": "ok", "reason": null}`
                }
            },
            { "id": "lease-02", 
            "...": "..." }
        ],
        "summary": {
            "averages": {"context_precision@k": 0.0, "context_recall": 0.0, "faithfulness": 0.0, "answer_correctness": 0.0},
            "errors":  {"context_precision@k": 0, "context_recall": 0, "faithfulness": 0, "answer_correctness": 0},
            "skipped": {"context_precision@k": 0, "context_recall": 0, "faithfulness": 0, "answer_correctness": 0},
            "unreliable": false
        }
    }
    
    compare the key-valuek results from the run
    for one metric, we find the id that is "ok" in BOTH runs
    average run A's scores on those ids and average run B's scores on the same ids
    take B - A

    same dataset version?
    no - stop: error diff datasets
    yes - warn if a run is unreliable - unreliable is found in summary["unreliable"]: bool
    continue
    match questions by id
    loop over results["id"]
        check whether the ids in both runs match
        if not:
            error
        
        if unreliable:
            add to output which run is flagged as unreliable
        
        if diff judges:
            add to output that the run used diff judges
        
        
        
        for run[scores] for each metric
            sum_a = 0
            sub_b = 0
            difference = 0

            first, find the ids that are ok with both metric

            if scores[context_precision@k][status] == "ok" for both:
                add a's value to the overal sum of run a context precision, b's value to sum of run b and 1 to matched
            not: 
                append the id to missing list

            context_recall
            faithfulness
            answer_correctnetss

            after loop:
            if matched is 0:
                status= error
        
            average a = sum a / count 
            average b = sum b / count
            difference = average a - average b
        
            if difference is less than -0.05:
                status= fail
            else:
                status=pass

            output[metrics] = {
                metric = {
                    "average_a":average a, "average_b": average b, "difference": difference,
                    "matched": matched,                       # questions scored ok in both runs
                    "status": status,                    # PASS / FAIL / ERROR
                    "ci_low": null, "ci_high": null      # Phase 2
                }
            }

            next metric

    """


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