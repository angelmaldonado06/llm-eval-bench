from systems import get
from bench.datasets import load_dataset
from bench.runner import Runner
from bench.judge import Judge
from bench.scorers import Scorers

SHOW_JUDGE = True


class PrintingJudge(Judge):
    """A Judge that prints every verdict it returns, so the verdicts can be read by eye."""

    def ask(self, prompt, schema, **variables):
        result = super().ask(prompt, schema, **variables)
        print(f"  judge {schema.__name__}: {result}")
        return result


entry = get("ask-my-pdf")
test_cases = load_dataset(entry["dataset_path"])

chosen_test_cases = ["lease-09", "lease-20", "handbook-17", "handbook-20", "textbook-07"]
filtered_test_cases = [t for t in test_cases if t.id in chosen_test_cases]

ask_my_pdf_adapter = entry["adapter_class"](
    root=entry["settings"]["root"],
    app_version=entry["app_version"]
)

runner = Runner(system=ask_my_pdf_adapter)

outputs = runner.run(test_cases=filtered_test_cases)

scorers = Scorers(judge=PrintingJudge())

for test_case in filtered_test_cases:
    output = outputs[test_case.id]

    print("=+=+=+=+="*20)
    print(f"id: {test_case.id}")
    print(f"question: {test_case.question}")
    print(f"ground truth: {test_case.ground_truth}")
    print(f"answer: {output.answer}")
    print("chunks:")
    for index, chunk in enumerate(output.chunks, 1):
        print(f"\nchunk {index}: \n{chunk.text}")

    if SHOW_JUDGE:
        print("\njudge verdicts:")
        precision = scorers.context_precision_at_k(test_case, output)
        recall = scorers.context_recall(test_case, output)
        faithfulness = scorers.faithfulness(test_case, output)
        correctness = scorers.answer_correctness(test_case, output)
        print(f"\nscores: precision@k={precision}  recall={recall}  faithfulness={faithfulness}  correctness={correctness}")
