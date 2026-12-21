from systems import get
from bench.datasets import load_dataset
from bench.runner import Runner
import statistics

entry = get("ask-my-pdf")
test_cases = load_dataset(entry["dataset_path"])

ask_my_pdf_adapter = entry["adapter_class"](
    root=entry["settings"]["root"],
    app_version=entry["app_version"]
)

runner = Runner(system=ask_my_pdf_adapter)

outputs = runner.run(test_cases=test_cases)

print(f"{len(outputs)} outputs")
count_error = [x for x in outputs.values() if x.error_message is not None]
print(f"{len(count_error)} errors")
latencies = [x.latency for x in outputs.values() if x.latency > 0.0]
print(f"{statistics.mean(latencies)} average latency")
print(f"question={test_cases[0].question}")
print(list(outputs.values())[0])

# outputs = {
#     0: SystemOutput(
#         answer: str = Field("", description="answer from rag app")
#         chunks: list[Chunk] = Field([], description="list of all returned chunks, in ranked order")
#         latency: float = Field(0.0, description="latency between request-response")
#         error_message: str | None = Field(None, description="error if the question crashes")
#     ),
#     1: SystemOutput(...)

# }