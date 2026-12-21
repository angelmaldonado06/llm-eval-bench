"""Write the `Runner`  with the cache keyed by `app_version`  + question, and don't cache crashed answers (2–3 hrs)
- the runner takes the test cases one at a time
- for each question, it checks the cache. if this app version already ansawered this question, it reuses the saved results and skips the app
- if not, it sends the question to the adapter. the adapter calls the rag app by direct import and gets back the answer and the retrieved chunks. it returns them in the benchs standard shape: answer, chunks and latency
- the runner saves the result, so the next run can reuse it

"""

"""Run a system over a dataset, cache outputs by (system version, prompt version, input)."""
from bench.system import RAGSystem, SystemOutput
from bench.datasets import TestCase
import hashlib
import json
import os


class Runner():
    def __init__(self, system: RAGSystem, cache_dir: str = "runs/cache"):
        self.system = system
        # TODO: AskMyPDF does os.chdir(root) before Runner is built, so this relative "runs/cache" may land inside ask-my-pdf. Fix later (anchor to __file__).
        self.cache_dir = os.path.abspath(cache_dir)
        os.makedirs(self.cache_dir, exist_ok=True)

    def run(self, test_cases: list[TestCase]):
        #has the loop, the hit/miss check and the saving

        outputs = {}
        for i, test_case in enumerate(test_cases, 1):

            path=self.cache_path(test_case)
            if os.path.exists(path):
                with open(path) as f:
                    output = SystemOutput.model_validate(json.load(f))
            else: 
                try: 
                    output = self.system.run(test_case)
                except Exception as e:
                    output = SystemOutput(error_message=str(e))
                if output.error_message is None:  # crashed answers are not cached
                    with open(path, "w") as f:
                        f.write(output.model_dump_json())

            outputs[test_case.id] = output

            print(f"{i}/{len(test_cases)} {test_case.id}" + ("" if output.error_message is None else " ERROR")) #prints progress to terminal

        return outputs


    def cache_path(self, test_case: TestCase):
        #builds the file path (app_version + question, hashed)
        raw = "\x1f".join([self.system.app_version, test_case.question]) #special separator char
        cache = hashlib.sha256(raw.encode("utf-8")).hexdigest() #file name used to store the response

        return os.path.join(self.cache_dir, cache + ".json")