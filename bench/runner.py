from bench.system import RAGSystem, SystemOutput
from bench.datasets import TestCase
import hashlib
import json
import os


class Runner():
    def __init__(self, system: RAGSystem, cache_dir: str = "runs/cache"):
        self.system = system
        # AskMyPDF does os.chdir(root) before Runner is built, so a relative cache_dir is anchored to the
        # repo root (found from this file, which chdir can't move). An absolute cache_dir is kept as is.
        repo_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        self.cache_dir = os.path.join(repo_root, cache_dir)
        os.makedirs(self.cache_dir, exist_ok=True)

    def run(self, test_cases: list[TestCase]) -> dict:
        #has the loop, the hit/miss check and the saving

        outputs = {}
        cache_hits = 0
        for i, test_case in enumerate(test_cases, 1):

            path=self.cache_path(test_case)
            if os.path.exists(path):
                cache_hits += 1
                with open(path) as f:
                    output = SystemOutput.model_validate(json.load(f))
            else: 
                try: 
                    output = self.system.run(test_case) #call the app per question
                except Exception as e:
                    output = SystemOutput(error_message=str(e))
                if output.error_message is None:  # crashed answers are not cached
                    with open(path, "w") as f:
                        f.write(output.model_dump_json())

            outputs[test_case.id] = output

            print(f"{i}/{len(test_cases)} {test_case.id}" + ("" if output.error_message is None else " ERROR")) #prints progress to terminal

        if cache_hits:  # makes a stale run visible: the app was not asked again for these
            print(f"using cached answers for app_version {self.system.app_version} ({cache_hits}/{len(test_cases)} from cache)")

        return outputs


    def cache_path(self, test_case: TestCase):
        #builds the file path (app_version + question, hashed)
        raw = "\x1f".join([self.system.app_version, test_case.question]) #special separator char
        cache = hashlib.sha256(raw.encode("utf-8")).hexdigest() #file name used to store the response

        return os.path.join(self.cache_dir, cache + ".json")