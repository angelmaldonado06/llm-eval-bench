#askmypdf.run inherits from ragsystem.run()
from bench.system import RAGSystem, SystemOutput, Chunk
from bench.datasets import TestCase
import os, sys, time
from langchain_core.tracers.context import collect_runs


class AskMyPDF(RAGSystem):
    def __init__(self, root: str, app_version:str):
        super().__init__(name="ask-my-pdf", app_version=app_version)
        self.root = root

        # ask-my-pdf reads its storage/ folder with relative paths, so run from its folder.
        # This changes the working directory for the whole process: keep the bench's runs/cache path absolute.
        os.chdir(root)
        sys.path.insert(0, os.path.join(root, "src"))
        from app import ask
        self.ask = ask  # keep it on self so run() can use it

    def run(self, test_case: TestCase) -> SystemOutput:
        pdf = os.path.join(self.root, "test_data", test_case.doc)

        start_time = time.perf_counter()

        try: 
            with collect_runs() as cb: #recording everything that happens inside this block
                answer = self.ask(pdf, test_case.question)

            docs = []  # stays empty if no retriever run is found
            for run in cb.traced_runs:
                if run.run_type == "retriever":
                    docs = run.outputs['documents']
                    break

            print(answer)
            print(len(docs), "chunks")

            chunks=[]
            for d in docs:
                chunks.append(
                    Chunk(
                        text=d.page_content,
                        page=d.metadata.get("page_label")
                    )
                )
        except Exception as e: 
            return SystemOutput(
                answer="",
                chunks=[],
                latency=0,
                error_message=str(e)
            )
        
        end_time = time.perf_counter()

        return SystemOutput(
            answer=answer,
            chunks=chunks,
            latency=end_time - start_time,
            error_message=None
        )

if __name__ == "__main__":
    app_v1 = AskMyPDF("/Users/angelmaldonado/Documents/projects/ask-my-pdf", "v1")
    test_case1 = TestCase(
        id="textbook-10",     
        question="How do L1 and L2 regularization differ?",
        doc="ino.pdf",
        ground_truth="L2 (ridge/weight decay) adds squared weights and shrinks them toward zero; L1 (lasso) adds absolute weights and can drive some weights exactly to zero, giving sparse models.",
        tags=["fact"],
        source="5.3 Regularization",
        source_pages=[3],
    )
    print(app_v1.run(test_case1))