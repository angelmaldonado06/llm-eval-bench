from langchain_openai import ChatOpenAI
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from pydantic import BaseModel, Field, ValidationError
from dotenv import load_dotenv


load_dotenv()

class ClaimVerdict(BaseModel):
    claim: str = Field(..., description="the claim text, copied from the claims list")
    supported: bool = Field(..., description="true if the retrieved chunks support the claim")

class ChunkVerdict(BaseModel):
    chunk: int = Field(..., description="chunk number, counting from 1 in ranked order")
    relevant: bool = Field(..., description="true if the chunk is relevant to the question")

class ChunkRelevance(BaseModel):
    verdicts: list[ChunkVerdict] = Field(..., description="one verdict per retrieved chunk")

class Claims(BaseModel):
    claims: list[str] = Field(..., description="short, separate factual claims taken from the answer")

class ClaimSupport(BaseModel):
    verdicts: list[ClaimVerdict] = Field(..., description="one verdict per claim")

class Correctness(BaseModel):
    reason: str = Field(..., description="short explanation of why the answer got this score, written before the score")
    score: int = Field(..., ge=1, le=5, description="1 = wrong or missing key facts, 5 = fully correct and complete")


class Judge():
    # TODO: gpt-4o-mini is temporary. It is also the model the app under test uses (same family as the app).
    # Switch to a different family, one that accepts temperature 0, before calibration or the first real run.
    def __init__(self, model: str = "gpt-4o-mini", temperature: float = 0.0, max_retries: int = 3):
        self.model = model
        self.temperature = temperature
        self.max_retries = max_retries

        self.judge = ChatOpenAI(model=self.model, temperature=self.temperature)

    def ask(self, prompt: str, schema: ChunkRelevance | Claims | ClaimSupport | Correctness, **variables) -> ChunkRelevance | Claims | ClaimSupport | Correctness:
        # variables fill the {blanks} in the prompt, e.g. ask(RELEVANCE_PROMPT, ChunkRelevance, question=..., chunks=...)
        template = ChatPromptTemplate([
            ("system", "You are a strict evaluator. Your response should be JSON only, NO extra text. {error}"),
            ("human", prompt)
        ])

        chain = template | self.judge | StrOutputParser()
        error=""

        response = chain.invoke({**variables, "error":error})

        for i in range(self.max_retries):
            try:
                validated_data = schema.model_validate_json(response)
                break

            except ValidationError as e:
                if i == self.max_retries-1:
                    print(f"Judge failed validation, therefore it's skipped. {e}")
                    return None
                print(f"Retrying...")
                error += f"Try again: Fix your previous response {response} given the error {e}"
                response = chain.invoke({**variables, "error":error})
                continue

        return validated_data

    def get_judge(self):
        return {
            "model":self.model,
            "temperature":self.temperature
        }


if __name__ == "__main__":
    judge = Judge()

    print(judge.get_judge())
    # validated_data = judge.ask(prompt="Break this sentence into claims: Exercise improves heart health, sleep, and guarantees weight loss. Your output should be JSON format: {{'claims': ['claim1', 'claim2']}}", schema=Claims)
    # print(validated_data)