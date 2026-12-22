"""
**Judge settings (all metrics)**

- Temperature 0; the judge is a different model family from the app under test.
- Every judge response is validated with Pydantic:
    - types must match (list of strings, true/false, integer 1–5)
    - the number of verdicts must equal the number of claims (or chunks)

- On failure: retry up to 3 times, with the validation error included in the prompt.
- If it still fails: mark the case as an error and exclude it (never score it 0).
- Report the error count per run; flag the run as unreliable if more than 5% of cases error.


Each metric asks the Judge questions, such as "is this chunk relevant?" The Judge answers in JSON. Pydantic validates it, with up to 3 retries.

**Judge** (class)

Owns: `model` , `temperature = 0` , `max_retries = 3` .

Method: `ask(prompt, schema)` . It sends the prompt, validates the JSON with Pydantic, and retries with the error fed back.

Why a class: it holds settings used on every call.


JUDGE OUTPUTS:

context precision@k: are the chunks releavnt?
    {
    "verdicts": [
        {"chunk": 1, "relevant": true}, 
        {"chunk": 2, "relevant": false},
        {"chunk": 3, "relevant": true}
    ]
    }

context recall & faithfulness:
    breaking into claims:
    {
        "claims": ["exercise improves heart health", "exercise improves sleep","exercise guarantees weight loss"]
    }
    is each claim supported by the chunks?
    {
        "verdicts": [
            {"claim": "exercise improves heart health", "supported": true},
            {"claim": "exercise improves sleep", "supported": true},
            {"claim": "exercise guarantees weight loss", "supported": false}
        ]
    }
    

Answer Correctness: the judge identifies correct and missing facts
    {
        "score": 3,
        "reason": "The response correctly mentions heart health and sleep, but omits stress reduction and makes an incorrect claim about guaranteed weight loss."
    }

"""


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
    score: int = Field(..., ge=1, le=5, description="1 = wrong or missing key facts, 5 = fully correct and complete")
    reason: str = Field(..., description="short explanation of why the answer got this score")


class Judge():
    # TODO: gpt-4o-mini is temporary. It is also the model the app under test uses (same family as the app).
    # Switch to a different family, one that accepts temperature 0, before calibration or the first real run.
    def __init__(self, model: str = "gpt-4o-mini", temperature: float = 0.0, max_retries: int = 3):
        self.model = model
        self.temperature = temperature
        self.max_retries = max_retries

        self.judge = ChatOpenAI(model=self.model, temperature=self.temperature)

    def ask(self, prompt: str, schema: ChunkRelevance | Claims | ClaimSupport | Correctness):
        template = ChatPromptTemplate([
            ("system", "You are a strict evaluator. Your response should be JSON only, NO extra text. {error}"),
            ("human", prompt)
        ])

        chain = template | self.judge | StrOutputParser()
        error=""

        response = chain.invoke({"error":error})

        for i in range(self.max_retries):
            try:
                validated_data = schema.model_validate_json(response)
                print("Validated!")
                break

            except ValidationError as e:
                if i == self.max_retries-1:
                    print(f"Judge failed validation, therefore it's skipped. {e}")
                    return None
                print(f"Retrying...")
                error += f"Try again: Fix your previous response {response} given the error {e}"
                response = chain.invoke({"error":error})
                continue

        return validated_data


if __name__ == "__main__":
    judge = Judge()

    validated_data = judge.ask(prompt="Break this sentence into claims: Exercise improves heart health, sleep, and guarantees weight loss. Your output should be JSON format: {{'claims': ['claim1', 'claim2']}}", schema=Claims)
    print(validated_data)