#implement RAGSystem, SystemOutput, Chunk schemas
from pydantic import BaseModel, Field
from bench.datasets import TestCase
from abc import ABC, abstractmethod


class Chunk(BaseModel):
    text: str = Field(..., description="text of the chunk")
    page: int = Field(..., description="page where the chunk was found")


class SystemOutput(BaseModel):
    # defaults describe a crashed question: empty answer, no chunks (see 2.4)
    answer: str = Field("", description="answer from rag app")
    chunks: list[Chunk] = Field([], description="list of all returned chunks, in ranked order")
    latency: float = Field(0.0, description="latency between request-response")
    error_message: str | None = Field(None, description="error if the question crashes")


class RAGSystem(ABC):
    def __init__(self, name: str, app_version: str):
        self.name = name
        self.app_version = app_version

    @abstractmethod
    def run(self, test_case: TestCase) -> SystemOutput:
        """Answer one question. Each app's subclass fills this in."""