#implement RAGSystem, SystemOUtput, Chunk schemas
from pydantic import BaseModel, Field
from bench.datasets import TestCase    
from abc import ABC, abstractmethod
from langchain_core.tracers.context import collect_runs

class SystemOutput(BaseModel):
    answer: str = Field(..., description=" answer from rag app")
    chunks: Chunk = Field(..., descripion="list of all returned chunks")
    latency: float = Field(..., description="latency between request-response")
    error_message: str = Field(..., description="error if the quesions crashes")

class Chunk(BaseModel):
    text: str = Field(..., description="text of the chunk")
    page: str = Field(..., description="page where the chunk was found")

class RAGSystem(ABC):
    def __init__(self, name: str, app_version:str):
        self.name = name
        self.app_version = app_version

    @abstractmethod
    def run(self, test_case: TestCase) -> SystemOutput:
        """Answer one question. Each app's subclass fills this in."""