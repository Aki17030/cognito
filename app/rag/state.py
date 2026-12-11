from typing import List, Literal
from typing_extensions import TypedDict
from pydantic import BaseModel, Field
from langchain_core.documents import Document


class RouteDecision(BaseModel):
    route: Literal["kb", "direct"] = Field(
        description="kb for questions that should search uploaded documents; direct for greetings or casual chat"
    )


class EvidenceGrade(BaseModel):
    grade: Literal["good", "weak"] = Field(
        description="Whether retrieved evidence is sufficient to answer the question"
    )


class AgentState(TypedDict):
    question: str
    current_query: str
    session_id: str
    kb_docs: List[Document]
    kb_grade: str
    answer: str
    source_used: str
    retry_count: int
    trace: List[str]
    citations: List[dict]
