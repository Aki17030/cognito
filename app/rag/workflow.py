import logging
from pathlib import Path
from typing import Literal
from langgraph.graph import StateGraph, START, END
from app.core.config import get_settings
from app.rag.bedrock import create_chat_model
from app.rag.state import AgentState, RouteDecision, EvidenceGrade
from app.rag.vectorstore import get_retriever

logger = logging.getLogger(__name__)

_llm = None


def llm():
    """Return a cached Bedrock chat model instance."""
    global _llm
    if _llm is None:
        _llm = create_chat_model()
    return _llm


def _extract_text(response) -> str:
    content = getattr(response, "content", response)
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts = []
        for item in content:
            if isinstance(item, str):
                parts.append(item)
            elif isinstance(item, dict) and "text" in item:
                parts.append(item["text"])
        return "\n".join(parts)
    return str(content)


def add_trace(state: AgentState, message: str):
    return [*state.get("trace", []), message]


def route_question(state: AgentState):
    router = llm().with_structured_output(RouteDecision)
    decision = router.invoke(f"""
You route user messages for COGNITO, a private document-grounded Agentic RAG assistant.
Use kb for any factual, technical, analytical, policy, or topic-specific question that should be answered from uploaded documents.
Use direct only for greetings, thanks, or brief casual chat that requires no document lookup.
Question: {state['question']}
""")
    return {
        "source_used": decision.route,
        "trace": add_trace(state, f"Router → {decision.route.upper()}"),
    }


def route_after_router(state: AgentState) -> Literal["retrieve_kb", "direct_answer"]:
    return "retrieve_kb" if state["source_used"] == "kb" else "direct_answer"


def retrieve_kb(state: AgentState):
    docs = get_retriever(state.get("session_id") or None).invoke(state["current_query"])
    return {
        "kb_docs": docs,
        "trace": add_trace(state, f"Vector retrieval → {len(docs)} chunks"),
    }


def grade_kb(state: AgentState):
    if not state["kb_docs"]:
        return {
            "kb_grade": "weak",
            "trace": add_trace(state, "Evidence grade → WEAK (0 chunks)"),
        }

    grader = llm().with_structured_output(EvidenceGrade)
    context = "\n\n".join(
        f"Source: {d.metadata.get('source', 'unknown')}\n{d.page_content}"
        for d in state["kb_docs"]
    )
    grade = grader.invoke(f"""
You grade retrieval evidence for a document-grounded RAG system.
Question: {state['question']}
Retrieved document excerpts:
{context}

Return good only if the excerpts contain enough specific information to answer the question accurately.
Otherwise return weak.
""")
    return {
        "kb_grade": grade.grade,
        "trace": add_trace(state, f"Evidence grade → {grade.grade.upper()}"),
    }


def after_kb(state: AgentState) -> Literal["generate_from_kb", "rewrite_query", "insufficient"]:
    if state["kb_grade"] == "good":
        return "generate_from_kb"
    if state["retry_count"] < get_settings().max_retries:
        return "rewrite_query"
    return "insufficient"


def rewrite_query(state: AgentState):
    response = llm().invoke(f"""
Rewrite this question to improve semantic search over uploaded documents.
Preserve the original intent, add relevant keywords or synonyms, do not answer, and return only the rewritten query.
Question: {state['question']}
""")
    rewritten = _extract_text(response).strip()
    return {
        "current_query": rewritten,
        "retry_count": state["retry_count"] + 1,
        "trace": add_trace(state, f"Query rewrite → {rewritten}"),
    }


def generate_from_kb(state: AgentState):
    context = "\n\n".join(
        f"[Source: {d.metadata.get('source', 'unknown')}]\n{d.page_content}"
        for d in state["kb_docs"]
    )
    response = llm().invoke(f"""
You are COGNITO, a private document-grounded AI assistant.
Answer ONLY using the retrieved document excerpts below.
Be clear, concise, and structured. Do not invent facts or extrapolate beyond the provided text.
Question: {state['question']}

Retrieved Context:
{context}
""")
    answer = _extract_text(response)
    citations = []
    seen = set()
    for d in state["kb_docs"]:
        src = d.metadata.get("source", "Uploaded Document")
        if src not in seen:
            seen.add(src)
            citations.append({"title": Path(src).name, "url": "", "type": "document"})
    return {
        "answer": answer,
        "source_used": "documents",
        "citations": citations,
        "trace": add_trace(state, "Answer generation → DOCUMENTS"),
    }


def direct_answer(state: AgentState):
    response = llm().invoke(f"Respond briefly and naturally to: {state['question']}")
    answer = _extract_text(response)
    return {
        "answer": answer,
        "source_used": "direct",
        "trace": add_trace(state, "Direct response → no retrieval"),
    }


def insufficient(state: AgentState):
    return {
        "answer": (
            "I couldn't find enough reliable evidence in your indexed documents to answer "
            "confidently. Upload a relevant document or try rephrasing your question."
        ),
        "source_used": "insufficient_evidence",
        "trace": add_trace(state, "Stopped → insufficient reliable evidence"),
    }


def build_graph():
    graph = StateGraph(AgentState)
    for name, fn in {
        "route_question": route_question,
        "retrieve_kb": retrieve_kb,
        "grade_kb": grade_kb,
        "rewrite_query": rewrite_query,
        "generate_from_kb": generate_from_kb,
        "direct_answer": direct_answer,
        "insufficient": insufficient,
    }.items():
        graph.add_node(name, fn)

    graph.add_edge(START, "route_question")
    graph.add_conditional_edges(
        "route_question",
        route_after_router,
        {"retrieve_kb": "retrieve_kb", "direct_answer": "direct_answer"},
    )
    graph.add_edge("retrieve_kb", "grade_kb")
    graph.add_conditional_edges(
        "grade_kb",
        after_kb,
        {
            "generate_from_kb": "generate_from_kb",
            "rewrite_query": "rewrite_query",
            "insufficient": "insufficient",
        },
    )
    graph.add_edge("rewrite_query", "retrieve_kb")
    graph.add_edge("generate_from_kb", END)
    graph.add_edge("direct_answer", END)
    graph.add_edge("insufficient", END)
    return graph.compile()


agent_graph = build_graph()


def ask(question: str, session_id: str = ""):
    initial: AgentState = {
        "question": question,
        "current_query": question,
        "session_id": session_id,
        "kb_docs": [],
        "kb_grade": "",
        "answer": "",
        "source_used": "",
        "retry_count": 0,
        "trace": [],
        "citations": [],
    }
    return agent_graph.invoke(initial)
