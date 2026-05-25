"""LangGraph construction and invocation helpers."""

from __future__ import annotations

from langgraph.graph import END, START, StateGraph

from voice_agent.schemas import WorkflowState
from voice_agent.workflow.nodes import summarize_node, transcribe_node


def build_graph():
    """Build and compile the two-node summarization workflow graph."""

    workflow = StateGraph(WorkflowState)
    workflow.add_node("transcribe", transcribe_node)
    workflow.add_node("summarize", summarize_node)
    workflow.add_edge(START, "transcribe")
    workflow.add_edge("transcribe", "summarize")
    workflow.add_edge("summarize", END)
    return workflow.compile()


def invoke_workflow(user_input: str) -> WorkflowState:
    """Invoke workflow and return the final graph state."""

    normalized_input = user_input.strip()
    if not normalized_input:
        raise ValueError("Input cannot be empty.")
    graph = build_graph()
    return graph.invoke({"user_input": normalized_input})
