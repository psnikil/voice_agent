"""LangGraph construction and invocation helpers."""

from __future__ import annotations

from langgraph.graph import END, START, StateGraph

from voice_agent.schemas import WorkflowSource, WorkflowState
from voice_agent.workflow.nodes import (
    live_voice_node,
    router_node,
    summarize_node,
    transcribe_file_node,
)


def _route_from_source(state: WorkflowState) -> str:
    source = state.get("source", WorkflowSource.LOCAL_FILE)
    if source == WorkflowSource.LIVE_VOICE:
        return "live_voice"
    return "local_file"


def build_graph():
    """Build and compile the source-routed workflow graph."""

    workflow = StateGraph(WorkflowState)
    workflow.add_node("router", router_node)
    workflow.add_node("live_voice", live_voice_node)
    workflow.add_node("transcribe_file", transcribe_file_node)
    workflow.add_node("summarize", summarize_node)
    workflow.add_edge(START, "router")
    workflow.add_conditional_edges(
        "router",
        _route_from_source,
        {
            "live_voice": "live_voice",
            "local_file": "transcribe_file",
        },
    )
    workflow.add_edge("live_voice", END)
    workflow.add_edge("transcribe_file", "summarize")
    workflow.add_edge("summarize", END)
    return workflow.compile()


def invoke_workflow(
    user_input: str,
    *,
    source: WorkflowSource = WorkflowSource.LOCAL_FILE,
    stop_key: str | None = None,
) -> WorkflowState:
    """Invoke workflow and return the final graph state."""

    normalized_input = user_input.strip()
    if source == WorkflowSource.LOCAL_FILE and not normalized_input:
        raise ValueError("Input cannot be empty.")
    graph = build_graph()
    return graph.invoke(
        {
            "user_input": normalized_input,
            "source": source,
            "stop_key": stop_key,
        }
    )
