"""LangGraph construction and invocation helpers."""

from __future__ import annotations

from langgraph.graph import END, START, StateGraph

from voice_agent.schemas import WorkflowState
from voice_agent.utils.langsmith_tracing import configure_langsmith_tracing
from voice_agent.workflow.nodes import deep_agent_node, live_voice_node


def _route_after_voice(state: WorkflowState) -> str:
    if state.get("should_exit"):
        return END
    return "deep_agent"


def build_graph():
    """Build and compile the voice loop: live_voice <-> deep_agent until quit."""

    workflow = StateGraph(WorkflowState)
    workflow.add_node("live_voice", live_voice_node)
    workflow.add_node("deep_agent", deep_agent_node)
    workflow.add_edge(START, "live_voice")
    workflow.add_conditional_edges(
        "live_voice",
        _route_after_voice,
        {
            "deep_agent": "deep_agent",
            END: END,
        },
    )
    workflow.add_edge("deep_agent", "live_voice")
    return workflow.compile()


def invoke_workflow() -> WorkflowState:
    """Run the voice session graph until the user says quit."""

    configure_langsmith_tracing()
    graph = build_graph()
    return graph.invoke({})
