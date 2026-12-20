"""Assembles the LangGraph workflow and exposes a small facade used by the UI and CLI."""

from __future__ import annotations

import logging
from typing import Any

from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import END, START, StateGraph

from ..config import Settings, get_settings
from ..tools import Toolbox
from .llm import OpenAIClient
from .nodes import AgentNodes
from .state import (
    ROUTE_CREATE_TICKET, ROUTE_KNOWLEDGE_SEARCH, ROUTE_RESPOND, ROUTE_SYSTEM_STATUS, ROUTE_TICKET_LOOKUP,
    ROUTE_VERIFY_EMPLOYEE, AgentState,
)

logger = logging.getLogger(__name__)

TOOL_ROUTES = [ROUTE_VERIFY_EMPLOYEE, ROUTE_KNOWLEDGE_SEARCH, ROUTE_TICKET_LOOKUP, ROUTE_CREATE_TICKET,
               ROUTE_SYSTEM_STATUS, ROUTE_RESPOND]


def route_from_plan(state: AgentState) -> str:
    """After the decision step, tell the workflow which step to go to next."""
    route = state.get("route")
    return route if route in TOOL_ROUTES else ROUTE_RESPOND


def route_after_verification(state: AgentState) -> str:
    """After the employee is verified, continue with what the user originally asked"""
    route = state.get("route")
    return route if route in (ROUTE_TICKET_LOOKUP, ROUTE_CREATE_TICKET) else ROUTE_RESPOND


def build_graph(nodes: AgentNodes, checkpointer: Any | None = None):
    """Connect all the steps into one LangGraph workflow: understand, decide, use a tool, reply."""
    graph = StateGraph(AgentState)
    graph.add_node("understand_request", nodes.understand_request)
    graph.add_node("plan_next_step", nodes.plan_next_step)
    graph.add_node(ROUTE_VERIFY_EMPLOYEE, nodes.verify_employee)
    graph.add_node(ROUTE_KNOWLEDGE_SEARCH, nodes.knowledge_search)
    graph.add_node(ROUTE_TICKET_LOOKUP, nodes.ticket_lookup)
    graph.add_node(ROUTE_CREATE_TICKET, nodes.create_ticket)
    graph.add_node(ROUTE_SYSTEM_STATUS, nodes.system_status)
    graph.add_node(ROUTE_RESPOND, nodes.generate_response)

    graph.add_edge(START, "understand_request")
    graph.add_edge("understand_request", "plan_next_step")
    graph.add_conditional_edges("plan_next_step", route_from_plan, {r: r for r in TOOL_ROUTES})
    graph.add_conditional_edges(ROUTE_VERIFY_EMPLOYEE, route_after_verification,
                                {r: r for r in (ROUTE_TICKET_LOOKUP, ROUTE_CREATE_TICKET, ROUTE_RESPOND)})
    for tool_node in (ROUTE_KNOWLEDGE_SEARCH, ROUTE_TICKET_LOOKUP, ROUTE_CREATE_TICKET, ROUTE_SYSTEM_STATUS):
        graph.add_edge(tool_node, ROUTE_RESPOND)
    graph.add_edge(ROUTE_RESPOND, END)
    return graph.compile(checkpointer=checkpointer)


class ITSupportAgent:
    """The front door to the assistant, used by the web page and the terminal demo."""

    def __init__(self, settings: Settings | None = None, toolbox: Toolbox | None = None,
                 llm: OpenAIClient | None = None) -> None:
        """Set up the assistant: load settings, open the tools, connect to OpenAI if a key is"""
        self.settings = settings or get_settings()
        self.toolbox = toolbox or Toolbox.from_settings(self.settings)
        if llm is None and self.settings.llm_enabled:
            llm = OpenAIClient(self.settings)
        self.llm = llm
        self.nodes = AgentNodes(self.settings, self.toolbox, llm)
        self.graph = build_graph(self.nodes, checkpointer=InMemorySaver())

    @property
    def mode(self) -> str:
        """A short label saying whether the AI model or the offline rules are being used."""
        return f"OpenAI ({self.settings.openai_model})" if self.llm else "Offline rule-based"

    def chat(self, thread_id: str, user_input: str) -> dict[str, Any]:
        """Handle one message from the user and return the reply."""
        config = {"configurable": {"thread_id": thread_id}}
        try:
            state = self.graph.invoke({"user_input": user_input}, config=config)
            return {"response": state["final_response"], "actions": state.get("turn_actions", []),
                    "intent": state.get("intent"), "ok": True}
        except Exception as exc:  # noqa: BLE001 - the UI must always get a reply
            logger.exception("Graph execution failed")
            return {"response": "⚠️ Sorry, something went wrong while processing your request. Nothing was changed. "
                                "Please try again.",
                    "actions": [{"step": "error", "detail": f"{type(exc).__name__}: {exc}", "ok": False}],
                    "intent": None, "ok": False}

    def memory(self, thread_id: str) -> dict[str, Any]:
        """Show what the assistant currently remembers about a chat (employee, pending question,"""
        values = self.graph.get_state({"configurable": {"thread_id": thread_id}}).values
        employee = values.get("employee")
        return {
            "employee": f"{employee['full_name']} ({employee['employee_id']})" if employee else None,
            "pending_action": values.get("pending_action"),
            "issue_category": values.get("issue_category"),
            "ticket_draft": values.get("ticket_draft") or {},
            "turns": len([m for m in values.get("messages", []) if m["role"] == "user"]),
        }
