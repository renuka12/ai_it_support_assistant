"""Conversation state carried between LangGraph nodes and persisted across turns by the checkpointer."""

from __future__ import annotations

import operator
from typing import Annotated, Any, TypedDict

# Values for `pending_action`: what the assistant is waiting for from the user.
AWAIT_EMPLOYEE_ID = "await_employee_id"
AWAIT_TICKET_DETAILS = "await_ticket_details"
OFFER_TICKET_LOOKUP = "offer_ticket_lookup"
OFFER_CREATE_TICKET = "offer_create_ticket"
CONFIRM_TICKET = "confirm_ticket"
CONFIRM_DUPLICATE = "confirm_duplicate"

# Values for `route`: which node the decision node sends the turn to.
ROUTE_VERIFY_EMPLOYEE = "verify_employee"
ROUTE_KNOWLEDGE_SEARCH = "knowledge_search"
ROUTE_TICKET_LOOKUP = "ticket_lookup"
ROUTE_CREATE_TICKET = "create_ticket"
ROUTE_SYSTEM_STATUS = "system_status"
ROUTE_RESPOND = "generate_response"

# Values for `response_mode`: how the final response node should phrase the answer.
MODE_DETERMINISTIC = "deterministic"   # facts from tools / validation messages, rendered from templates
MODE_KNOWLEDGE = "knowledge"           # KB articles found; the LLM may phrase a grounded answer
MODE_CONVERSATION = "conversation"     # greeting / help / out of scope; no tool data involved


class AgentState(TypedDict, total=False):
    # --- persisted across turns (conversation memory) ---
    """The assistant's notepad: what it remembers about the chat plus scratch space for the current message."""
    messages: Annotated[list[dict[str, Any]], operator.add]
    employee: dict[str, Any] | None
    pending_action: str | None
    resume_intent: str | None
    ticket_draft: dict[str, Any]
    issue_category: str | None
    lookup_filter: dict[str, Any]          # set whenever a lookup is planned; kept while waiting for an ID

    # --- per-turn working fields (reset by the first node every turn) ---
    user_input: str
    intent: str
    intent_source: str
    entities: dict[str, Any]
    route: str
    tool_result: dict[str, Any] | None
    related_status: list[dict[str, Any]]
    response_parts: list[str]
    response_mode: str
    turn_actions: list[dict[str, Any]]
    final_response: str
