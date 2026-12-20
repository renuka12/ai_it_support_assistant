"""The workflow steps: code makes every decision, the AI only understands messages and words answers."""

from __future__ import annotations

import json
import logging
from typing import Any

from ..config import Settings
from ..tools import Toolbox
from ..tools.categories import OPEN_STATUSES, guess_category
from . import responses as tpl
from .intent import ACTIONABLE_INTENTS, IntentParser
from .llm import LLMError, OpenAIClient
from .state import (
    AWAIT_EMPLOYEE_ID, AWAIT_TICKET_DETAILS, CONFIRM_DUPLICATE, CONFIRM_TICKET, MODE_CONVERSATION,
    MODE_DETERMINISTIC, MODE_KNOWLEDGE, OFFER_CREATE_TICKET, OFFER_TICKET_LOOKUP, ROUTE_CREATE_TICKET,
    ROUTE_KNOWLEDGE_SEARCH, ROUTE_RESPOND, ROUTE_SYSTEM_STATUS, ROUTE_TICKET_LOOKUP, ROUTE_VERIFY_EMPLOYEE,
    AgentState,
)

logger = logging.getLogger(__name__)

KNOWLEDGE_SYSTEM_PROMPT = """You are the IT Support Assistant for {organisation}.
Answer the employee using ONLY the knowledge-base articles and system-status data provided.

Format (Markdown):
1. Start with the line "📚 **Retrieved from the knowledge base**", then give the relevant steps from the
   article(s), citing the article ID (e.g. KB-001) and keeping URLs, names and numbers exactly as written.
2. If a related service status is provided and it is not operational, add "🖥️ **Retrieved from system status**"
   and state it exactly as given.
3. Do not add tips, suggestions or advice of your own. Include only what is in the articles and status data.
Never invent ticket numbers, ticket statuses, people, URLs or policies. Be concise and friendly.
"""

CONVERSATION_SYSTEM_PROMPT = """You are the IT Support Assistant for {organisation}.
You can: answer IT how-to questions from the knowledge base, check an employee's support tickets,
raise new tickets, and report system status. Ticket actions require the employee's ID (format like EMP1024).
In this turn no tool was used, so do NOT claim to have checked anything and never invent ticket IDs,
statuses or system information. Reply briefly (1-4 sentences). If the request is not about workplace IT,
politely say it is outside what you can help with and mention what you can do.
"""


def _action(step: str, detail: str, **extra: Any) -> dict[str, Any]:
    """Make one entry for the 'behind the scenes' log (which step, what happened, plus any extra details)."""
    return {"step": step, "detail": detail, **extra}


class AgentNodes:
    """All the steps ('nodes') of the assistant's workflow."""
    def __init__(self, settings: Settings, toolbox: Toolbox, llm: OpenAIClient | None) -> None:
        """Give the steps access to the settings, the tools, the AI helper (if any) and the message parser."""
        self.settings = settings
        self.tools = toolbox
        self.llm = llm
        self.parser = IntentParser(settings, llm)

    # ------------------------------------------------------------------ helpers
    def _history(self, state: AgentState) -> list[dict[str, str]]:
        """Return the last few messages of the conversation (how many is set by HISTORY_WINDOW)."""
        window = self.settings.history_window
        return [{"role": m["role"], "content": m["content"]} for m in state.get("messages", [])[-window:]]

    @staticmethod
    def _actions(state: AgentState, *new: dict[str, Any]) -> list[dict[str, Any]]:
        """Return this message's behind-the-scenes log with new entries added on the end."""
        return [*state.get("turn_actions", []), *new]

    @staticmethod
    def _parts(state: AgentState, *new: str) -> list[str]:
        """Return the pieces of the reply built so far, with new pieces added on the end."""
        return [*state.get("response_parts", []), *new]

    def _ask_for_employee_id(self, state: AgentState, resume_intent: str, reason: str) -> dict[str, Any]:
        """Ask the user for their employee ID and remember what they wanted to do,"""
        return {
            "route": ROUTE_RESPOND,
            "pending_action": AWAIT_EMPLOYEE_ID,
            "resume_intent": resume_intent,
            "response_parts": self._parts(state, f"{reason} What is your employee ID? (format: EMP1234)"),
            "turn_actions": self._actions(state, _action("decide", "Employee ID required but missing → asking user")),
        }

    @staticmethod
    def _merge_draft(state: AgentState, entities: dict[str, Any], new_issue: bool) -> dict[str, Any]:
        """Update the ticket being drafted with any new details from the message (description,"""
        draft = {} if new_issue else dict(state.get("ticket_draft") or {})
        for field, key in (("description", "issue_description"), ("category", "category"), ("priority", "priority")):
            if entities.get(key):
                draft[field] = entities[key]
        if new_issue or entities.get("issue_description") or entities.get("category"):
            # Details changed: any earlier duplicate check or confirmation no longer applies.
            draft.pop("confirmed", None)
            draft.pop("duplicate_override", None)
        return draft

    # ------------------------------------------------------- 1. understand input
    def understand_request(self, state: AgentState) -> dict[str, Any]:
        """STEP 1 - Work out what the user wants and which details (IDs, category) they gave."""
        user_input = state["user_input"].strip()
        context = {
            "history": self._history(state),
            "pending_action": state.get("pending_action"),
            "has_employee": bool(state.get("employee")),
        }
        parsed, source, warning = self.parser.parse(user_input, context)
        entities = parsed.model_dump(exclude={"intent"})
        actions = [_action("understand", f"Intent: **{parsed.intent}** (via {source})",
                           entities={k: v for k, v in entities.items() if v})]
        if warning:
            actions.append(_action("understand", f"LLM unavailable, used rule-based parser: {warning}", ok=False))
        return {
            # Reset per-turn working fields; persisted memory fields are left untouched.
            "messages": [{"role": "user", "content": user_input}],
            "intent": parsed.intent,
            "intent_source": source,
            "entities": entities,
            "route": "",
            "tool_result": None,
            "related_status": [],
            "response_parts": [],
            "response_mode": MODE_DETERMINISTIC,
            "turn_actions": actions,
            "final_response": "",
        }

    # ------------------------------------------------- 2. decision / planning node
    def plan_next_step(self, state: AgentState) -> dict[str, Any]:
        """STEP 2 - Decide which tool to use next, based on the request and what the assistant remembers."""
        intent = state["intent"]
        entities = state.get("entities", {})
        pending = state.get("pending_action")
        employee = state.get("employee")
        candidate_id = entities.get("employee_id")

        # A new employee ID always gets verified first; remember what the user was trying to do.
        if candidate_id and (not employee or employee["employee_id"] != candidate_id):
            resume = intent if intent in ACTIONABLE_INTENTS else (
                state.get("resume_intent") if pending == AWAIT_EMPLOYEE_ID else None)
            update: dict[str, Any] = {"route": ROUTE_VERIFY_EMPLOYEE, "resume_intent": resume}
            if intent in ACTIONABLE_INTENTS:
                update["ticket_draft"] = self._merge_draft(state, entities, new_issue=intent == "report_issue")
                if entities.get("category"):
                    update["issue_category"] = entities["category"]
                update["lookup_filter"] = {"ticket_id": entities.get("ticket_id"), "category": entities.get("category")}
            update["turn_actions"] = self._actions(state, _action("decide", f"New employee ID {candidate_id} → verify"))
            return update

        handled = self._handle_pending(state, intent, entities, pending)
        if handled is not None:
            return handled
        return self._handle_new_intent(state, intent, entities, employee)

    def _handle_pending(self, state: AgentState, intent: str, entities: dict[str, Any],
                        pending: str | None) -> dict[str, Any] | None:
        """Handle the user's answer to a question the assistant asked earlier (e.g. 'yes' to create a ticket)."""
        if not pending:
            return None
        decide = lambda detail: self._actions(state, _action("decide", detail))  # noqa: E731

        if pending == AWAIT_EMPLOYEE_ID:
            if intent == "deny":
                return {"route": ROUTE_RESPOND, "pending_action": None, "resume_intent": None,
                        "response_parts": self._parts(state, "No problem. Without an employee ID I can't access "
                                                      "tickets, but I can still answer IT how-to questions or check system status."),
                        "turn_actions": decide("User declined to give an employee ID")}
            if intent in {"affirm", "provide_information", "out_of_scope", "greeting"}:
                return {"route": ROUTE_RESPOND,
                        "response_parts": self._parts(state, "I still need your employee ID to continue "
                                                      "(it looks like EMP1234). You can find it on your badge or in the HR portal."),
                        "turn_actions": decide("Still waiting for a valid employee ID")}
            return None  # the user asked something new; handle it normally

        if pending == OFFER_TICKET_LOOKUP:
            if intent == "affirm":
                return {"route": ROUTE_TICKET_LOOKUP, "pending_action": None,
                        "lookup_filter": {"category": state.get("issue_category"), "offer_creation": True},
                        "turn_actions": decide("User accepted ticket check → ticket lookup")}
            if intent == "deny":
                return {"route": ROUTE_RESPOND, "pending_action": None,
                        "response_parts": self._parts(state, "Okay. I can share troubleshooting steps from the knowledge "
                                                      "base, or raise a new ticket for this issue — just tell me which."),
                        "turn_actions": decide("User declined ticket check")}
            return None

        if pending == OFFER_CREATE_TICKET:
            if intent == "affirm":
                if not state.get("employee"):
                    return self._ask_for_employee_id(state, "create_ticket", "I can raise a ticket for you.")
                return {"route": ROUTE_CREATE_TICKET, "pending_action": None,
                        "turn_actions": decide("User accepted ticket creation → create ticket flow")}
            if intent == "deny":
                return {"route": ROUTE_RESPOND, "pending_action": None,
                        "response_parts": self._parts(state, "Okay, I won't raise a ticket. Anything else I can help with?"),
                        "turn_actions": decide("User declined ticket creation")}
            return None

        if pending in {CONFIRM_TICKET, CONFIRM_DUPLICATE}:
            draft = dict(state.get("ticket_draft") or {})
            if intent == "affirm":
                draft.update(confirmed=True, duplicate_override=True)
                return {"route": ROUTE_CREATE_TICKET, "ticket_draft": draft, "pending_action": None,
                        "turn_actions": decide("User confirmed → creating ticket")}
            if intent == "deny":
                return {"route": ROUTE_RESPOND, "pending_action": None, "ticket_draft": {},
                        "response_parts": self._parts(state, "Okay, I've cancelled that — no ticket was created."),
                        "turn_actions": decide("User cancelled ticket creation")}
            if intent in {"provide_information", "create_ticket"} or entities.get("priority"):
                return {"route": ROUTE_CREATE_TICKET, "pending_action": None,
                        "ticket_draft": self._merge_draft(state, entities, new_issue=False),
                        "turn_actions": decide("User changed ticket details → re-validate")}
            return None

        if pending == AWAIT_TICKET_DETAILS:
            if intent == "deny":
                return {"route": ROUTE_RESPOND, "pending_action": None, "ticket_draft": {},
                        "response_parts": self._parts(state, "Okay, I've cancelled that — no ticket was created."),
                        "turn_actions": decide("User cancelled ticket creation")}
            if intent in {"knowledge_question", "ticket_status", "system_status", "help", "greeting"} and not \
                    entities.get("issue_description"):
                return None
            draft = self._merge_draft(state, entities, new_issue=False)
            if not entities.get("issue_description") and not draft.get("description"):
                draft["description"] = state["user_input"].strip()
            return {"route": ROUTE_CREATE_TICKET, "pending_action": None, "ticket_draft": draft,
                    "turn_actions": decide("Received missing ticket details → re-validate")}
        return None

    def _handle_new_intent(self, state: AgentState, intent: str, entities: dict[str, Any],
                           employee: dict[str, Any] | None) -> dict[str, Any]:
        """Handle a fresh request (not an answer to an earlier question)."""
        decide = lambda detail: self._actions(state, _action("decide", detail))  # noqa: E731
        base = {"pending_action": None}

        if intent == "knowledge_question":
            return {**base, "route": ROUTE_KNOWLEDGE_SEARCH, "turn_actions": decide("How-to question → knowledge search")}
        if intent == "system_status":
            return {**base, "route": ROUTE_SYSTEM_STATUS, "turn_actions": decide("Service question → system status")}

        if intent == "ticket_status":
            lookup = {"ticket_id": entities.get("ticket_id"), "category": entities.get("category")}
            if not employee:
                return {**self._ask_for_employee_id(state, "ticket_status", "I can check that for you."),
                        "lookup_filter": lookup}
            return {**base, "route": ROUTE_TICKET_LOOKUP, "lookup_filter": lookup,
                    "turn_actions": decide("Ticket question → ticket lookup")}

        if intent in {"create_ticket", "report_issue"}:
            # A described problem starts a new draft; "raise a ticket" alone keeps the issue already discussed.
            new_issue = intent == "report_issue" or bool(entities.get("issue_description"))
            update: dict[str, Any] = {"ticket_draft": self._merge_draft(state, entities, new_issue=new_issue)}
            category = entities.get("category") or state.get("issue_category")
            if entities.get("category"):
                update["issue_category"] = entities["category"]
            if not employee:
                reason = ("I can raise a ticket for you." if intent == "create_ticket"
                          else "Sorry to hear that — I can help.")
                return {**self._ask_for_employee_id(state, intent, reason), **update}
            if intent == "create_ticket":
                return {**base, **update, "route": ROUTE_CREATE_TICKET,
                        "turn_actions": decide("Ticket request → create ticket flow")}
            topic = f"{category} " if category else ""
            return {**update, "route": ROUTE_RESPOND, "pending_action": OFFER_TICKET_LOOKUP,
                    "response_parts": self._parts(state, f"Sorry to hear about the {topic}issue. Would you like me to "
                                                  f"check your existing {topic}tickets first?"),
                    "turn_actions": decide("Issue reported, employee known → offer ticket check")}

        if intent in {"affirm", "deny", "provide_information"}:
            return {**base, "route": ROUTE_RESPOND, "response_mode": MODE_DETERMINISTIC,
                    "response_parts": self._parts(state, "Thanks! What would you like me to help with? " + (
                        "You can ask a how-to question, check your tickets, or ask me to raise a ticket.")),
                    "turn_actions": decide("No open question to answer → ask what the user needs")}

        return {**base, "route": ROUTE_RESPOND, "response_mode": MODE_CONVERSATION,
                "turn_actions": decide(f"{intent} → conversational reply, no tool needed")}

    # ----------------------------------------------------------- 3. tool nodes
    def verify_employee(self, state: AgentState) -> dict[str, Any]:
        """TOOL STEP - Check the employee ID against the employee list."""
        employee_id = state["entities"]["employee_id"]
        result = self.tools.employees.lookup(employee_id=employee_id)
        action = _action("tool", f"employee_lookup({employee_id})", tool=result.tool, ok=result.ok,
                         result=result.data if result.ok else result.error)
        actions = self._actions(state, action)
        if not result.ok:
            return {"tool_result": result.to_dict(), "pending_action": AWAIT_EMPLOYEE_ID, "turn_actions": actions,
                    "route": ROUTE_RESPOND, "response_parts": self._parts(state, f"{tpl.WARNING} {result.error}")}
        if result.data is None:
            return {"tool_result": result.to_dict(), "pending_action": AWAIT_EMPLOYEE_ID, "turn_actions": actions,
                    "route": ROUTE_RESPOND,
                    "response_parts": self._parts(state, f"{tpl.WARNING} I couldn't find employee ID **{employee_id}** in "
                                                  "the employee directory. Please check it and try again.")}

        employee = result.data
        parts = [f"Thanks, {employee['full_name'].split()[0]} — I found your profile.", tpl.format_employee(employee)]
        if employee.get("account_status") != "active":
            parts.append(f"{tpl.WARNING} Your account status is **{employee['account_status']}**. Some services may "
                         "be unavailable until it is reactivated by your manager or HR.")
        resume = state.get("resume_intent")
        update: dict[str, Any] = {"employee": employee, "tool_result": result.to_dict(), "resume_intent": None,
                                  "pending_action": None, "turn_actions": actions}
        if resume == "ticket_status":
            update["route"] = ROUTE_TICKET_LOOKUP
        elif resume == "create_ticket":
            update["route"] = ROUTE_CREATE_TICKET
        elif resume == "report_issue":
            topic = f"{state['issue_category']} " if state.get("issue_category") else ""
            parts.append(f"Would you like me to check your existing {topic}tickets?")
            update.update(route=ROUTE_RESPOND, pending_action=OFFER_TICKET_LOOKUP)
        else:
            parts.append("How can I help you today?")
            update["route"] = ROUTE_RESPOND
        update["response_parts"] = self._parts(state, *parts)
        return update

    def ticket_lookup(self, state: AgentState) -> dict[str, Any]:
        """TOOL STEP - Look up the employee's tickets and describe them."""
        employee = state["employee"]
        filters = state.get("lookup_filter") or {}
        ticket_id, category = filters.get("ticket_id"), filters.get("category")
        result = self.tools.tickets.lookup(employee_id=employee["employee_id"], ticket_id=ticket_id, category=category)
        actions = self._actions(state, _action(
            "tool", f"ticket_lookup(employee={employee['employee_id']}, ticket={ticket_id}, category={category})",
            tool=result.tool, ok=result.ok, result=result.data if result.ok else result.error))
        update: dict[str, Any] = {"tool_result": result.to_dict(), "turn_actions": actions}

        if not result.ok:
            update["response_parts"] = self._parts(state, f"{tpl.WARNING} I couldn't reach the ticket system: "
                                                   f"{result.error} Please try again in a few minutes.")
            return update

        tickets: list[dict[str, Any]] = result.data
        if ticket_id:
            if tickets:
                parts = [tpl.RETRIEVED_TICKETS, tpl.format_ticket(tickets[0])]
            elif self.tools.tickets.ticket_exists(ticket_id):
                parts = [f"{tpl.WARNING} Ticket **{ticket_id}** is not linked to your employee ID, so I can't share its details."]
            else:
                parts = [f"I couldn't find a ticket with ID **{ticket_id}**. Please check the number — ticket IDs "
                         f"look like {self.settings.ticket_id_prefix}-10001."]
            update["response_parts"] = self._parts(state, *parts)
            return update

        topic = f"{category} " if category else ""
        open_tickets = [t for t in tickets if t["status"] in OPEN_STATUSES]
        if not tickets:
            parts = [f"{tpl.RETRIEVED_TICKETS}\n\nYou have no {topic}tickets on record."]
            if category or filters.get("offer_creation"):
                parts.append(f"Would you like me to raise a new {topic}ticket?")
                update["pending_action"] = OFFER_CREATE_TICKET
        else:
            parts = [f"{tpl.RETRIEVED_TICKETS}\n\nI found {len(tickets)} {topic}ticket(s) for you "
                     f"({len(open_tickets)} open):", tpl.format_ticket_list(open_tickets + [t for t in tickets if t not in open_tickets])]
            if open_tickets and category:
                parts.append(f"{tpl.SUGGESTION}\n\nYou already have an open {topic}ticket "
                             f"(**{open_tickets[0]['ticket_id']}**), so there's no need to raise a new one. "
                             "If this is a different problem, just say *raise a ticket*.")
            elif category or filters.get("offer_creation"):
                parts.append(f"None of these are still open. Would you like me to raise a new {topic}ticket?")
                update["pending_action"] = OFFER_CREATE_TICKET
        update["response_parts"] = self._parts(state, *parts)
        return update

    def create_ticket(self, state: AgentState) -> dict[str, Any]:
        """TOOL STEP - Create a ticket only after checking details, duplicates and getting the user's 'yes'."""
        employee = state["employee"]
        draft = dict(state.get("ticket_draft") or {})
        draft.setdefault("category", guess_category(draft.get("description", "")) or state.get("issue_category"))
        priority_defaulted = "priority" not in draft
        draft.setdefault("priority", self.settings.default_ticket_priority)
        actions = list(state.get("turn_actions", []))
        update: dict[str, Any] = {"ticket_draft": draft}

        # 1. Validate required information before doing anything.
        problems = self.tools.tickets.validate_new_ticket(
            employee["employee_id"], draft.get("category"), draft.get("description"), draft.get("priority"))
        actions.append(_action("validate", "Ticket draft validation", ok=not problems, result=problems or "complete"))
        if problems:
            update.update(pending_action=AWAIT_TICKET_DETAILS, turn_actions=actions,
                          response_parts=self._parts(state, "To raise a ticket I still need: " + "; ".join(problems) +
                                                     ". Please describe the problem (what happens, since when, any error message)."))
            return update

        # 2. Avoid duplicates: look for an open ticket in the same category.
        if not draft.get("duplicate_override"):
            duplicates = self.tools.tickets.find_open_duplicates(employee_id=employee["employee_id"], category=draft["category"])
            actions.append(_action("tool", f"find_duplicates({employee['employee_id']}, {draft['category']})",
                                   tool=duplicates.tool, ok=duplicates.ok,
                                   result=duplicates.data if duplicates.ok else duplicates.error))
            if not duplicates.ok:
                update.update(turn_actions=actions, response_parts=self._parts(
                    state, f"{tpl.WARNING} I couldn't check for existing tickets ({duplicates.error}), so I haven't "
                    "created anything yet. Please try again shortly."))
                return update
            if duplicates.data:
                update.update(pending_action=CONFIRM_DUPLICATE, turn_actions=actions, response_parts=self._parts(
                    state, f"{tpl.RETRIEVED_TICKETS}\n\nYou already have an open {draft['category']} ticket:",
                    tpl.format_ticket_list(duplicates.data),
                    "To avoid a duplicate I haven't created a new one. Do you still want me to raise this new ticket?",
                    tpl.format_ticket_draft(draft, employee)))
                return update

        # 3. Confirm with the user before writing anything.
        if not draft.get("confirmed"):
            note = (f" (priority defaulted to **{draft['priority']}** — tell me if it's more urgent)"
                    if priority_defaulted else "")
            update.update(pending_action=CONFIRM_TICKET, turn_actions=actions, response_parts=self._parts(
                state, f"Here's the ticket I'm about to raise{note}:", tpl.format_ticket_draft(draft, employee),
                "Shall I create it? (yes / no)"))
            return update

        # 4. Create.
        result = self.tools.tickets.create(employee_id=employee["employee_id"], category=draft["category"],
                                           description=draft["description"], priority=draft["priority"])
        actions.append(_action("tool", "create_ticket", tool=result.tool, ok=result.ok,
                               result=result.data if result.ok else result.error))
        update.update(tool_result=result.to_dict(), turn_actions=actions)
        if not result.ok:
            update.update(pending_action=CONFIRM_TICKET, response_parts=self._parts(
                state, f"{tpl.WARNING} The ticket could not be created: {result.error} Nothing was saved. "
                "Say *yes* to try again."))
            return update
        ticket = result.data
        update.update(ticket_draft={}, pending_action=None, issue_category=ticket["category"], response_parts=self._parts(
            state, f"{tpl.ACTION_DONE}\n\nYour ticket **{ticket['ticket_id']}** has been created.",
            tpl.format_ticket(ticket),
            "You'll be contacted by the service desk. You can ask me for its status at any time."))
        return update

    def knowledge_search(self, state: AgentState) -> dict[str, Any]:
        """TOOL STEP - Search the help articles for the user's question."""
        entities = state.get("entities", {})
        query = entities.get("search_query") or state["user_input"]
        result = self.tools.knowledge_base.search(query=query, top_k=self.settings.kb_top_k,
                                                  min_score=self.settings.kb_min_score)
        actions = [_action("tool", f"knowledge_search({query!r})", tool=result.tool, ok=result.ok,
                           result=[a["article_id"] for a in result.data] if result.ok else result.error)]
        update: dict[str, Any] = {"tool_result": result.to_dict()}

        if not result.ok:
            update.update(turn_actions=self._actions(state, *actions), response_parts=self._parts(
                state, f"{tpl.WARNING} {result.error}"))
            return update

        articles = result.data
        category = entities.get("category") or (articles[0]["category"] if articles else guess_category(query))
        parts: list[str] = []
        if articles:
            parts.append(tpl.format_kb_articles(articles))
            update["response_mode"] = MODE_KNOWLEDGE
        else:
            parts.append("I couldn't find a knowledge-base article that matches your question.")
            draft = dict(state.get("ticket_draft") or {})
            draft.setdefault("description", state["user_input"])
            if category:
                draft.setdefault("category", category)
            parts.append("Would you like me to raise a support ticket so a technician can help?")
            update.update(pending_action=OFFER_CREATE_TICKET, ticket_draft=draft)

        # Proactively check whether the related service currently has an incident.
        if category:
            status = self.tools.system_status.get_status(category=category)
            actions.append(_action("tool", f"system_status(category={category})", tool=status.tool, ok=status.ok,
                                   result=status.data if status.ok else status.error))
            if status.ok and status.data["filtered"]:
                affected = [s for s in status.data["services"] if s["status"] != "operational"]
                if affected:
                    parts.append(f"{tpl.RETRIEVED_STATUS}\n\n" + "\n".join(tpl.format_service(s) for s in affected))
                    update["related_status"] = affected
        if articles:
            parts.append(f"{tpl.SUGGESTION}\n\nIf these steps don't solve it, say *raise a ticket* and I'll log it for you.")
        update.update(turn_actions=self._actions(state, *actions), response_parts=self._parts(state, *parts))
        return update

    def system_status(self, state: AgentState) -> dict[str, Any]:
        """TOOL STEP - Report whether a service (or any service) is currently having problems."""
        entities = state.get("entities", {})
        result = self.tools.system_status.get_status(service=entities.get("service_name"), category=entities.get("category"))
        actions = self._actions(state, _action(
            "tool", f"system_status(service={entities.get('service_name')}, category={entities.get('category')})",
            tool=result.tool, ok=result.ok, result=result.data if result.ok else result.error))
        if not result.ok:
            return {"tool_result": result.to_dict(), "turn_actions": actions,
                    "response_parts": self._parts(state, f"{tpl.WARNING} {result.error}")}
        data = result.data
        services = data["services"]
        if data["filtered"]:
            header = tpl.RETRIEVED_STATUS
            services_text = "\n".join(tpl.format_service(s) for s in services)
        else:
            issues = [s for s in services if s["status"] != "operational"]
            header = (f"{tpl.RETRIEVED_STATUS}\n\n{len(issues)} of {len(services)} services currently have issues"
                      if issues else f"{tpl.RETRIEVED_STATUS}\n\nAll {len(services)} services are operational.")
            services_text = "\n".join(tpl.format_service(s) for s in issues)
        parts = [header, services_text, f"_Status last updated: {data['last_updated']}_"]
        update: dict[str, Any] = {"tool_result": result.to_dict(), "turn_actions": actions}
        # If the service the user asked about has a problem, offer a ticket so that "yes" has a clear meaning.
        affected = [s for s in services if s["status"] in {"outage", "degraded"}] if data["filtered"] else []
        if len(affected) == 1:
            service = affected[0]
            incident = f" ({service['incident_id']})" if service.get("incident_id") else ""
            parts.append("Is this affecting you? Would you like me to raise a ticket? (yes / no)")
            update.update(pending_action=OFFER_CREATE_TICKET, issue_category=service["category"], ticket_draft={
                "description": f"Affected by the {service['name']} issue{incident}", "category": service["category"]})
        update["response_parts"] = self._parts(state, *parts)
        return update

    # -------------------------------------------------------- 4. final response
    def generate_response(self, state: AgentState) -> dict[str, Any]:
        """FINAL STEP - Write the reply the user sees; facts come from the tools and are never made up."""
        mode = state.get("response_mode", MODE_DETERMINISTIC)
        template_text = "\n\n".join(part for part in state.get("response_parts", []) if part)
        actions = list(state.get("turn_actions", []))
        source = "template"
        text = template_text

        if mode == MODE_KNOWLEDGE and self.llm:
            tool_data = (state.get("tool_result") or {}).get("data") or []
            payload = {"question": state["user_input"], "articles": tool_data,
                       "related_service_status": state.get("related_status", [])}
            text, source = self._llm_or_fallback(
                KNOWLEDGE_SYSTEM_PROMPT, "Data:\n" + json.dumps(payload, indent=2), template_text, actions)
            if source == "llm":
                text += f"\n\n{tpl.SUGGESTION}\n\nIf this doesn't solve it, say *raise a ticket* and I'll log it for you."
        elif mode == MODE_CONVERSATION:
            fallback = tpl.help_text(self.settings.organisation_name)
            if state.get("intent") == "greeting":
                fallback = "Hello! 👋 " + fallback
            elif state.get("intent") == "out_of_scope":
                fallback = "Sorry, that's outside what I can help with. " + fallback
            if self.llm:
                history = "\n".join(f"{m['role'].upper()}: {m['content']}" for m in self._history(state))
                text, source = self._llm_or_fallback(CONVERSATION_SYSTEM_PROMPT, history, fallback, actions)
            else:
                text = fallback

        if not text:
            text = "Sorry, I couldn't work out how to help with that. " + tpl.help_text(self.settings.organisation_name)
        actions.append(_action("respond", f"Final response generated ({source})"))
        return {
            "final_response": text,
            "turn_actions": actions,
            "messages": [{"role": "assistant", "content": text, "actions": actions,
                          "intent": state.get("intent"), "response_source": source}],
        }

    def _llm_or_fallback(self, system_prompt: str, prompt: str, fallback: str,
                         actions: list[dict[str, Any]]) -> tuple[str, str]:
        """Let the AI write the reply; if the AI fails, use the ready-made template text instead."""
        try:
            system = system_prompt.format(organisation=self.settings.organisation_name)
            return self.llm.complete(system=system, prompt=prompt), "llm"  # type: ignore[union-attr]
        except LLMError as exc:
            actions.append(_action("respond", f"LLM unavailable, used template: {exc}", ok=False))
            return fallback, "template"
