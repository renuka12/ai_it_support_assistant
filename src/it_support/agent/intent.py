"""Intent and entity extraction: OpenAI structured output first, deterministic rules as fallback."""

from __future__ import annotations

import logging
import re
from typing import Any, Literal

from pydantic import BaseModel, Field

from ..config import Settings
from ..tools.categories import guess_category
from .llm import LLMError, OpenAIClient

logger = logging.getLogger(__name__)

Intent = Literal[
    "knowledge_question", "report_issue", "ticket_status", "create_ticket", "system_status",
    "provide_information", "affirm", "deny", "greeting", "help", "out_of_scope",
]
Category = Literal["vpn", "laptop", "email", "password", "network", "software", "printer", "access", "phone", "other"]
Priority = Literal["low", "medium", "high", "critical"]

ACTIONABLE_INTENTS = frozenset({"report_issue", "ticket_status", "create_ticket"})


class ParsedRequest(BaseModel):
    """The 'form' describing one user message: what they want (intent) plus any details"""

    intent: Intent = Field(description="The single best intent for this message, given the conversation context.")
    employee_id: str | None = Field(None, description="Employee ID literally present in the message, e.g. EMP1024.")
    ticket_id: str | None = Field(None, description="Ticket ID literally present in the message, e.g. TKT-10001.")
    category: Category | None = Field(None, description="IT area the message is about, if any.")
    priority: Priority | None = Field(None, description="Only if the user states urgency or priority.")
    issue_description: str | None = Field(None, description="The user's description of their problem, in their words.")
    search_query: str | None = Field(None, description="Short knowledge-base search query for how-to questions.")
    service_name: str | None = Field(None, description="Service named in a system-status question, e.g. 'vpn'.")


INTENT_SYSTEM_PROMPT = """You classify messages sent to the IT support assistant of {organisation}.
Return the intent and entities of the LATEST user message, using the conversation for context.

Intents:
- knowledge_question: asks how to do something or how to fix something ("How do I reset my VPN password?").
- report_issue: describes a problem without asking for a ticket ("I have a VPN issue", "My laptop is slow").
- ticket_status: asks about existing tickets or the status of their issue/request ("status of my laptop issue", "check my tickets", "what about TKT-10001").
- create_ticket: explicitly asks to raise/open/log a ticket ("Please raise a ticket").
- system_status: asks whether a service is down or about outages ("Is email down?").
- provide_information: only supplies details the assistant asked for (an employee ID, a description, a priority).
- affirm / deny: answers yes / no to the assistant's last question.
- greeting, help (what can you do?), out_of_scope (not about workplace IT).

Rules:
- Extract employee_id and ticket_id ONLY if they literally appear in the latest message. Never guess them.
- issue_description: the user's own description of the problem (latest message, plus earlier turns if it continues them). Null if none.
- priority: only when the user expresses urgency ("urgent", "can't work at all" -> high/critical). Otherwise null.
- If the assistant just asked a yes/no question and the user answers it, use affirm/deny,
  unless the user asks for something else (e.g. "yes, raise a ticket" -> create_ticket).
"""

AFFIRM_WORDS = ("yes", "y", "yeah", "yep", "yup", "sure", "ok", "okay", "please do", "go ahead", "confirm",
                "correct", "do it", "please", "absolutely", "that's right", "proceed")
DENY_WORDS = ("no", "n", "nope", "cancel", "don't", "do not", "no thanks", "not now", "stop", "never mind")
GREETING_WORDS = ("hi", "hello", "hey", "good morning", "good afternoon", "good evening", "thanks", "thank you")

CREATE_PATTERN = re.compile(
    r"\b(raise|create|open|log|submit|file|make|register|book)\b.{0,30}\b(ticket|request|case|incident)\b"
    r"|\bnew ticket\b", re.IGNORECASE)
STATUS_WORD_PATTERN = re.compile(r"\b(status|update|progress|news|happening|resolved yet)\b", re.IGNORECASE)
PERSONAL_PATTERN = re.compile(r"\b(my|existing|open|previous|old)\b.{0,40}\b(ticket|tickets|issue|request|case|problem)s?\b"
                              r"|\b(check|show|list|see)\b.{0,20}\btickets?\b", re.IGNORECASE)
SYSTEM_PATTERN = re.compile(r"\b(outage|outages|down|system status|service status|incident|incidents|"
                            r"services?|is .{1,25} (up|working for everyone))\b", re.IGNORECASE)
HOW_TO_PATTERN = re.compile(r"^(how|what|where|which|why|can i|could you tell|steps|guide)\b|\bhow (do|can|to)\b",
                            re.IGNORECASE)
PROBLEM_PATTERN = re.compile(
    r"\b(not working|isn't working|doesn't work|does not work|issue|problem|broken|can't|cannot|can not|unable|"
    r"error|fail|fails|failing|slow|won't|keeps|crash|crashes|crashing|locked|stopped|dead|overheat\w*|jam\w*)\b",
    re.IGNORECASE)
HELP_PATTERN = re.compile(r"\b(what can you do|help me with|what do you do|capabilities)\b|^help\b", re.IGNORECASE)
PRIORITY_PATTERNS = (
    ("critical", re.compile(r"\b(critical|can't work at all|cannot work at all|blocked completely|production down)\b", re.I)),
    ("high", re.compile(r"\b(urgent|urgently|asap|high priority|important|immediately)\b", re.I)),
    ("low", re.compile(r"\b(low priority|not urgent|whenever|no rush)\b", re.I)),
    ("medium", re.compile(r"\bmedium priority\b", re.I)),
)
TICKET_REQUEST_PHRASE = re.compile(
    r"[.,!]?\s*(can you |could you |please )*(raise|create|open|log|submit|file|make)\b.*\b(ticket|request|case)\b.*$",
    re.IGNORECASE)


def _normalise(text: str) -> str:
    """Lower-case the text and remove punctuation, to make word matching easier."""
    return re.sub(r"[^\w\s']", " ", text.lower()).strip()


def _starts_with_any(text: str, words: tuple[str, ...]) -> bool:
    """Check whether the text is, or starts with, one of the given words (e.g. 'yes', 'yes please')."""
    return any(text == word or text.startswith(word + " ") for word in words)


class RuleBasedParser:
    """Understands messages using fixed keyword rules, with no AI needed."""

    def __init__(self, settings: Settings) -> None:
        """Keep the settings (ID formats, minimum description length) for later."""
        self._settings = settings

    def parse(self, text: str, context: dict[str, Any]) -> ParsedRequest:
        """Work out what the user wants by matching keywords (e.g. 'raise a ticket' means create a ticket)."""
        normalised = _normalise(text)
        word_count = len(normalised.split())
        employee_id = extract_employee_id(text, self._settings)
        ticket_id = extract_ticket_id(text, self._settings)
        category = guess_category(text)

        if CREATE_PATTERN.search(text):
            intent = "create_ticket"
        elif ticket_id or (STATUS_WORD_PATTERN.search(text) and PERSONAL_PATTERN.search(text)) or (
            PERSONAL_PATTERN.search(text) and re.search(r"\b(check|show|list|see|any)\b", text, re.I)
        ):
            intent = "ticket_status"
        elif SYSTEM_PATTERN.search(text) and not PERSONAL_PATTERN.search(text):
            intent = "system_status"
        elif word_count <= 6 and _starts_with_any(normalised, DENY_WORDS):
            intent = "deny"
        elif word_count <= 6 and _starts_with_any(normalised, AFFIRM_WORDS):
            intent = "affirm"
        elif HELP_PATTERN.search(text):
            intent = "help"
        elif word_count <= 5 and _starts_with_any(normalised, GREETING_WORDS) and not employee_id:
            intent = "greeting"
        elif HOW_TO_PATTERN.search(text) and (category or PROBLEM_PATTERN.search(text)):
            intent = "knowledge_question"
        elif PROBLEM_PATTERN.search(text):
            intent = "report_issue"
        elif employee_id or context.get("pending_action"):
            intent = "provide_information"
        elif category:
            intent = "knowledge_question"
        else:
            intent = "out_of_scope"

        description = None
        if intent in {"create_ticket", "report_issue", "provide_information"}:
            candidate = TICKET_REQUEST_PHRASE.sub("", text).strip(" .,!")
            if employee_id:
                candidate = re.sub(employee_id, "", candidate, flags=re.IGNORECASE).strip(" .,!")
            if len(candidate) >= self._settings.min_description_length:
                description = candidate

        return ParsedRequest(
            intent=intent,
            employee_id=employee_id,
            ticket_id=ticket_id,
            category=category,
            priority=extract_priority(text),
            issue_description=description,
            search_query=text if intent == "knowledge_question" else None,
            service_name=None,
        )


class LLMIntentParser:
    """Understands messages using the OpenAI model (handles varied, natural wording)."""
    def __init__(self, settings: Settings, client: OpenAIClient) -> None:
        """Keep the settings and the OpenAI helper for later."""
        self._settings = settings
        self._client = client

    def parse(self, text: str, context: dict[str, Any]) -> ParsedRequest:
        """Ask the AI what the user wants; IDs are re-read from the text so the AI can't invent them."""
        history = "\n".join(f"{m['role'].upper()}: {m['content']}" for m in context.get("history", []))
        prompt = (
            f"Conversation so far:\n{history or '(none)'}\n\n"
            f"Assistant is currently waiting for: {context.get('pending_action') or 'nothing in particular'}\n"
            f"Employee already verified: {'yes' if context.get('has_employee') else 'no'}\n\n"
            f"LATEST USER MESSAGE: {text}"
        )
        system = INTENT_SYSTEM_PROMPT.format(organisation=self._settings.organisation_name)
        parsed = self._client.parse(system=system, prompt=prompt, output_model=ParsedRequest)
        # IDs are only trusted when they really appear in the text: never let the model invent one.
        parsed.employee_id = extract_employee_id(text, self._settings)
        parsed.ticket_id = extract_ticket_id(text, self._settings)
        return parsed


class IntentParser:
    """Chooses how to understand a message: the AI if available, otherwise the keyword rules."""

    def __init__(self, settings: Settings, client: OpenAIClient | None) -> None:
        """Prepare both the keyword-rule parser and (if an AI client is given) the AI parser."""
        self._rules = RuleBasedParser(settings)
        self._llm = LLMIntentParser(settings, client) if client else None

    def parse(self, text: str, context: dict[str, Any]) -> tuple[ParsedRequest, str, str | None]:
        """Understand one message and say whether the AI or the keyword rules were used."""
        if self._llm:
            try:
                return self._llm.parse(text, context), "llm", None
            except LLMError as exc:
                logger.warning("LLM intent parsing failed, using rules: %s", exc)
                return self._rules.parse(text, context), "rules", str(exc)
        return self._rules.parse(text, context), "rules", None


def extract_employee_id(text: str, settings: Settings) -> str | None:
    """Find an employee ID written in the text (e.g. 'EMP1024'), or None if there isn't one."""
    match = re.search(rf"\b({settings.employee_id_pattern})\b", text, re.IGNORECASE)
    return match.group(1).upper() if match else None


def extract_ticket_id(text: str, settings: Settings) -> str | None:
    """Find a ticket number written in the text and tidy it up ('tkt10001' -> 'TKT-10001')."""
    match = re.search(rf"\b({re.escape(settings.ticket_id_prefix)}-?\d{{3,}})\b", text, re.IGNORECASE)
    if not match:
        return None
    raw = match.group(1).upper()
    return raw if "-" in raw else f"{settings.ticket_id_prefix}-{raw[len(settings.ticket_id_prefix):]}"


def extract_priority(text: str) -> str | None:
    """Spot urgency words ('urgent' -> high, 'can't work at all' -> critical, 'no rush' -> low)."""
    for priority, pattern in PRIORITY_PATTERNS:
        if pattern.search(text):
            return priority
    return None
