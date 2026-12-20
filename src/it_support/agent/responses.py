"""Deterministic response templates. Anything stating a fact from a system is rendered here, never invented."""

from __future__ import annotations

from typing import Any

RETRIEVED_TICKETS = "📋 **Retrieved from the ticket system**"
RETRIEVED_KB = "📚 **Retrieved from the knowledge base**"
RETRIEVED_STATUS = "🖥️ **Retrieved from system status**"
RETRIEVED_DIRECTORY = "👤 **Retrieved from the employee directory**"
SUGGESTION = "💡 **Suggestion**"
ACTION_DONE = "✅ **Action completed**"
WARNING = "⚠️"

STATUS_ICONS = {"operational": "🟢", "degraded": "🟠", "maintenance": "🔵", "outage": "🔴"}


def humanise(value: str | None) -> str:
    """Make a status readable by replacing underscores with spaces ('in_progress' -> 'in progress')."""
    return (value or "").replace("_", " ")


def format_ticket(ticket: dict[str, Any]) -> str:
    """Write one ticket as a neat bullet list (number, subject, status, priority, team, latest note)."""
    lines = [
        f"- **{ticket['ticket_id']}** — {ticket['subject']}",
        f"  - Status: **{humanise(ticket['status'])}** · Priority: {ticket['priority']} · Category: {ticket['category']}",
        f"  - Assigned to: {ticket.get('assigned_to') or 'unassigned'} · Last updated: {ticket['updated_at']}",
    ]
    if ticket.get("resolution_notes"):
        lines.append(f"  - Latest note: {ticket['resolution_notes']}")
    return "\n".join(lines)


def format_ticket_list(tickets: list[dict[str, Any]]) -> str:
    """Write several tickets one after another, using format_ticket for each."""
    return "\n".join(format_ticket(ticket) for ticket in tickets)


def format_employee(employee: dict[str, Any]) -> str:
    """Write the employee's profile line, labelled as coming from the employee directory."""
    return (f"{RETRIEVED_DIRECTORY}\n\n- {employee['full_name']} ({employee['employee_id']}), "
            f"{employee['job_title']}, {employee['department']} — {employee['location']}")


def format_ticket_draft(draft: dict[str, Any], employee: dict[str, Any]) -> str:
    """Write the summary of a ticket that is about to be created, so the user can check it."""
    return (
        f"- Employee: {employee['full_name']} ({employee['employee_id']})\n"
        f"- Category: {draft['category']}\n"
        f"- Priority: {draft['priority']}\n"
        f"- Description: {draft['description']}"
    )


def format_service(service: dict[str, Any]) -> str:
    """Write one service's status with a coloured dot (green OK, orange degraded, red outage, blue maintenance)."""
    icon = STATUS_ICONS.get(service["status"], "⚪")
    incident = f" ({service['incident_id']})" if service.get("incident_id") else ""
    return f"- {icon} **{service['name']}** — {service['status']}{incident}: {service['message']}"


def format_kb_articles(articles: list[dict[str, Any]]) -> str:
    """Write help articles as numbered steps, labelled as coming from the knowledge base."""
    blocks = []
    for article in articles:
        steps = "\n".join(f"{index}. {step}" for index, step in enumerate(article["steps"], start=1))
        blocks.append(
            f"**{article['article_id']}: {article['title']}**\n\n{article['summary']}\n\n{steps}\n\n"
            f"_If this doesn't help:_ {article['escalation']}"
        )
    return f"{RETRIEVED_KB}\n\n" + "\n\n---\n\n".join(blocks)


def help_text(organisation: str) -> str:
    """The standard 'here's what I can do' message, with example questions."""
    return (
        f"I'm the {organisation} IT Support Assistant. I can:\n"
        "- answer how-to questions from the IT knowledge base (e.g. *How do I reset my VPN password?*)\n"
        "- check the status of your support tickets (e.g. *What is the status of my laptop issue?*)\n"
        "- raise a new support ticket (e.g. *My VPN is not working, please raise a ticket*)\n"
        "- tell you about current outages (e.g. *Is the VPN down?*)\n\n"
        "For anything about your tickets I'll need your employee ID (e.g. EMP1024)."
    )
