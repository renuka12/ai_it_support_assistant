import pytest

from it_support.agent.intent import RuleBasedParser


@pytest.mark.parametrize("text,intent,category", [
    ("How do I reset my VPN password?", "knowledge_question", "vpn"),
    ("I have a VPN issue.", "report_issue", "vpn"),
    ("What is the status of my laptop issue?", "ticket_status", "laptop"),
    ("My VPN is not working. Please raise a ticket.", "create_ticket", "vpn"),
    ("Is the Wi-Fi down?", "system_status", "network"),
    ("Yes", "affirm", None),
    ("no thanks", "deny", None),
    ("EMP1024", "provide_information", None),
    ("hello", "greeting", None),
    ("What's the best pizza in town?", "out_of_scope", None),
])
def test_rule_based_intents(settings, text, intent, category):
    """The keyword rules understand each example message correctly (intent and IT category)."""
    parsed = RuleBasedParser(settings).parse(text, {})
    assert parsed.intent == intent
    assert parsed.category == category


def test_entities(settings):
    """Employee ID, ticket number and urgency are picked out of a single sentence."""
    parsed = RuleBasedParser(settings).parse("I'm emp1024, urgent: what about tkt10001?", {})
    assert parsed.employee_id == "EMP1024" and parsed.ticket_id == "TKT-10001" and parsed.priority == "high"
