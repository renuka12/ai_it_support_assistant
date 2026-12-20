from it_support.agent.graph import ITSupportAgent
from it_support.agent.intent import ParsedRequest
from it_support.agent.llm import LLMError


def test_memory_flow_from_brief(converse):
    """The assistant remembers the employee and the issue across several messages."""
    assert "employee ID" in converse("I have a VPN issue.")["response"]
    reply = converse("EMP1024")
    assert "I found your profile" in reply["response"] and "check your existing vpn tickets" in reply["response"]
    reply = converse("Yes")
    assert "TKT-10009" in reply["response"]
    assert any(a.get("tool") == "ticket_lookup" for a in reply["actions"])
    memory = converse.agent.memory(converse.thread_id)
    assert memory["employee"] == "Ravi Kumar (EMP1024)" and memory["issue_category"] == "vpn"


def test_ticket_status_resumes_after_id(converse):
    """After asking for the ID, the assistant carries on and shows the laptop ticket."""
    converse("What is the status of my laptop issue?")
    reply = converse("EMP1024")
    assert "TKT-10001" in reply["response"] and "in progress" in reply["response"]


def test_ticket_creation_requires_confirmation(converse, toolbox):
    """No ticket is created until the user says yes; then it gets a new number."""
    converse("I'm EMP1024")
    reply = converse("My VPN is not working. Please raise a ticket.")
    assert "Shall I create it?" in reply["response"]
    assert not toolbox.tickets.lookup(employee_id="EMP1024", category="vpn", open_only=True).data
    reply = converse("yes")
    assert "TKT-10011" in reply["response"] and "has been created" in reply["response"]
    assert toolbox.tickets.lookup(employee_id="EMP1024", ticket_id="TKT-10011").data[0]["category"] == "vpn"


def test_duplicate_ticket_is_flagged_and_can_be_cancelled(converse, toolbox):
    """An existing open ticket triggers a duplicate warning, and 'no' cancels safely."""
    converse("EMP1001")
    reply = converse("My VPN keeps disconnecting, please raise a ticket")
    assert "TKT-10003" in reply["response"] and "duplicate" in reply["response"]
    reply = converse("no")
    assert "no ticket was created" in reply["response"]
    assert len(toolbox.tickets.lookup(employee_id="EMP1001", category="vpn").data) == 1


def test_missing_details_are_requested(converse):
    """If details are missing, the assistant asks for them before going further."""
    converse("EMP1026")
    reply = converse("Please raise a ticket")
    assert "still need" in reply["response"]
    reply = converse("The scanner on floor 2 shows error E-201 and won't scan")
    assert "Shall I create it?" in reply["response"] and "printer" in reply["response"]


def test_unknown_employee_and_foreign_ticket(converse):
    """Unknown IDs, other people's tickets and non-existent tickets are all handled honestly."""
    assert "couldn't find employee ID" in converse("EMP9999")["response"]
    converse("EMP1024")
    assert "not linked to your employee ID" in converse("check ticket TKT-10003")["response"]
    assert "couldn't find a ticket" in converse("status of ticket TKT-99999")["response"]


def test_knowledge_and_status_need_no_employee(converse):
    """Help questions and status checks work without an employee ID."""
    reply = converse("How do I reset my VPN password?")
    assert "KB-001" in reply["response"] and "Retrieved from the knowledge base" in reply["response"]
    assert "outage" in converse("Is the Wi-Fi down?")["response"]


def test_yes_after_outage_raises_ticket(converse, toolbox):
    """After 'Is the Wi-Fi down?', 'yes' asks for the ID, then confirms and creates a network ticket."""
    assert "Would you like me to raise a ticket?" in converse("Is the Wi-Fi down?")["response"]
    assert "What is your employee ID?" in converse("yes")["response"]
    reply = converse("EMP1026")
    assert "Shall I create it?" in reply["response"] and "INC-7790" in reply["response"]
    assert "has been created" in converse("yes")["response"]
    assert len(toolbox.tickets.lookup(employee_id="EMP1026", category="network", open_only=True).data) == 1


def test_no_after_outage_creates_nothing(converse):
    """Saying 'no' to the outage offer raises no ticket."""
    converse("Is the Wi-Fi down?")
    assert "won't raise a ticket" in converse("no")["response"]


def test_healthy_service_does_not_offer_ticket(converse):
    """No ticket is offered when the service is working."""
    assert "raise a ticket?" not in converse("Is email down?")["response"]


def test_tool_failure_is_reported_gracefully(converse, toolbox, monkeypatch):
    """If the ticket database is unreachable, the user gets a clear message, not a crash."""
    monkeypatch.setattr(toolbox.tickets, "_db_path", "/nonexistent/dir/tickets.db")
    converse("EMP1024")
    reply = converse("show my tickets")
    assert reply["ok"] and "couldn't reach the ticket system" in reply["response"]


class FakeLLM:
    """A pretend AI used in tests, so no internet or API key is needed."""

    def __init__(self, parsed=None, fail=False):
        """Set what the pretend AI should answer, or make it always fail."""
        self.parsed, self.fail, self.calls = parsed, fail, []

    def parse(self, *, system, prompt, output_model):
        """Pretend to understand a message by returning the prepared answer (or failing on purpose)."""
        self.calls.append("parse")
        if self.fail:
            raise LLMError("simulated outage")
        return self.parsed.model_copy()

    def complete(self, *, system, prompt):
        """Pretend to write an answer, checking it was only given the retrieved help article."""
        self.calls.append("complete")
        if self.fail:
            raise LLMError("simulated outage")
        assert "KB-001" in prompt  # the model only sees retrieved data
        return "📚 **Retrieved from the knowledge base**\nFollow KB-001."


def test_llm_path_used_and_invented_ids_are_dropped(settings, toolbox):
    """When the AI is used, an employee ID it made up is thrown away."""
    fake = FakeLLM(ParsedRequest(intent="knowledge_question", employee_id="EMP1002",
                                    search_query="reset vpn password", category="vpn"))
    agent = ITSupportAgent(settings, toolbox, llm=fake)
    reply = agent.chat("t1", "How do I reset my VPN password?")
    assert "Follow KB-001" in reply["response"] and fake.calls == ["parse", "complete"]
    understand = reply["actions"][0]
    assert "via llm" in understand["detail"] and "employee_id" not in understand["entities"]


def test_llm_failure_falls_back_to_rules(settings, toolbox):
    """If the AI fails, the assistant still answers using the offline rules and templates."""
    agent = ITSupportAgent(settings, toolbox, llm=FakeLLM(fail=True))
    reply = agent.chat("t2", "How do I reset my VPN password?")
    assert reply["ok"] and "KB-001" in reply["response"]
    assert any("used rule-based parser" in a["detail"] for a in reply["actions"])
    assert any("used template" in a["detail"] for a in reply["actions"])
