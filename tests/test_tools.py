from it_support.tools.base import safe_tool


def test_employee_lookup(toolbox):
    """Employees are found by ID; unknown IDs return nothing; badly formatted IDs are rejected."""
    assert toolbox.employees.lookup(employee_id="emp1024").data["full_name"] == "Ravi Kumar"
    assert toolbox.employees.lookup(employee_id="EMP9999").data is None
    invalid = toolbox.employees.lookup(employee_id="12345")
    assert not invalid.ok and "not a valid employee ID" in invalid.error


def test_knowledge_search_ranks_relevant_article_first(toolbox):
    """The VPN-password question returns the VPN-password article first."""
    result = toolbox.knowledge_base.search(query="How do I reset my VPN password?", top_k=2, min_score=1.0)
    assert result.ok and result.data[0]["article_id"] == "KB-001"


def test_knowledge_search_no_match_and_empty_query(toolbox):
    """Nonsense finds no article, and an empty question is refused."""
    assert toolbox.knowledge_base.search(query="quantum banana", top_k=2, min_score=1.0).data == []
    assert not toolbox.knowledge_base.search(query="   ", top_k=2, min_score=1.0).ok


def test_ticket_lookup_is_scoped_to_employee(toolbox):
    """An employee only sees their own tickets, never someone else's."""
    own = toolbox.tickets.lookup(employee_id="EMP1024", category="laptop")
    assert [t["ticket_id"] for t in own.data] == ["TKT-10001"]
    other = toolbox.tickets.lookup(employee_id="EMP1024", ticket_id="TKT-10003")
    assert other.data == []


def test_create_ticket_validates_and_generates_id(toolbox):
    """Incomplete tickets are refused; a valid one is saved with the next ticket number."""
    bad = toolbox.tickets.create(employee_id="EMP1024", category="vpn", description="short", priority="medium")
    assert not bad.ok and "description" in bad.error
    created = toolbox.tickets.create(employee_id="EMP1024", category="vpn",
                                     description="VPN fails with error 403 since this morning", priority="high")
    assert created.ok and created.data["ticket_id"] == "TKT-10011" and created.data["status"] == "open"
    assert toolbox.tickets.lookup(employee_id="EMP1024", ticket_id="TKT-10011").data


def test_duplicate_detection(toolbox):
    """An open ticket in the same category is reported as a possible duplicate."""
    assert [t["ticket_id"] for t in toolbox.tickets.find_open_duplicates(employee_id="EMP1001", category="vpn").data] == ["TKT-10003"]
    assert toolbox.tickets.find_open_duplicates(employee_id="EMP1024", category="vpn").data == []


def test_system_status_filter(toolbox):
    """Status can be filtered by category; an unknown service returns all services instead."""
    data = toolbox.system_status.get_status(category="vpn").data
    assert data["filtered"] and data["services"][0]["status"] == "degraded"
    assert not toolbox.system_status.get_status(service="unknown-thing").data["filtered"]


def test_safe_tool_turns_exceptions_into_results():
    """A tool that crashes returns a friendly 'unavailable' result instead of breaking the app."""
    @safe_tool("broken")
    def broken():
        """A pretend tool that always fails, used to test the safety net."""
        raise OSError("disk gone")

    result = broken()
    assert not result.ok and "temporarily unavailable" in result.error
