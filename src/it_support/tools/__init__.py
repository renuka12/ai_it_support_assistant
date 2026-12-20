"""Local tools/data sources the agent can call."""

from __future__ import annotations

from dataclasses import dataclass

from ..config import Settings
from .base import ToolResult, ToolValidationError
from .employees import EmployeeDirectory
from .knowledge_base import KnowledgeBase
from .system_status import SystemStatusService
from .tickets import TicketRepository


@dataclass
class Toolbox:
    """A box holding all the tools the assistant can use: employee list, help articles,"""
    employees: EmployeeDirectory
    knowledge_base: KnowledgeBase
    tickets: TicketRepository
    system_status: SystemStatusService

    @classmethod
    def from_settings(cls, settings: Settings) -> "Toolbox":
        """Build every tool using the file locations and rules from the settings."""
        return cls(
            employees=EmployeeDirectory(settings.employees_file, settings.employee_id_pattern),
            knowledge_base=KnowledgeBase(settings.knowledge_base_file),
            tickets=TicketRepository(
                settings.tickets_db_file,
                settings.seed_tickets_file,
                settings.ticket_id_prefix,
                settings.min_description_length,
            ),
            system_status=SystemStatusService(settings.system_status_file),
        )


__all__ = ["Toolbox", "ToolResult", "ToolValidationError"]
