"""Ticket lookup and creation tools backed by SQLite (seeded from a JSON file on first run)."""

from __future__ import annotations

import json
import sqlite3
from contextlib import closing
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from .base import ToolValidationError, safe_tool
from .categories import OPEN_STATUSES, TICKET_CATEGORIES, TICKET_PRIORITIES

COLUMNS = (
    "ticket_id", "employee_id", "category", "subject", "description", "priority",
    "status", "assigned_to", "created_at", "updated_at", "resolution_notes",
)
SCHEMA = f"""
CREATE TABLE IF NOT EXISTS tickets (
    ticket_id TEXT PRIMARY KEY,
    employee_id TEXT NOT NULL,
    category TEXT NOT NULL,
    subject TEXT NOT NULL,
    description TEXT NOT NULL,
    priority TEXT NOT NULL,
    status TEXT NOT NULL,
    assigned_to TEXT,
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL,
    resolution_notes TEXT DEFAULT ''
);
"""
NEW_TICKET_QUEUE = "Service Desk - Triage"
SUBJECT_MAX_LENGTH = 80


def _now_iso() -> str:
    """Current date and time in UTC, written in the standard format, e.g. '2026-12-04T17:19:40Z'."""
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat().replace("+00:00", "Z")


class TicketRepository:
    """The support-ticket database (a small SQLite file)."""
    def __init__(self, db_path: Path, seed_path: Path, id_prefix: str, min_description_length: int) -> None:
        """Set up the ticket database and fill it with sample tickets on first use."""
        self._db_path = db_path
        self._seed_path = seed_path
        self._id_prefix = id_prefix
        self._min_description_length = min_description_length
        self._initialise()

    # ----------------------------------------------------------------- storage
    def _connect(self) -> sqlite3.Connection:
        """Open a connection to the ticket database."""
        connection = sqlite3.connect(self._db_path)
        connection.row_factory = sqlite3.Row
        return connection

    def _initialise(self) -> None:
        """Create the tickets table if needed, and load the sample tickets if the table is empty."""
        self._db_path.parent.mkdir(parents=True, exist_ok=True)
        with closing(self._connect()) as conn, conn:
            conn.executescript(SCHEMA)
            if conn.execute("SELECT COUNT(*) FROM tickets").fetchone()[0] == 0 and self._seed_path.exists():
                seed = json.loads(self._seed_path.read_text(encoding="utf-8"))
                conn.executemany(
                    f"INSERT INTO tickets ({', '.join(COLUMNS)}) VALUES ({', '.join('?' * len(COLUMNS))})",
                    [tuple(ticket.get(column, "") for column in COLUMNS) for ticket in seed],
                )

    def _query(self, sql: str, params: tuple[Any, ...] = ()) -> list[dict[str, Any]]:
        """Run a read-only database query and return the rows as plain dictionaries."""
        with closing(self._connect()) as conn:
            return [dict(row) for row in conn.execute(sql, params).fetchall()]

    def _next_ticket_id(self, conn: sqlite3.Connection) -> str:
        """Work out the next free ticket number (highest existing number + 1, e.g. TKT-10011)."""
        rows = conn.execute("SELECT ticket_id FROM tickets WHERE ticket_id LIKE ?", (f"{self._id_prefix}-%",))
        numbers = [int(row[0].split("-")[-1]) for row in rows if row[0].split("-")[-1].isdigit()]
        return f"{self._id_prefix}-{(max(numbers) + 1) if numbers else 10001}"

    # ------------------------------------------------------------------- tools
    @safe_tool("ticket_lookup")
    def lookup(
        self,
        employee_id: str,
        ticket_id: str | None = None,
        category: str | None = None,
        open_only: bool = False,
    ) -> list[dict[str, Any]]:
        """Find an employee's own tickets, newest first (Tool 2: Ticket Lookup)."""
        if not employee_id:
            raise ToolValidationError("An employee ID is required to look up tickets.")
        sql = "SELECT * FROM tickets WHERE employee_id = ?"
        params: list[Any] = [employee_id.upper()]
        if ticket_id:
            sql += " AND ticket_id = ?"
            params.append(ticket_id.upper())
        if category:
            sql += " AND category = ?"
            params.append(category)
        if open_only:
            sql += f" AND status IN ({', '.join('?' * len(OPEN_STATUSES))})"
            params.extend(OPEN_STATUSES)
        sql += " ORDER BY created_at DESC"
        return self._query(sql, tuple(params))

    def ticket_exists(self, ticket_id: str) -> bool:
        """Check whether a ticket number exists at all (whoever it belongs to)."""
        return bool(self._query("SELECT 1 FROM tickets WHERE ticket_id = ?", (ticket_id.upper(),)))

    @safe_tool("find_duplicates")
    def find_open_duplicates(self, employee_id: str, category: str) -> list[dict[str, Any]]:
        """Find open tickets the employee already has in the same category."""
        placeholders = ", ".join("?" * len(OPEN_STATUSES))
        return self._query(
            f"SELECT * FROM tickets WHERE employee_id = ? AND category = ? AND status IN ({placeholders}) "
            "ORDER BY created_at DESC",
            (employee_id.upper(), category, *OPEN_STATUSES),
        )

    def validate_new_ticket(self, employee_id: str, category: str | None, description: str | None,
                            priority: str | None) -> list[str]:
        """List anything missing from a new ticket; an empty list means it's ready."""
        problems: list[str] = []
        if not employee_id:
            problems.append("a verified employee ID")
        if category not in TICKET_CATEGORIES:
            problems.append(f"the issue category (one of: {', '.join(TICKET_CATEGORIES)})")
        if not description or len(description.strip()) < self._min_description_length:
            problems.append(f"a short description of the problem (at least {self._min_description_length} characters)")
        if priority not in TICKET_PRIORITIES:
            problems.append(f"a priority (one of: {', '.join(TICKET_PRIORITIES)})")
        return problems

    @safe_tool("create_ticket")
    def create(self, employee_id: str, category: str, description: str, priority: str,
               subject: str | None = None) -> dict[str, Any]:
        """Save a new ticket with a new ticket number (Tool 3: Ticket Creation)."""
        problems = self.validate_new_ticket(employee_id, category, description, priority)
        if problems:
            raise ToolValidationError("Cannot create the ticket. Missing or invalid: " + "; ".join(problems) + ".")
        description = description.strip()
        subject = (subject or description).strip().splitlines()[0][:SUBJECT_MAX_LENGTH]
        now = _now_iso()
        with closing(self._connect()) as conn, conn:
            ticket = {
                "ticket_id": self._next_ticket_id(conn),
                "employee_id": employee_id.upper(),
                "category": category,
                "subject": subject,
                "description": description,
                "priority": priority,
                "status": "open",
                "assigned_to": NEW_TICKET_QUEUE,
                "created_at": now,
                "updated_at": now,
                "resolution_notes": "",
            }
            conn.execute(
                f"INSERT INTO tickets ({', '.join(COLUMNS)}) VALUES ({', '.join('?' * len(COLUMNS))})",
                tuple(ticket[column] for column in COLUMNS),
            )
        return ticket
