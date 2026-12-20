"""Employee directory tool backed by a CSV file."""

from __future__ import annotations

import csv
import re
from pathlib import Path

from .base import ToolValidationError, safe_tool


class EmployeeDirectory:
    """The company's employee list, read from employees.csv."""
    def __init__(self, csv_path: Path, employee_id_pattern: str) -> None:
        """Remember where the employee file is and what a valid employee ID looks like (e.g. EMP1024)."""
        self._csv_path = csv_path
        self._id_regex = re.compile(rf"^{employee_id_pattern}$", re.IGNORECASE)

    def normalise_id(self, employee_id: str) -> str:
        """Tidy up an employee ID: remove spaces and use capitals ('emp1024 ' -> 'EMP1024')."""
        return employee_id.strip().upper()

    def is_valid_id(self, employee_id: str) -> bool:
        """Check that an ID has the right format (e.g. 'EMP' followed by 4 digits)."""
        return bool(self._id_regex.match(employee_id.strip()))

    def _load(self) -> dict[str, dict[str, str]]:
        # Read on every call so edits to the CSV are picked up without a restart.
        """Read the employee file and return everyone, organised by employee ID."""
        with self._csv_path.open(newline="", encoding="utf-8") as handle:
            return {row["employee_id"].upper(): row for row in csv.DictReader(handle)}

    @safe_tool("employee_lookup")
    def lookup(self, employee_id: str) -> dict[str, str] | None:
        """Find an employee's profile by their ID."""
        if not self.is_valid_id(employee_id):
            raise ToolValidationError(f"'{employee_id}' is not a valid employee ID (expected a format like EMP1024).")
        return self._load().get(self.normalise_id(employee_id))
