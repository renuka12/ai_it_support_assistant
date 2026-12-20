"""System status tool backed by a JSON file."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from .base import safe_tool


class SystemStatusService:
    """The 'is it down?' board for company services (VPN, email, Wi-Fi...), read from system_status.json."""
    def __init__(self, json_path: Path) -> None:
        """Remember where the system-status file is."""
        self._json_path = json_path

    def _load(self) -> dict[str, Any]:
        """Read the current status of all services from the file."""
        with self._json_path.open(encoding="utf-8") as handle:
            return json.load(handle)

    @staticmethod
    def _matches(service: dict[str, Any], term: str) -> bool:
        """Check whether a service matches what the user asked about (by its ID, name, category or nicknames)."""
        term = term.lower().strip()
        names = [service["service_id"], service["name"].lower(), service.get("category", ""), *service.get("aliases", [])]
        return any(term == name or term in name or name in term for name in names if name)

    @safe_tool("system_status")
    def get_status(self, service: str | None = None, category: str | None = None) -> dict[str, Any]:
        """Get the status of one service, or of all services if no match is found."""
        payload = self._load()
        services = payload["services"]
        matched: list[dict[str, Any]] = []
        if service:
            matched = [item for item in services if self._matches(item, service)]
        if not matched and category:
            matched = [item for item in services if item.get("category") == category]
        filtered = bool(matched)
        return {
            "last_updated": payload.get("last_updated"),
            "filtered": filtered,
            "services": matched if filtered else services,
        }
