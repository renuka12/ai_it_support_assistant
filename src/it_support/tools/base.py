"""Common result type for every tool so the graph can treat them uniformly."""

from __future__ import annotations

import functools
import logging
from dataclasses import asdict, dataclass, field
from typing import Any, Callable

logger = logging.getLogger(__name__)


class ToolValidationError(ValueError):
    """Error used when the user's input to a tool is incomplete or wrong (e.g. a badly formatted ID)."""


@dataclass
class ToolResult:
    """The standard 'envelope' every tool returns."""
    tool: str
    ok: bool
    data: Any = None
    error: str | None = None
    inputs: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        """Convert the result into a plain dictionary so it can be stored or displayed."""
        return asdict(self)


def safe_tool(tool_name: str) -> Callable:
    """Safety wrapper for tools so a failure never crashes the assistant."""

    def decorator(func: Callable[..., Any]) -> Callable[..., ToolResult]:
        """Wrap one tool function with the safety net described above."""
        @functools.wraps(func)
        def wrapper(*args: Any, **kwargs: Any) -> ToolResult:
            """Run the tool; turn its answer or its error into a ToolResult."""
            try:
                return ToolResult(tool=tool_name, ok=True, data=func(*args, **kwargs), inputs=kwargs)
            except ToolValidationError as exc:
                return ToolResult(tool=tool_name, ok=False, error=str(exc), inputs=kwargs)
            except Exception as exc:  # noqa: BLE001 - any data-source failure must be reported, not raised
                logger.exception("Tool %s failed", tool_name)
                return ToolResult(
                    tool=tool_name,
                    ok=False,
                    error=f"The {tool_name} service is temporarily unavailable ({type(exc).__name__}).",
                    inputs=kwargs,
                )

        return wrapper

    return decorator
