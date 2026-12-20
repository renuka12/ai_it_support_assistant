"""Delete the SQLite ticket database so it is re-seeded from data/seed_tickets.json on next start."""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from it_support.config import get_settings  # noqa: E402
from it_support.tools import Toolbox  # noqa: E402

if __name__ == "__main__":
    settings = get_settings()
    settings.tickets_db_file.unlink(missing_ok=True)
    Toolbox.from_settings(settings)  # re-creates and seeds the database
    print(f"Ticket database reset: {settings.tickets_db_file}")
