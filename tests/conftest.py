import dataclasses
import sys
import uuid
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from it_support.agent import ITSupportAgent  # noqa: E402
from it_support.config import get_settings  # noqa: E402
from it_support.tools import Toolbox  # noqa: E402


@pytest.fixture
def settings(tmp_path):
    """Test settings: the real sample data, but a temporary ticket database and no AI."""
    return dataclasses.replace(get_settings(), tickets_db_file=tmp_path / "tickets.db", llm_mode="rules")


@pytest.fixture
def toolbox(settings):
    """All the tools, built from the test settings."""
    return Toolbox.from_settings(settings)


@pytest.fixture
def agent(settings, toolbox):
    """A complete assistant built from the test settings and tools."""
    return ITSupportAgent(settings, toolbox)


@pytest.fixture
def converse(agent):
    """Gives tests a simple send('message') function that talks to one ongoing chat."""
    thread_id = str(uuid.uuid4())

    def send(text):
        """Send one message in this test chat and return the assistant's reply."""
        return agent.chat(thread_id, text)

    send.agent = agent
    send.thread_id = thread_id
    return send
