"""Chat web page for the IT Support Assistant (start it with: streamlit run app.py)."""

from __future__ import annotations

import sys
import uuid
from pathlib import Path

import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))

from it_support.agent import ITSupportAgent  # noqa: E402
from it_support.config import get_settings  # noqa: E402

EXAMPLE_PROMPTS = [
    "How do I reset my VPN password?",
    "I have a VPN issue.",
    "What is the status of my laptop issue?",
    "My VPN is not working. Please raise a ticket.",
    "Is the Wi-Fi down?",
]


@st.cache_resource(show_spinner="Starting the assistant…")
def load_agent() -> ITSupportAgent:
    """Create the assistant once and reuse it."""
    return ITSupportAgent(get_settings())


def reset_conversation() -> None:
    """Start a brand-new chat."""
    st.session_state.thread_id = str(uuid.uuid4())
    st.session_state.chat_log = []


def handle_user_message(agent: ITSupportAgent, text: str) -> None:
    """Send what the user typed to the assistant and store both sides of the exchange."""
    st.session_state.chat_log.append({"role": "user", "content": text})
    with st.spinner("Working on it…"):
        reply = agent.chat(st.session_state.thread_id, text)
    st.session_state.chat_log.append({"role": "assistant", "content": reply["response"],
                                      "ok": reply["ok"]})


def main() -> None:
    """Build the whole web page."""
    settings = get_settings()
    st.set_page_config(page_title=f"{settings.organisation_name} IT Support", page_icon="🛟", layout="wide")
    if "thread_id" not in st.session_state:
        reset_conversation()

    try:
        agent = load_agent()
    except Exception as exc:  # noqa: BLE001 - e.g. a missing data file
        st.error(f"The assistant could not start: {exc}. Check the DATA_DIR setting and the files in it.")
        st.stop()

    with st.sidebar:
        st.header("🛟 IT Support Assistant")
        st.caption(settings.organisation_name)
        st.markdown(f"**Mode:** {agent.mode}")
        if not agent.llm:
            st.info("No OpenAI API key found, so the offline rule-based parser and templates are used. "
                    "Set OPENAI_API_KEY in .env to enable the LLM.")
        st.button("🧹 Clear conversation", on_click=reset_conversation, use_container_width=True)

        st.subheader("💡 Try")
        for prompt in EXAMPLE_PROMPTS:
            if st.button(prompt, use_container_width=True):
                handle_user_message(agent, prompt)
                st.rerun()
        st.caption("Sample employee IDs: EMP1024, EMP1001, EMP1025")

    st.title("IT Support Assistant")
    st.caption("Ask a how-to question, check your tickets, raise a ticket or check system status. "
               "Sections marked 📋📚🖥️👤 are retrieved from company systems; 💡 marks suggestions.")

    if not st.session_state.chat_log:
        with st.chat_message("assistant"):
            st.markdown("Hi! 👋 I'm your IT support assistant. How can I help you today?")
    for entry in st.session_state.chat_log:
        with st.chat_message(entry["role"]):
            if entry["role"] == "assistant" and not entry.get("ok", True):
                st.error(entry["content"])
            else:
                st.markdown(entry["content"])

    if text := st.chat_input("Describe your IT question or problem…"):
        handle_user_message(agent, text)
        st.rerun()


if __name__ == "__main__":
    main()
