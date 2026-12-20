# 🛟 AI IT Support Assistant (LangGraph + OpenAI + Streamlit)

An AI assistant that handles common IT support requests for **Renix Tech Enterprise**, a fictional company. It answers how-to questions from a knowledge base, looks up and raises support tickets, checks system status, and remembers context across a conversation. The workflow is a **LangGraph** state machine. An **OpenAI** model reads each request and phrases the answers. A built-in **offline mode** lets the app run with no API key.

---

## 1. Problem statement

Service desks spend a lot of time on the same repetitive requests: *"How do I reset my VPN password?"*, *"What's happening with my laptop ticket?"*, *"My VPN is broken, please log it."* Employees want answers right away. The service desk wants tickets that are complete and not duplicated. An assistant that can do this has to:

- understand free-text requests and decide **whether** a tool is needed, and **which** one;
- collect missing information over several turns, without losing context;
- **never** invent ticket data, and avoid raising tickets blindly or creating duplicates;
- make it clear which parts of an answer came from company records and which are generated suggestions.

## 2. Solution overview

| Capability | How it works |
|---|---|
| **Knowledge search** (Tool 1) | Weighted keyword search over `knowledge_base.json`. It also checks system status for the related service (e.g. a VPN incident). |
| **Ticket lookup** (Tool 2) | SQLite query, **scoped to the verified employee**. A ticket that belongs to someone else is never shown. |
| **Ticket creation** (Tool 3) | Validate the required fields → check for duplicates → ask for confirmation → create a ticket with a generated ID (`TKT-100xx`). |
| System status | Reads `system_status.json` (operational / degraded / outage / maintenance). |
| Employee verification | Looks up the employee ID in `employees.csv` before any ticket action. |
| Memory | LangGraph checkpointer (one thread per chat session) keeps the verified employee, the question waiting for an answer, the current issue and the ticket draft. |
| LLM | An OpenAI chat model (default `gpt-4o-mini`, configurable) extracts intent and entities as **structured output** (Pydantic schema via `chat.completions.parse`) and writes grounded knowledge-base answers. Rule-based fallback is used when there is no key or the API call fails. |
| UI | Streamlit chat with conversation history and a clear/reset button. |

## 3. Architecture

![Architecture](docs/architecture.png)

```mermaid
---
config:
  look: handDrawn
---
flowchart TD
    A([User question]) --> B[Understand request<br/>intent + details]
    B --> C{Decide:<br/>which action?}
    C -- how-to --> D[Knowledge Search]
    C -- ticket status --> E[Ticket Lookup]
    C -- raise ticket --> F[Ticket Creation]
    C -- outage? --> G[System Status]
    C -- info missing --> H[Ask user<br/>e.g. employee ID]
    D --> I[Generate response]
    E --> I
    F --> I
    G --> I
    H --> I
    I --> J([Final answer])
```

A simple hand-drawn flowchart; its source is `docs/architecture.mmd`. Before a ticket action the assistant also checks the employee ID, and once it's verified it carries on with what the user asked. The graph is built in `src/it_support/agent/graph.py`.

**How the LangGraph concepts map to the code**

- **State** – `AgentState` (`agent/state.py`) is a `TypedDict`. `messages` uses an `operator.add` reducer. Memory fields (`employee`, `pending_action`, `resume_intent`, `ticket_draft`, `issue_category`, `lookup_filter`) persist across turns. Per-turn fields are reset by the first node.
- **Nodes** – `understand_request`, `plan_next_step`, five tool nodes, and `generate_response` (`agent/nodes.py`).
- **Edges** – Fixed edges run START → understand → plan, and each tool node → respond → END.
- **Conditional routing** – `route_from_plan` (6 targets) and `route_after_verification`. The second one resumes what the user originally asked for once their ID is verified.
- **Tool execution** – Tools live in `tools/` and are wrapped by `@safe_tool`. Each returns a `ToolResult(ok, data, error)`, so a failing data source never crashes the graph.
- **Final response generation** – `generate_response` uses templates for facts. The LLM only phrases knowledge-base answers and small talk.
- **Memory** – `InMemorySaver` checkpointer. Each Streamlit session uses its own `thread_id`. "Clear conversation" starts a new thread.

## 4. Technology stack

- Python 3.10+ (tested on 3.13)
- **LangGraph** 1.x: workflow orchestration and checkpointed memory
- **OpenAI Python SDK** (Chat Completions with structured outputs): intent parsing and grounded answers
- **Streamlit**: chat UI
- **SQLite** for tickets; **JSON / CSV** for the knowledge base, system status and employees
- **pytest**: 39 tests covering tools, the parser, full graph conversations, the LLM path with a stubbed client, and the real OpenAI SDK client against a mocked HTTP endpoint

## 5. Project structure

```
it-support-assistant/
├── app.py                         # Streamlit UI
├── requirements.txt
├── .env.example                   # all configuration, documented
├── data/
│   ├── employees.csv              # 14 fictional employees
│   ├── knowledge_base.json        # 12 KB articles
│   ├── seed_tickets.json          # 10 tickets, seeded into data/tickets.db on first run
│   └── system_status.json         # 8 services (incl. a degraded VPN and a Wi-Fi outage)
├  ├── scripts/
│   └── reset_data.py              # reset tickets.db to the seed data
├── src/it_support/
│   ├── config.py                  # Settings from environment variables
│   ├── tools/
│   │   ├── base.py                # ToolResult + @safe_tool error handling
│   │   ├── categories.py          # categories, priorities, statuses, keyword hints
│   │   ├── employees.py           # EmployeeDirectory
│   │   ├── knowledge_base.py      # KnowledgeBase.search  (Tool 1)
│   │   ├── tickets.py             # TicketRepository.lookup (Tool 2) / create (Tool 3)
│   │   └── system_status.py       # SystemStatusService
│   └── agent/
│       ├── state.py               # AgentState + route / pending-action constants
│       ├── llm.py                 # OpenAI client wrapper (errors → LLMError)
│       ├── intent.py              # OpenAI structured-output parser + rule-based fallback
│       ├── nodes.py               # LangGraph nodes (decision logic, tool calls, validation)
│       ├── responses.py           # deterministic response templates
│       └── graph.py               # graph assembly + ITSupportAgent facade
└── tests/                         # pytest suite (uses a temporary ticket DB)
```

## 6. Setup

```bash
git clone <your-repo-url> it-support-assistant
cd it-support-assistant
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt
cp .env.example .env                                     # then set OPENAI_API_KEY to enable the LLM
```

## 7. Environment variables

You don't need any of these to run the app. With nothing set, it runs in **offline rule-based mode**.

| Variable | Default | Purpose |
|---|---|---|
| `LLM_MODE` | `auto` | `auto` (use OpenAI if `OPENAI_API_KEY` is set), `openai` (always), `rules` (never) |
| `OPENAI_API_KEY` | – | Your OpenAI API key (create one at platform.openai.com → API keys) |
| `OPENAI_MODEL` | `gpt-4o-mini` | Any chat model that supports structured outputs (e.g. `gpt-4o`, `gpt-4.1-mini`) |
| `OPENAI_BASE_URL` | – | Optional OpenAI-compatible endpoint (proxy / gateway) |
| `LLM_TEMPERATURE` | `0.2` | Sampling temperature; set `none` for reasoning models that reject it |
| `LLM_MAX_TOKENS` / `LLM_TIMEOUT_SECONDS` | `2000` / `60` | Request limits |
| `ORGANISATION_NAME` | Renix Tech Enterprise | Shown in the UI and prompts |
| `DATA_DIR`, `*_FILE` | `data/…` | Data file locations |
| `KB_TOP_K`, `KB_MIN_SCORE` | `2`, `1.0` | Knowledge-search result count and relevance threshold |
| `TICKET_ID_PREFIX`, `DEFAULT_TICKET_PRIORITY`, `MIN_DESCRIPTION_LENGTH` | `TKT`, `medium`, `10` | Ticket rules |
| `EMPLOYEE_ID_PATTERN` | `EMP\d{4}` | Regex for valid employee IDs |
| `HISTORY_WINDOW` | `8` | Number of past messages given to the LLM for context |

## 8. Running

```bash
streamlit run app.py                     # web UI at http://localhost:8501
```

Sample employee IDs: **EMP1024** (Ravi Kumar, open laptop ticket), **EMP1001** (open VPN ticket, useful for testing duplicates), **EMP1025**, **EMP1026**, **EMP1030** (suspended account). Use **EMP9999** to see the "employee not found" path.

## 9. Sample inputs and outputs

These outputs come from offline mode. Lines starting with `↳` show the assistant's internal steps, which the web UI does not display. With the OpenAI model enabled, knowledge-base answers are phrased more naturally, but they keep the same retrieved facts and labels.

**A. Knowledge search**
```
USER: How do I reset my VPN password?
  ↳ [understand] Intent: knowledge_question
  ↳ [decide] How-to question → knowledge search
  ↳ [tool] knowledge_search('How do I reset my VPN password?')
  ↳ [tool] system_status(category=vpn)
ASSISTANT:
📚 Retrieved from the knowledge base
KB-001: How to reset your VPN password
1. Go to https://passwords.renix.example and choose 'Forgot password'. …
🖥️ Retrieved from system status
- 🟠 Corporate VPN (GlobalProtect) — degraded (INC-7781): Intermittent disconnections … select the 'EU-West' gateway manually.
💡 Suggestion
If these steps don't solve it, say "raise a ticket" and I'll log it for you.
```

**B. Memory across turns (the scenario from the brief)**
```
USER: I have a VPN issue.
ASSISTANT: Sorry to hear that — I can help. What is your employee ID? (format: EMP1234)
USER: EMP1024
ASSISTANT: Thanks, Ravi — I found your profile.
           👤 Retrieved from the employee directory: Ravi Kumar (EMP1024), Data Engineer …
           Would you like me to check your existing vpn tickets?
USER: Yes
ASSISTANT: 📋 Retrieved from the ticket system — I found 1 vpn ticket(s) for you (0 open):
           TKT-10009 — VPN slow from home · Status: closed …
           None of these are still open. Would you like me to raise a new vpn ticket?
USER: Yes
ASSISTANT: Here's the ticket I'm about to raise (priority defaulted to medium …):
           Employee: Ravi Kumar (EMP1024) · Category: vpn · Description: I have a VPN issue
           Shall I create it? (yes / no)
USER: yes
ASSISTANT: ✅ Action completed — Your ticket TKT-10011 has been created.
```

**C. Ticket lookup, resumed after verification**
```
USER: What is the status of my laptop issue?
ASSISTANT: I can check that for you. What is your employee ID?
USER: EMP1024
  ↳ [tool] employee_lookup(EMP1024)
  ↳ [tool] ticket_lookup(employee=EMP1024, ticket=None, category=laptop)
ASSISTANT: 📋 Retrieved from the ticket system — TKT-10001 — Laptop overheating and shutting down
           Status: in progress · Priority: high · Latest note: Replacement fan ordered. Expected delivery 2026-12-05 …
           💡 You already have an open laptop ticket (TKT-10001), so there's no need to raise a new one.
```

**D. Duplicate prevention**
```
USER: My VPN is not working. Please raise a ticket.
ASSISTANT: I can raise a ticket for you. What is your employee ID?
USER: EMP1001
ASSISTANT: 📋 You already have an open vpn ticket: TKT-10003 — VPN disconnects every 10 minutes (open)
           To avoid a duplicate I haven't created a new one. Do you still want me to raise this new ticket?
USER: no
ASSISTANT: Okay, I've cancelled that — no ticket was created.
```

**E. Validation, missing information and safety**
```
USER: Please raise a ticket            (after verifying EMP1026)
ASSISTANT: To raise a ticket I still need: the issue category …; a short description of the problem …
USER: check ticket TKT-10003           (belongs to another employee)
ASSISTANT: ⚠️ Ticket TKT-10003 is not linked to your employee ID, so I can't share its details.
USER: status of ticket TKT-99999
ASSISTANT: I couldn't find a ticket with ID TKT-99999. Please check the number …
USER: Is the Wi-Fi down?
ASSISTANT: 🖥️ 🔴 Office Wi-Fi — outage (INC-7790): Wi-Fi outage on floors 3-4 of the Bengaluru office …
```


## 10. Key design decisions

1. **The LLM understands, code decides.** The OpenAI model turns each message into a validated `ParsedRequest` (Pydantic structured output). Deterministic Python in `plan_next_step` then picks the route and enforces every rule. Actions with side effects (creating tickets) are never chosen by free-form model output.
2. **No invented data.** Employee and ticket IDs are re-extracted from the user's text with a regex after the LLM call, so the model cannot make one up. Ticket, employee and status facts are always rendered from templates over tool output. The model only ever sees retrieved data when it writes an answer.
3. **Retrieved and generated content are labelled.** Retrieved content is marked 📋 / 📚 / 🖥️ / 👤. Suggestions are marked 💡.4. **Safe ticket creation.** The flow is validate required fields → check for duplicate open tickets in the same category → show a summary and ask "yes / no" → create. Editing any detail clears an earlier confirmation.
5. **Privacy.** Ticket lookups are filtered by the verified employee's ID.
6. **Graceful degradation.** Every tool is wrapped in `@safe_tool`. LLM errors (auth, quota/rate limit, unknown model, network, refusal, content filter, truncation) fall back to the rule-based parser and templates. The UI facade catches anything unexpected, and the user is told when something fails and that nothing was changed.
7. **Configuration over hard-coding.** Paths, model, thresholds, ID formats and default priority all come from `Settings`/`.env`.
8. **Runs anywhere.** Offline mode means the app can be evaluated with no API key and gives the same answers every time.

## 11. Limitations

- Conversation memory is in-process (`InMemorySaver`), so it is lost when the app restarts. A SQLite or Postgres checkpointer would make it durable.
- Employee "verification" only checks that the ID exists. There is no real authentication (SSO).
- Ticket updates, comments, escalation and assignment are not implemented. Only lookup and creation are.
- System status and the knowledge base are static files. They are not connected to real monitoring or ITSM systems.