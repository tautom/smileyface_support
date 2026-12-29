# SmileyFaceSupport

SmileyFaceSupport is a multi-agent HR and IT support assistant. An employee asks a question in the command line or Gradio UI. An orchestrator routes the request to HR, IT, escalation, or a mix of those workers. Answers come from local knowledge bases. When a ticket is needed, the assistant collects employee details and creates or looks up an issue in Notion.

## What it does

- Answers HR questions from `hr_policy.json`.
- Answers IT questions from the Hugging Face dataset `w1z4rd3k/it-support-l1-ticket-classification`.
- Handles mixed questions by sending work to more than one specialist and combining the replies.
- Looks up ticket status and opens Notion tickets after collecting employee ID, email, issue description, and confirmation.
- Escalates to a human-support flow when the request needs a ticket or a person.
- Applies input and output guardrails before the employee sees a reply.
- Keeps conversation history for the current session, with a limit of 10 turns.

Sample questions:

- HR: `What are the overtime policies?`
- IT: `How do I fix my printer connectivity issue?`
- Mixed: `How do I fix my wifi connectivity issue and what are the bribery policies?`
- Ticket status: `What is the status of ticket IBD-8?`
- Escalation: `How many days of leave do I have left?`

## How it works

![SmileyFaceSupport architectural diagram](architectural_diagram.png)

The architectural diagram shows the parent graph, HR and IT subgraphs, escalation path, and how messages and history move between them.

Startup loads both knowledge bases into an in-memory Qdrant index. That index lives only in the running process, so the app rebuilds it every time it starts.

Each user turn goes through this flow:

1. Input guardrails check the message.
2. The orchestrator classifies the request and dispatches one or more workers.
3. The HR and IT workers search their knowledge bases with hybrid dense and sparse retrieval.
4. If search confidence is low, or the employee asks for a ticket, the graph pauses and asks for employee ID, email, issue description, and confirmation.
5. The escalation worker uses Notion to create or retrieve tickets.
6. A synthesizer writes the final reply when more than one worker answered.
7. Output guardrails check the reply before it is shown.

The graph is built with LangGraph. Conversation state is stored with an in-memory checkpointer.

Ticket lookup and ticket creation use the Notion **IT Issue Database**. Issue IDs look like `IBD-8`.

![Notion IT Issue Database](resources/notion_database_screenshot.png)

## Notion MCP server

Ticket tools do not call the Notion HTTP API directly. They start the official Notion MCP server as a local child process and talk to it over **stdio**.

When a lookup or create request runs, the app launches:

```bash
npx -y @notionhq/notion-mcp-server
```

The MCP client uses `transport: "stdio"`. The server reads `NOTION_TOKEN` from the process environment, exposes Notion tools to a short-lived GPT-4o agent, and exits when that ticket request finishes. There is no separate Notion MCP service to start by hand, and the server does not listen on a network port.

Node.js and `npx` must be installed so this local stdio server can start. The first ticket request may download `@notionhq/notion-mcp-server`.

## Requirements

- Python 3.12 or later
- [uv](https://docs.astral.sh/uv/)
- Node.js and `npx`, used to start the local Notion MCP stdio server
- An OpenAI API key
- LangSmith, Hugging Face, and Notion credentials

The first startup downloads the IT dataset, embedding models, and related files. That can take a few minutes.

## Setup

From the project root:

```bash
uv sync
uv run python -m spacy download en_core_web_lg
cp .env.example .env
```

Edit `.env` and fill in your keys. Do not commit `.env`.

### Environment variables

| Variable | Required | Purpose |
| --- | --- | --- |
| `OPENAI_API_KEY` | Yes | Chat, embeddings, moderation, and the injection classifier |
| `LANGCHAIN_API_KEY` or `LANGSMITH_API_KEY` | No | LangSmith tracing and evaluation |
| `LANGSMITH_TRACING` | No | Set to `true` to send traces |
| `LANGSMITH_PROJECT` | No | LangSmith project name. Default: `smileyface_support` |
| `HF_TOKEN` | No | Hugging Face access when downloading the IT dataset |
| `NOTION_TOKEN` | For tickets | Notion integration token |
| `NOTION_DATABASE_ID` | For tickets | Notion database ID |
| `NOTION_DATA_SOURCE_ID` | For tickets | Notion data source ID |
| `NOTION_DATABASE_NAME` | For tickets | Notion database title |

HR and IT questions still work without Notion. Ticket lookup and ticket creation need the Notion token and database settings.

The spaCy model `en_core_web_lg` is used by Presidio for PII detection. If it is missing, the assistant still runs, but PII redaction is skipped.

## Run the app

Command-line chat:

```bash
uv run python -m src.main
```

or:

```bash
uv run python -m src.main --mode cli
```

Type `quit`, `exit`, or `bye` to leave. If the assistant needs ticket details, it will ask follow-up questions in the same session.

Single question:

```bash
uv run python -m src.main --query "What are the overtime policies?"
```

Gradio UI:

```bash
uv run python -m src.main --mode ui
```

The UI listens on [http://127.0.0.1:7860](http://127.0.0.1:7860). Use `--port` to choose another port:

```bash
uv run python -m src.main --mode ui --port 7861
```

Use **New session** in the UI to reset the conversation and the 10-turn limit.

## Guardrails

Input checks:

- OpenAI Moderation
- Regex blocks for SSN extraction and harmful requests
- An LLM prompt-injection classifier
- Presidio redaction of phone numbers, credit cards, and SSNs

Email addresses in the employee input are kept so ticket collection can work.

Output checks:

- SSN leak detection
- Toxic-language detection
- OpenAI Moderation
- Presidio redaction of names, emails, phone numbers, credit cards, SSNs, and URLs

Blocked requests receive a safe fallback reply.

## Tests

Run the full suite:

```bash
uv run python -m pytest tests -q
```

Run only the unit tests that do not call OpenAI:

```bash
uv run python -m pytest tests --ignore=tests/guardrailstests.py -q
```

The unit tests cover routing state, retries, contact handling, ticket helpers, corpus loading, evaluation scoring, graph routers, the Gradio session helpers, assistant turn handling, and prompt builders.

`tests/guardrailstests.py` covers regex blocking, allowed HR and IT questions, SSN leak handling, and the prompt-injection classifier. The injection tests call OpenAI.

## Evaluation

The evaluation script loads the knowledge bases, runs the assistant on the labeled routing dataset, and reports LangSmith scores:

```bash
uv run python -m src.evaluations
```

It measures:

- Routing accuracy
- Synthesis accuracy
- Whether the expected HR or IT search tool was used
- DeepEval faithfulness
- DeepEval hallucination, reported as groundedness so higher is better

The DeepEval pass threshold is `0.7`. Faithfulness and hallucination use OpenAI as the judge model and need `OPENAI_API_KEY`. LangSmith results need a LangSmith API key.

## Project layout

```text
smileyface_support/
├── hr_policy.json          HR knowledge base
├── architectural_diagram.png  Graph, subgraph, and history workflow
├── resources/
│   └── notion_database_screenshot.png  Notion IT Issue Database screenshot
├── pyproject.toml          Project dependencies
├── uv.lock                 Locked dependency versions
├── .env.example            Template for local secrets
├── src/
│   ├── main.py             CLI and UI entry point
│   ├── ui.py               Gradio chat interface
│   ├── graph.py            Parent LangGraph workflow
│   ├── nodes.py            Orchestrator, workers, and synthesizer
│   ├── tools.py            Knowledge-base search and Notion tools
│   ├── corpus.py           Dataset loading, embeddings, and Qdrant search
│   ├── guardrails.py       Input and output safety checks
│   ├── evaluations.py      LangSmith and DeepEval runner
│   ├── eval_data.py        Routing evaluation examples
│   ├── config.py           Environment, logging, and model clients
│   └── state.py            Graph state and routing schema
└── tests/                  Unit tests and guardrail tests
```

## Troubleshooting

- **The app exits at startup.** Confirm `OPENAI_API_KEY` is set in `.env`.
- **Knowledge-base load fails.** Check network access to Hugging Face and that `hr_policy.json` is in the project root.
- **Ticket tools fail.** Confirm Node.js and `npx` are installed, and that the Notion token and database settings are in `.env`. The app starts `@notionhq/notion-mcp-server` locally over stdio when a ticket tool runs. Restart the app after changing `.env`.
- **PII is not redacted.** Install `en_core_web_lg` and restart.
- **LangSmith tracing is off.** Add `LANGCHAIN_API_KEY` or `LANGSMITH_API_KEY`.
