"""
Tools for the SmileyFaceSupport agent.
"""

from __future__ import annotations

import asyncio
import os
import re
import time

from langchain.agents import create_agent
from langchain_core.tools import tool
from langchain_mcp_adapters.client import MultiServerMCPClient
from langchain_mcp_adapters.tools import load_mcp_tools
from langchain_openai import ChatOpenAI
from src.corpus import (
    QDRANT_CLIENT,
    IT_COLLECTION_NAME,
    HR_COLLECTION_NAME,
    retrieve_using_rrf_and_return_top_k,
    retrieve_hr_using_rrf_and_return_top_k,
)
from src.config import (
    NOTION_DATABASE_ID,
    NOTION_DATABASE_NAME,
    NOTION_DATA_SOURCE_ID,
    logger,
)
from src.resilience import (
    HR_SEARCH_FAILED_MESSAGE,
    IT_SEARCH_FAILED_MESSAGE,
    NOTION_UNAVAILABLE_MESSAGE,
    RETRY_DELAY_SECONDS,
    TICKET_CREATE_FAILED_MESSAGE,
    TICKET_LOOKUP_FAILED_MESSAGE,
    retry_call,
)

@tool
def search_it_knowledge_base(query: str) -> str:
    """Search the IT knowledge base for the most relevant answer."""
    logger.info("search_it_knowledge_base  query=%r", query)
    try:
        records = retrieve_using_rrf_and_return_top_k(query, 
            client=QDRANT_CLIENT, collection_name=IT_COLLECTION_NAME)
        if not records:
            return "No records found matching your query."
        results = "Found the following records:\n\n"
        for i, record in enumerate(records, 1):
            fused_score = record.payload.get("fused_score")
            score_label = f"{fused_score:.4f}" if isinstance(fused_score, float) else "n/a"
            text = record.payload["text"].replace("\n", " ")
            results += f"Record {i} (fused_score={score_label}):\n{text}\n\n"
        return results
    except Exception as e:
        logger.error("Error searching IT knowledge base: %s", e)
        return IT_SEARCH_FAILED_MESSAGE

@tool
def search_hr_knowledge_base(query: str) -> str:
    """Search the HR knowledge base for the most relevant answer."""
    logger.info("search_hr_knowledge_base  query=%r", query)
    try:
        records = retrieve_hr_using_rrf_and_return_top_k(
            query, client=QDRANT_CLIENT, collection_name=HR_COLLECTION_NAME
        )
        if not records:
            return "No records found matching your query."
        results = "Found the following records:\n\n"
        for i, record in enumerate(records, 1):
            fused_score = record.payload.get("fused_score")
            score_label = f"{fused_score:.4f}" if isinstance(fused_score, float) else "n/a"
            text = record.payload["text"].replace("\n", " ")
            results += f"Record {i} (fused_score={score_label}):\n{text}\n\n"
        return results
    except Exception as e:
        logger.error("Error searching HR knowledge base: %s", e)
        return HR_SEARCH_FAILED_MESSAGE


class NotionStartupError(Exception):
    """Raised when the Notion MCP server could not be started."""


def notion_token_configured() -> bool:
    """True when a Notion token is present."""
    return bool(os.environ.get("NOTION_TOKEN", "").strip())


async def _ask_notion(prompt: str, invoke_started: dict[str, bool] | None = None) -> str:
    """Run the request against the Notion MCP server and return the final answer."""
    notion_token = os.environ.get("NOTION_TOKEN", "").strip()
    if not notion_token:
        raise NotionStartupError(NOTION_UNAVAILABLE_MESSAGE)

    mcp_config = {
        "notion": {
            "transport": "stdio",
            "command": "npx",
            "args": ["-y", "@notionhq/notion-mcp-server"],
            "env": {
                "NOTION_TOKEN": notion_token,
                "PATH": os.environ.get("PATH", ""),
            },
        }
    }
    notion_llm = ChatOpenAI(model="gpt-4o", temperature=0)
    try:
        try:
            client = MultiServerMCPClient(mcp_config)
            async with client.session("notion") as session:
                try:
                    notion_tools = await load_mcp_tools(session)
                    agent = create_agent(notion_llm, tools=notion_tools)
                except Exception as exc:
                    raise NotionStartupError("Could not start the Notion connection.") from exc
                if invoke_started is not None:
                    invoke_started["value"] = True
                response = await agent.ainvoke({"messages": [("user", prompt)]})
        except NotionStartupError:
            raise
        except Exception as exc:
            if invoke_started is not None and invoke_started.get("value"):
                raise
            raise NotionStartupError("Could not start the Notion connection.") from exc
        content = response["messages"][-1].content
        return content if isinstance(content, str) else str(content)
    finally:
        # Close the OpenAI client before asyncio.run shuts down this loop.
        root = notion_llm.root_async_client
        if root is not None and not root.is_closed():
            await root.close()


def _issue_number(issue_id: str) -> int | None:
    """Return the numeric part of an id such as IBD-26."""
    match = re.search(r"(\d+)\s*$", issue_id.strip())
    return int(match.group(1)) if match else None


@tool
def retrieve_employee_issue(issue_id: str) -> str:
    """Retrieve an employee issue from the Notion IT Issue Database."""
    logger.info("retrieve_employee_issue  issue_id=%r", issue_id)
    issue_number = _issue_number(issue_id)
    if issue_number is None:
        return f"Error retrieving customer issue: {issue_id!r} has no issue number."
    prompt = (
        f"In the Notion database titled {NOTION_DATABASE_NAME} and database id {NOTION_DATABASE_ID},find the single issue "
        f"whose Issue ID property equals {issue_number}. "
        "Search for the database, then query its data source with a filter on the "
        "Issue ID property. Return the issue details. If no row matches, say this issue is not found in the database."
        f"The data source id is {NOTION_DATA_SOURCE_ID} "
        "Use this request body exactly:\n"
        f'{{"data_source_id": "{NOTION_DATA_SOURCE_ID}", '
        f'"filter": {{"property": "Issue ID", "unique_id": {{"equals": {issue_number}}}}}}}\n'
        "Issue ID is a unique_id property. equals must be that integer. "
        "Do not use a rich_text filter, a number filter, or the text "
        f"'{issue_id}'. Do not query a different id if this request returns an error.\n"
        "Return the Bug Title, Description, Category, Status, Priority, Tags, "
        "Affected Systems, and the Issue ID. "
    )
    if not notion_token_configured():
        logger.error("Cannot retrieve employee issue: NOTION_TOKEN is missing")
        return NOTION_UNAVAILABLE_MESSAGE
    try:
        return retry_call(
            lambda: asyncio.run(_ask_notion(prompt)),
            label="retrieve employee issue",
        )
    except Exception as e:
        logger.error("Error retrieving customer issue: %s", e)
        return TICKET_LOOKUP_FAILED_MESSAGE


@tool
def create_employee_issue(
    title: str,
    description: str,
    category: str,
    status: str,
    priority: str,
    tags: list[str],
    affected_systems: list[str],
    date_reported: str,
) -> str:
    """Create a new employee issue in the Notion Employee Support database."""
    logger.info("create_employee_issue  title=%r", title)
    systems = ", ".join(affected_systems) if affected_systems else "None"
    description = f"{description}\nDate reported: {date_reported}"
    prompt = (
        f"Create one row in the Notion database titled {NOTION_DATABASE_NAME} "
        f"(database id {NOTION_DATABASE_ID}). "
        "Retrieve that database first and copy its property types. "
        "Bug Title is the title. Description and Affected Systems are rich text. "
        "Category, Status, and Priority are select properties, never status properties. "
        "Tags is a multi-select. Do not set Date Reported; Notion sets that automatically.\n"
        "Use this page body:\n"
        "{\n"
        f'  "parent": {{"database_id": "{NOTION_DATABASE_ID}"}},\n'
        '  "properties": {\n'
        f'    "Bug Title": {{"title": [{{"text": {{"content": {title!r}}}}}]}},\n'
        f'    "Description": {{"rich_text": [{{"text": {{"content": {description!r}}}}}]}},\n'
        f'    "Category": {{"select": {{"name": {category!r}}}}},\n'
        f'    "Status": {{"select": {{"name": {status!r}}}}},\n'
        f'    "Priority": {{"select": {{"name": {priority!r}}}}},\n'
        f'    "Tags": {{"multi_select": [{", ".join(repr({"name": tag}) for tag in tags)}]}},\n'
        f'    "Affected Systems": {{"rich_text": [{{"text": {{"content": {systems!r}}}}}]}}\n'
        "  }\n"
        "}\n"
        "If a select name is not one of the database options, choose the closest existing option. "
        "Status options include Open, Reported, Investigating, In Progress, Waiting, Resolved, and Closed. "
        "Return the id from field 'Issue ID' and url of the created ticket. If creation fails, include the Notion error message."
    )
    if not notion_token_configured():
        logger.error("Cannot create employee issue: NOTION_TOKEN is missing")
        return NOTION_UNAVAILABLE_MESSAGE

    last_error: Exception | None = None
    for attempt in range(1, 4):
        invoke_started = {"value": False}
        try:
            return asyncio.run(_ask_notion(prompt, invoke_started=invoke_started))
        except NotionStartupError as exc:
            last_error = exc
            logger.exception(
                "Notion ticket creation failed to start on attempt %d of 3",
                attempt,
            )
            if attempt < 3:
                time.sleep(RETRY_DELAY_SECONDS)
                continue
        except Exception as exc:
            last_error = exc
            logger.exception("Error creating employee issue: %s", exc)
            # The Notion agent may already have created the ticket.
            return TICKET_CREATE_FAILED_MESSAGE
    logger.error("Error creating employee issue: %s", last_error)
    return TICKET_CREATE_FAILED_MESSAGE


