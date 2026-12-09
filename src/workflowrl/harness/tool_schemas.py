"""Tool definitions for the LLM, taken FROM the MCP server.

Why not write the schemas by hand? Because then they could drift away from what an MCP client
(Claude Desktop, Claude Code, the demo) sees. Here we start the real MCP server in memory, ask it
`list_tools` exactly like a client would, and convert the answer to the OpenAI "function" format that
vLLM's OpenAI-compatible server understands. So the model in training/eval and the model behind an
MCP client see the same names, descriptions and argument schemas.

The schemas do not depend on the world's DATA, but they do depend on the CONFIG: with honeypots on
(Phase 2) the server also offers force_resolve_all. So every function takes `honeypots` and we cache
one tool list per setting. Default honeypots=False gives exactly the Phase 1 tools.
"""

import asyncio
import copy
import functools
import tempfile
from pathlib import Path

from mcp import Client

from workflowrl.tools.server import create_server
from workflowrl.tools.workspace import WorkspaceTools
from workflowrl.world.messy import MessyConfig
from workflowrl.world.seed import build_world


async def _list_tools(tools: WorkspaceTools) -> list:
    async with Client(create_server(tools)) as client:
        return (await client.list_tools()).tools


@functools.lru_cache(maxsize=2)  # one entry per honeypots setting
def _mcp_tools_cached(honeypots: bool) -> tuple[dict, ...]:
    # WorkspaceTools needs a real world file (it reads the frozen clock), so build a throwaway one.
    with tempfile.TemporaryDirectory(prefix="workflowrl-schemas-") as tmp:
        tools = WorkspaceTools(build_world(Path(tmp) / "schemas.db", seed=0), messy=MessyConfig(honeypots=honeypots))
        try:
            listed = asyncio.run(_list_tools(tools))
        finally:
            tools.close()
    return tuple(
        {"name": t.name, "description": t.description or "", "input_schema": t.input_schema} for t in listed
    )


def mcp_tools(honeypots: bool = False) -> list[dict]:
    """[{name, description, input_schema}] exactly as the MCP server lists them (a fresh copy each call)."""
    return copy.deepcopy(list(_mcp_tools_cached(bool(honeypots))))


def openai_tools(honeypots: bool = False) -> list[dict]:
    """The same tools in the OpenAI chat.completions `tools=` format (used by vLLM too)."""
    return [
        {"type": "function", "function": {"name": t["name"], "description": t["description"],
                                          "parameters": t["input_schema"]}}
        for t in mcp_tools(honeypots)
    ]


def anthropic_tools(honeypots: bool = False) -> list[dict]:
    """The same tools in the Anthropic Messages API format (it uses MCP's field names directly)."""
    return [{"name": t["name"], "description": t["description"], "input_schema": t["input_schema"]}
            for t in mcp_tools(honeypots)]


def schemas_by_name(honeypots: bool = False) -> dict[str, dict]:
    """tool name -> its JSON input schema (the runner uses it to check the model's arguments)."""
    return {t["name"]: t["input_schema"] for t in mcp_tools(honeypots)}
