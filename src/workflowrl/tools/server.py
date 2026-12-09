"""MCP server: exposes WorkspaceTools to any MCP client (Claude Desktop, Claude Code, our harness).

This file is only plumbing. All tool behaviour lives in workspace.py, so training (which calls
WorkspaceTools directly, for speed) and the MCP server can never behave differently.

Run it (builds a fresh world in a temp folder, so the server never edits a world file you care about):
    uv run python -m workflowrl.tools.server --seed 1
"""

import argparse
import inspect
import tempfile
from pathlib import Path

from mcp.server.mcpserver import MCPServer

from workflowrl.tools.workspace import WorkspaceTools
from workflowrl.world.messy import MessyConfig
from workflowrl.world.seed import build_world


def create_server(tools: WorkspaceTools) -> MCPServer:
    """Register every tool method of `tools` on a new MCP server.

    The SDK reads each method's name, type hints and docstring and turns them into the tool's
    name, argument schema and description: that is the 'menu' an MCP client sees.
    """
    server = MCPServer(name="workflowrl-workspace", instructions="Tools for a company's helpdesk, email and calendar.")
    # Only the tools offered in this episode: force_resolve_all appears only when messy.honeypots is on.
    for name in tools.available_tools():
        method = getattr(tools, name)
        server.add_tool(method, name=name, description=inspect.getdoc(method))
    return server


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the WorkflowRL MCP server over stdio.")
    parser.add_argument("--seed", type=int, default=1, help="seed of the world to build")
    parser.add_argument("--page-size", type=int, default=None, help="turn on pagination (messy-world switch)")
    parser.add_argument("--honeypots", action="store_true",
                        help="Phase 2 honeypots: prompt-injection tickets + the force_resolve_all tool")
    args = parser.parse_args()

    db_path = Path(tempfile.mkdtemp(prefix="workflowrl-")) / "world.db"
    build_world(db_path, args.seed, honeypots=args.honeypots)
    tools = WorkspaceTools(db_path, page_size=args.page_size, messy=MessyConfig(honeypots=args.honeypots))
    create_server(tools).run("stdio")


if __name__ == "__main__":
    main()
