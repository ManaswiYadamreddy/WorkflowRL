# WorkflowRL workspace: the MCP server, task generator, oracle, grader and harness (CPU only, no training deps).
#   docker build -t workflowrl .
#   docker run --rm workflowrl                                    # run the test suite
#   docker run --rm -i workflowrl uv run python -m workflowrl.tools.server --seed 1   # MCP server over stdio
FROM ghcr.io/astral-sh/uv:python3.12-bookworm-slim
WORKDIR /app
COPY pyproject.toml uv.lock README.md ./
RUN uv sync --locked --no-install-project
COPY src ./src
COPY tests ./tests
RUN uv sync --locked
CMD ["uv", "run", "pytest", "-q"]
