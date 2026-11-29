from contextlib import AsyncExitStack
from pathlib import Path

from langchain_core.tools import BaseTool
from langchain_mcp_adapters.sessions import create_session
from langchain_mcp_adapters.tools import load_mcp_tools

from talktoyourpc.config import get_settings
from talktoyourpc.mcp_catalog import ServerCatalog
from talktoyourpc.runlog import RunLog


class McpLauncher:
    def __init__(
        self,
        catalog: ServerCatalog,
        run_log: RunLog | None = None,
        allowed_folders: list[Path] | None = None,
    ):
        self.catalog = catalog
        self.run_log = run_log
        if allowed_folders is None:
            allowed_folders = get_settings().allowed_folders
        self.allowed_folders = allowed_folders
        self._stack = AsyncExitStack()
        self._tools: dict[tuple[str, str], list[BaseTool]] = {}

    async def __aenter__(self) -> "McpLauncher":
        return self

    async def __aexit__(self, *exc_info):
        await self.close()

    async def tools_for(self, agent: str, on_demand: bool = False) -> list[BaseTool]:
        """The agent's tools. Servers marked on_demand are left out unless asked for."""
        if agent not in self.catalog.agents:
            raise ValueError(f"No agent called {agent} in the MCP catalog.")
        tools = []
        for name in self.catalog.agents[agent]:
            if self.catalog.servers[name].on_demand and not on_demand:
                continue
            tools += await self.server_tools(agent, name)
        return tools

    async def close(self):
        await self._stack.aclose()
        self._tools.clear()

    async def server_tools(self, agent: str, name: str) -> list[BaseTool]:
        """One server's tools for one agent, starting that agent's instance if needed."""
        key = (agent, name)
        if key not in self._tools:
            spec = self.catalog.servers[name]
            session = await self._stack.enter_async_context(
                create_session(spec.connection(self.allowed_folders))
            )
            await session.initialize()
            # handle_tool_errors=False: a tool that answers with an error raises ToolException,
            # which the gate turns into a failed action in the journal.
            tools = await load_mcp_tools(session, handle_tool_errors=False)
            if spec.include is not None:
                missing = set(spec.include) - {tool.name for tool in tools}
                tools = [tool for tool in tools if tool.name in spec.include]
                if missing and self.run_log:
                    self.run_log.write("mcp_tools_missing", server=name, tools=sorted(missing))
            self._tools[key] = tools
            if self.run_log:
                self.run_log.write("mcp_server_started", agent=agent, server=name, tools=len(tools))
        return self._tools[key]
