import asyncio
import sys

from talktoyourpc.mcp_catalog import ServerCatalog
from talktoyourpc.mcp_launcher import McpLauncher


async def check(agents: list[str]):
    catalog = ServerCatalog.load()
    async with McpLauncher(catalog) as launcher:
        for agent in agents or list(catalog.agents):
            print(f"\n{agent}")
            for name in catalog.agents[agent]:
                try:
                    tools = await launcher.server_tools(agent, name)
                except Exception as error:
                    print(f"  {name}: could not start ({type(error).__name__}: {error})")
                    continue
                print(f"  {name}: {', '.join(tool.name for tool in tools)}")


if __name__ == "__main__":
    asyncio.run(check(sys.argv[1:]))
