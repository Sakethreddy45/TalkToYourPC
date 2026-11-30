from typing import Annotated, TypedDict

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AnyMessage, HumanMessage, SystemMessage
from langchain_core.tools import BaseTool
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages
from langgraph.prebuilt import ToolNode, tools_condition

from talktoyourpc import prompts
from talktoyourpc.config import get_settings
from talktoyourpc.mcp_launcher import McpLauncher
from talktoyourpc.models import research_model
from talktoyourpc.runlog import ModelCallLogger, RunLog

WEB_SEARCH = {"type": "web_search"}


class ResearchState(TypedDict):
    messages: Annotated[list[AnyMessage], add_messages]


class Research:
    def __init__(
        self,
        launcher: McpLauncher | None = None,
        run_log: RunLog | None = None,
        model: BaseChatModel | None = None,
        recursion_limit: int | None = None,
    ):
        self.launcher = launcher
        self.run_log = run_log
        self.model = model
        if recursion_limit is None:
            recursion_limit = get_settings().research_recursion_limit
        self.recursion_limit = recursion_limit

    async def ask(self, question: str) -> str:
        file_tools = await self.launcher.tools_for("research") if self.launcher else []
        graph = self._build(file_tools)
        start = {"messages": [SystemMessage(prompts.RESEARCH), HumanMessage(question)]}
        callbacks = [ModelCallLogger(self.run_log, "research")] if self.run_log else []
        config = {"recursion_limit": self.recursion_limit, "callbacks": callbacks}
        answer = (await graph.ainvoke(start, config))["messages"][-1]
        sources = _sources(answer.content)
        if not sources:
            return answer.text
        listed = "\n".join(f"- {title}: {url}" for url, title in sources.items())
        return f"{answer.text}\n\nSources:\n{listed}"

    def _build(self, file_tools: list[BaseTool]):
        model = (self.model or research_model()).bind_tools([WEB_SEARCH, *file_tools])

        async def think(state: ResearchState) -> dict:
            return {"messages": [await model.ainvoke(state["messages"])]}

        builder = StateGraph(ResearchState)
        builder.add_node("think", think)
        builder.add_edge(START, "think")
        if file_tools:
            # Web search runs on OpenAI's side; only the file tools come back here to run.
            builder.add_node("tools", ToolNode(file_tools))
            builder.add_conditional_edges("think", tools_condition, ["tools", END])
            builder.add_edge("tools", "think")
        else:
            builder.add_edge("think", END)
        return builder.compile()


def _sources(content) -> dict[str, str]:
    """Every cited url in a reply, with its title. Citations sit inside the content blocks."""
    found: dict[str, str] = {}

    def walk(value):
        if isinstance(value, dict):
            if isinstance(value.get("url"), str) and value["url"].startswith("http"):
                found.setdefault(value["url"], value.get("title") or value["url"])
            for item in value.values():
                walk(item)
        elif isinstance(value, list):
            for item in value:
                walk(item)

    walk(content)
    return found
