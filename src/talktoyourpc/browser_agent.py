import re

from langchain_core.tools import BaseTool

from talktoyourpc import prompts
from talktoyourpc.records import Origin, TargetKind
from talktoyourpc.resources import BROWSER_CONTROL
from talktoyourpc.task_agent import TaskAgent, call_tool
from talktoyourpc.task_graph import PlanStep

_PAGE_URL = re.compile(r"Page URL:\s*(\S+)")


class BrowserAgent(TaskAgent):
    name = "browser agent"
    instructions = prompts.BROWSER_AGENT
    needs = [BROWSER_CONTROL]
    origin = Origin.PAGE

    async def tools(self, step: PlanStep) -> list[BaseTool]:
        return await self.launcher.tools_for("browser")

    def context(self, task_id: int) -> str:
        tab = self._tab(task_id)
        if tab is None:
            return (
                'Your tab: none yet. Open one with browser_tabs action "new" (with the url if '
                "you know it), so the user's tabs and other tasks' tabs are left alone."
            )
        return (
            f"Your tab: {tab.label}, last on {tab.title}. "
            "In browser_tabs list, select the tab showing that page before acting."
        )

    async def wrap_up(self, task_id: int, step: PlanStep, tools: list[BaseTool]) -> str:
        snapshot = await call_tool(tools, "browser_snapshot", {})
        found = _PAGE_URL.search(snapshot)
        if found:
            self._remember_tab(task_id, found[1])
        return snapshot

    def _tab(self, task_id: int):
        owned = self.store.targets_owned_by(task_id)
        return next((target for target in owned if target.kind == TargetKind.TAB), None)

    def _remember_tab(self, task_id: int, url: str):
        handle = f"T{task_id}"
        tab = self.store.find_target(TargetKind.TAB, handle)
        if tab is None:
            tab = self.store.add_target(TargetKind.TAB, handle, "browser", url)
            self.store.set_target_owner(tab.id, task_id)
        else:
            self.store.set_target_title(tab.id, url)
