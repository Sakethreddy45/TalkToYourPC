import re

from langchain_core.tools import BaseTool

from talktoyourpc import prompts
from talktoyourpc.records import Origin, TargetKind
from talktoyourpc.resources import DESKTOP
from talktoyourpc.task_agent import TaskAgent, call_tool
from talktoyourpc.task_graph import PlanStep

_OFFICE = re.compile(r"\b(word|excel|docx?|xlsx?|document|spreadsheet|workbook)\b", re.IGNORECASE)


class DesktopAgent(TaskAgent):
    name = "desktop agent"
    instructions = prompts.DESKTOP_AGENT
    needs = [DESKTOP]
    origin = Origin.APP

    async def tools(self, step: PlanStep) -> list[BaseTool]:
        about_office = bool(_OFFICE.search(f"{step.instruction} {step.done_when}"))
        return await self.launcher.tools_for("desktop", on_demand=about_office)

    def context(self, task_id: int) -> str:
        windows = [t for t in self.store.targets_owned_by(task_id) if t.kind == TargetKind.WINDOW]
        if not windows:
            return "Your windows: none yet."
        listed = "; ".join(f"{w.label} is window {w.handle} ({w.title or w.app})" for w in windows)
        return f"Your windows: {listed}."

    async def wrap_up(self, task_id: int, step: PlanStep, tools: list[BaseTool]) -> str:
        last = self._remember_windows(task_id, step)
        if last is None:
            return await call_tool(tools, "list_windows", {})
        return await call_tool(tools, "ui_tree", {"window": int(last), "max_depth": 6})

    def _remember_windows(self, task_id: int, step: PlanStep) -> str | None:
        """Make every window the step opened or used one of the task's targets."""
        last = None
        for entry in self.store.step_actions(task_id, step.number):
            handle, title = None, ""
            if entry.tool == "launch_app" and entry.result and " | " in entry.result:
                handle, title = entry.result.split(" | ", 1)
            elif "window" in entry.args:
                handle = str(entry.args["window"])
            if handle is None or not handle.isdigit():
                continue
            last = handle
            window = self.store.find_target(TargetKind.WINDOW, handle)
            if window is None:
                window = self.store.add_target(TargetKind.WINDOW, handle, "app", title)
            if window.owner_task is None:
                self.store.set_target_owner(window.id, task_id)
        return last
