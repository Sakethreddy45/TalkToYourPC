from contextlib import asynccontextmanager
from dataclasses import dataclass
from uuid import uuid4

from talktoyourpc.approvals import Approvals
from talktoyourpc.browser_agent import BrowserAgent
from talktoyourpc.checkpoints import open_checkpoints
from talktoyourpc.config import get_settings
from talktoyourpc.coordinator import Coordinator
from talktoyourpc.desktop_agent import DesktopAgent
from talktoyourpc.evaluator import Evaluator
from talktoyourpc.facts import FactBook
from talktoyourpc.gate import Gate
from talktoyourpc.journal import Journal
from talktoyourpc.lifecycle import TaskLifecycle
from talktoyourpc.mcp_catalog import ServerCatalog
from talktoyourpc.mcp_launcher import McpLauncher
from talktoyourpc.planner import Planner
from talktoyourpc.policy import Policy
from talktoyourpc.procedures import ProcedureBook
from talktoyourpc.research import Research
from talktoyourpc.resources import ResourceManager
from talktoyourpc.runlog import RunLog
from talktoyourpc.store import Store
from talktoyourpc.task_graph import AgentType, TaskGraph
from talktoyourpc.task_runner import TaskRunner


@dataclass
class Brain:
    coordinator: Coordinator
    runner: TaskRunner
    store: Store
    run_log: RunLog


@asynccontextmanager
async def open_brain(session: str | None = None):
    session = session or uuid4().hex[:8]
    run_log = RunLog(session)
    store = Store(get_settings().state_db)
    lifecycle = TaskLifecycle(store, run_log)
    journal = Journal(store, run_log)
    approvals = Approvals(lifecycle)
    gate = Gate(Policy.load(), journal, approvals)
    resources = ResourceManager(store, run_log)
    facts = FactBook()
    procedures = ProcedureBook()
    try:
        async with (
            McpLauncher(ServerCatalog.load(), run_log) as launcher,
            open_checkpoints() as checkpoints,
        ):
            hands = (launcher, gate, resources, lifecycle, run_log)
            workers = {
                AgentType.BROWSER: BrowserAgent(*hands),
                AgentType.DESKTOP: DesktopAgent(*hands),
            }
            task_graph = TaskGraph(
                Planner(run_log, store=store, procedures=procedures),
                workers,
                Evaluator(store, run_log),
                lifecycle,
                journal,
                run_log,
                checkpointer=checkpoints,
            )
            runner = TaskRunner(task_graph, lifecycle, session, run_log, procedures)
            coordinator = Coordinator(
                runner,
                approvals,
                system_tools=await launcher.tools_for("coordinator"),
                research=Research(launcher, run_log),
                facts=facts,
                procedures=procedures,
                run_log=run_log,
            )
            runner.recover()
            try:
                yield Brain(coordinator, runner, store, run_log)
            finally:
                await runner.stop_all()
    finally:
        store.close()
