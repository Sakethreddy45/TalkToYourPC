import operator
from enum import StrEnum
from typing import Annotated, Any, Protocol, TypedDict

from langgraph.graph import END, START, StateGraph
from pydantic import BaseModel, Field

from talktoyourpc.config import get_settings
from talktoyourpc.gate import ActionDeclined
from talktoyourpc.journal import NEEDS_YOU, Journal
from talktoyourpc.lifecycle import TaskLifecycle
from talktoyourpc.records import Origin, Task, TaskStatus
from talktoyourpc.runlog import RunLog


class AgentType(StrEnum):
    BROWSER = "browser"
    DESKTOP = "desktop"


class PlanStep(BaseModel):
    number: int = Field(description="Position in the plan, starting at 1.")
    agent: AgentType = Field(description="Which agent does this step.")
    instruction: str = Field(description="The outcome to reach, in one sentence.")
    done_when: str = Field(description="What is visible once the step is done.")


class ArtifactDraft(BaseModel):
    """Something a step found or made, kept only if the step passes its check."""

    name: str
    kind: str
    origin: Origin
    value: Any = None
    path: str | None = None


class StepResult(BaseModel):
    summary: str
    ok: bool = True
    declined: bool = False
    artifacts: list[ArtifactDraft] = []
    # What the page or window showed when the step ended, captured by code, not by the agent,
    # so the evaluator judges what is really there rather than what the agent says.
    evidence: str = ""


class Verdict(StrEnum):
    PASSED = "passed"
    FAILED = "failed"
    UNSURE = "unsure"


class Outcome(StrEnum):
    DONE = "done"
    FAILED = "failed"
    NEEDS_USER = "needs_user"


FINAL_STATUS = {
    Outcome.DONE: TaskStatus.IDLE,
    Outcome.FAILED: TaskStatus.FAILED,
    Outcome.NEEDS_USER: TaskStatus.WAITING_USER,
}


class Planner(Protocol):
    async def make_plan(
        self, task_id: int, request: str, failure: str | None, progress: list[str]
    ) -> list[PlanStep]: ...


class Worker(Protocol):
    async def run(self, task_id: int, step: PlanStep) -> StepResult: ...


class Evaluator(Protocol):
    async def check(self, task_id: int, step: PlanStep, result: StepResult) -> Verdict: ...


class TaskState(TypedDict):
    task_id: int
    request: str
    plan: list[PlanStep]
    step_index: int
    result: StepResult | None
    verdict: Verdict | None
    attempts: int
    replans: int
    failure: str | None
    new_instructions: bool
    outcome: Outcome | None
    history: Annotated[list[str], operator.add]
    # Every step that passed, across replans and follow-ups: what a saved procedure is made of.
    passed_steps: Annotated[list[PlanStep], operator.add]


class TaskGraph:
    def __init__(
        self,
        planner: Planner,
        workers: dict[AgentType, Worker],
        evaluator: Evaluator,
        lifecycle: TaskLifecycle,
        journal: Journal,
        run_log: RunLog | None = None,
        checkpointer=None,
        max_step_attempts: int | None = None,
        max_replans: int | None = None,
        recursion_limit: int | None = None,
    ):
        self.planner = planner
        self.workers = workers
        self.evaluator = evaluator
        self.lifecycle = lifecycle
        self.store = lifecycle.store
        self.journal = journal
        self.run_log = run_log
        if max_step_attempts is None:
            max_step_attempts = get_settings().max_step_attempts
        if max_replans is None:
            max_replans = get_settings().max_replans
        if recursion_limit is None:
            recursion_limit = get_settings().graph_recursion_limit
        self.max_step_attempts = max_step_attempts
        self.max_replans = max_replans
        self.recursion_limit = recursion_limit
        self.graph = self._build(checkpointer)

    async def run(self, task: Task, request: str | None = None) -> TaskState:
        """Run the task, or run it again on its own thread with a follow-up request.

        A second run on the same thread keeps the history of the first, because history is
        appended to, so the planner knows what was already done.
        """
        start = TaskState(
            task_id=task.id,
            request=request or task.request,
            plan=[],
            step_index=0,
            result=None,
            verdict=None,
            attempts=0,
            replans=0,
            failure=None,
            new_instructions=False,
            outcome=None,
            history=[],
            passed_steps=[],
        )
        return await self.graph.ainvoke(start, self._config(task))

    async def passed_steps(self, task: Task) -> list[PlanStep]:
        """The steps that passed, in order, from the task's saved state."""
        saved = await self.graph.aget_state(self._config(task))
        return list(saved.values.get("passed_steps", []))

    async def resume(self, task: Task) -> TaskState:
        """Carry on with a task the app was running when it stopped."""
        config = self._config(task)
        saved = await self.graph.aget_state(config)
        if not saved.values:
            return await self.run(task)
        if not saved.next:
            return saved.values

        self.journal.mark_interrupted(task.id)
        next_node = saved.next[0]
        status = TaskStatus.PLANNING if next_node == "plan" else TaskStatus.RUNNING
        self.lifecycle.move(task.id, status, reason="resumed after restart")
        if next_node == "work":
            # The worker was cut off mid-step. Instead of running it again blind, hand the
            # step to verify, which looks at what is there before anything is redone.
            cut_off = StepResult(summary="The app restarted during this step.", ok=False)
            await self.graph.aupdate_state(config, {"result": cut_off}, as_node="work")
        self._log("task_resumed", task.id, next=next_node)
        return await self.graph.ainvoke(None, config)

    # Nodes

    async def plan(self, state: TaskState) -> dict:
        task_id = state["task_id"]
        failure = state["failure"]
        self.lifecycle.move(task_id, TaskStatus.PLANNING, reason=failure or "planning")
        self.store.set_board_line(task_id, "replanning after a failure" if failure else "planning")

        steps = await self.planner.make_plan(task_id, state["request"], failure, state["history"])
        if not steps:
            return {"outcome": Outcome.FAILED, "history": ["the planner found no steps"]}
        self.lifecycle.move(task_id, TaskStatus.RUNNING, reason=f"{len(steps)} steps")
        return {
            "plan": steps,
            "step_index": 0,
            "attempts": 0,
            "failure": None,
            "new_instructions": False,
            "replans": state["replans"] + (1 if failure else 0),
            "history": [f"planned {len(steps)} steps"],
        }

    async def dispatch(self, state: TaskState) -> dict:
        task_id = state["task_id"]
        added = self.store.take_instructions(task_id)
        if added:
            # You said more while the task ran ("now filter under $50"). Plan again with it,
            # starting from where the task is, instead of finishing a plan that is now stale.
            request = state["request"] + "".join(f"\nThen: {line}" for line in added)
            notes = [f"you added: {line}" for line in added]
            return {"request": request, "new_instructions": True, "history": notes}

        step = state["plan"][state["step_index"]]
        board_line = f"step {step.number} of {len(state['plan'])}: {step.instruction}"
        self.store.set_board_line(task_id, board_line)
        self._log("step_started", task_id, step=step.number, agent=step.agent)
        return {"result": None, "verdict": None}

    async def work(self, state: TaskState) -> dict:
        step = state["plan"][state["step_index"]]
        worker = self.workers.get(step.agent)
        if worker is None:
            return {"result": StepResult(summary=f"No {step.agent} agent is set up.", ok=False)}
        try:
            result = await worker.run(state["task_id"], step)
        except ActionDeclined as error:
            result = StepResult(summary=str(error), ok=False, declined=True)
        except Exception as error:
            result = StepResult(summary=f"{type(error).__name__}: {error}", ok=False)
        return {"result": result}

    async def verify(self, state: TaskState) -> dict:
        task_id = state["task_id"]
        step = state["plan"][state["step_index"]]
        result = state["result"]
        unknown = self.journal.unknown_effects(task_id, step.number)
        history = []

        if any(entry.risk in NEEDS_YOU for entry in unknown):
            # An order or a send may have gone through. Retrying could do it twice.
            verdict = Verdict.UNSURE
            tools = ", ".join(entry.tool for entry in unknown if entry.risk in NEEDS_YOU)
            history.append(f"step {step.number}: not sure whether {tools} went through")
        elif result.ok or unknown:
            verdict = await self.evaluator.check(task_id, step, result)
        else:
            # The worker failed and nothing it touched is in doubt: no judge needed.
            verdict = Verdict.FAILED
        self._log("step_checked", task_id, step=step.number, verdict=verdict)

        # Unsure leaves the actions unsettled: you decide whether they count.
        if verdict != Verdict.UNSURE:
            self.journal.settle_step(task_id, step.number, verdict == Verdict.PASSED)
        if verdict == Verdict.PASSED:
            self._keep_artifacts(task_id, step, result)
        return {"verdict": verdict, "history": history}

    async def decide(self, state: TaskState) -> dict:
        step = state["plan"][state["step_index"]]
        note = f"step {step.number} {state['verdict']}: {state['result'].summary}"

        if state["result"].declined:
            # You said no. Trying again or finding another way round would ignore you.
            return {"outcome": Outcome.NEEDS_USER, "history": [note]}

        if state["verdict"] == Verdict.PASSED:
            passed = {"history": [note], "passed_steps": [step]}
            if state["step_index"] + 1 == len(state["plan"]):
                return {"outcome": Outcome.DONE, **passed}
            return {"step_index": state["step_index"] + 1, "attempts": 0, **passed}

        if state["verdict"] == Verdict.UNSURE:
            return {"outcome": Outcome.NEEDS_USER, "history": [note]}

        attempts = state["attempts"] + 1
        if attempts < self.max_step_attempts:
            return {"attempts": attempts, "history": [note]}
        if state["replans"] < self.max_replans:
            failure = f"Step {step.number} ({step.instruction}) failed: {state['result'].summary}"
            return {"attempts": attempts, "failure": failure, "history": [note]}
        return {"outcome": Outcome.FAILED, "history": [note]}

    async def finish(self, state: TaskState) -> dict:
        outcome = state["outcome"]
        last = state["history"][-1] if state["history"] else ""
        self.store.set_board_line(state["task_id"], f"{outcome}: {last}")
        self.lifecycle.move(state["task_id"], FINAL_STATUS[outcome], reason=outcome)
        return {}

    # Routing

    def after_plan(self, state: TaskState) -> str:
        return "finish" if state["outcome"] else "dispatch"

    def after_dispatch(self, state: TaskState) -> str:
        return "plan" if state["new_instructions"] else "work"

    def after_decide(self, state: TaskState) -> str:
        if state["outcome"]:
            return "finish"
        if state["failure"]:
            return "plan"
        return "dispatch"

    def _build(self, checkpointer):
        builder = StateGraph(TaskState)
        builder.add_node("plan", self.plan)
        builder.add_node("dispatch", self.dispatch)
        builder.add_node("work", self.work)
        builder.add_node("verify", self.verify)
        builder.add_node("decide", self.decide)
        builder.add_node("finish", self.finish)

        builder.add_edge(START, "plan")
        builder.add_conditional_edges("plan", self.after_plan, ["dispatch", "finish"])
        builder.add_conditional_edges("dispatch", self.after_dispatch, ["plan", "work"])
        builder.add_edge("work", "verify")
        builder.add_edge("verify", "decide")
        builder.add_conditional_edges("decide", self.after_decide, ["dispatch", "plan", "finish"])
        builder.add_edge("finish", END)
        return builder.compile(checkpointer=checkpointer)

    def _config(self, task: Task) -> dict:
        return {
            "configurable": {"thread_id": task.thread_id},
            "recursion_limit": self.recursion_limit,
        }

    def _keep_artifacts(self, task_id: int, step: PlanStep, result: StepResult):
        for draft in result.artifacts:
            artifact = self.store.save_artifact(
                task_id,
                draft.name,
                draft.kind,
                step.number,
                draft.origin,
                value=draft.value,
                path=draft.path,
            )
            self._log("artifact_saved", task_id, name=artifact.name, version=artifact.version)

    def _log(self, event: str, task_id: int, **data):
        if self.run_log:
            self.run_log.write(event, f"T{task_id}", **data)
