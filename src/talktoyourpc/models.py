from langchain_openai import ChatOpenAI

from talktoyourpc.config import AgentModel, get_settings


def _chat_model(agent: AgentModel, reasoning_effort: str | None = None) -> ChatOpenAI:
    settings = get_settings()
    effort = reasoning_effort or agent.reasoning_effort
    return ChatOpenAI(
        model=agent.name,
        tags=[f"agent:{agent.role}"],
        reasoning={"effort": effort} if effort else None,
        use_responses_api=True,
        base_url=settings.openai_base_url,
        timeout=settings.model_timeout,
        max_retries=settings.model_max_retries,
    )


def coordinator_model() -> ChatOpenAI:
    return _chat_model(get_settings().coordinator)


def planner_model(replanning: bool = False) -> ChatOpenAI:
    """A replan comes after something failed, so it may think harder than a first plan."""
    settings = get_settings()
    effort = settings.replan_reasoning_effort if replanning else None
    return _chat_model(settings.planner, effort)


def task_agent_model() -> ChatOpenAI:
    return _chat_model(get_settings().task_agent)


def evaluator_model() -> ChatOpenAI:
    return _chat_model(get_settings().evaluator)


def research_model() -> ChatOpenAI:
    return _chat_model(get_settings().research)
