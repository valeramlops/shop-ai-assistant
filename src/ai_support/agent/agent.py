"""Pydantic AI agent core with OpenAI-compatible provider, HTTP 503/429 retry, and usage metrics."""

import asyncio
import time
from collections.abc import Awaitable, Callable, Mapping, Sequence
from dataclasses import dataclass, field
from datetime import date
from decimal import ROUND_HALF_UP, Decimal

import asyncpg
import httpx2
from openai import APIError, AsyncOpenAI
from pydantic import BaseModel, ConfigDict, Field
from pydantic_ai import Agent, UsageLimits
from pydantic_ai.capabilities import ProcessHistory
from pydantic_ai.exceptions import ModelHTTPError, UnexpectedModelBehavior, UsageLimitExceeded
from pydantic_ai.messages import ModelMessage, ModelRequest, ToolReturnPart, UserPromptPart
from pydantic_ai.models import Model
from pydantic_ai.models.openai import OpenAIChatModel
from pydantic_ai.providers.openai import OpenAIProvider
from pydantic_ai.usage import RunUsage
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from ai_support.agent.prompts import SYSTEM_PROMPT
from ai_support.agent.tools import ToolCallTrace, register_store_tools
from ai_support.config import Settings, get_settings
from ai_support.services.embeddings import EmbeddingProvider

RETRYABLE_HTTP_STATUS_CODES: frozenset[int] = frozenset({429, 503})
DEFAULT_MAX_HISTORY_MESSAGES = 24
_ONE_MILLION = Decimal("1000000")
_COST_QUANT = Decimal("0.000001")

# Approximate (input_usd_per_1M, output_usd_per_1M) estimates for cost tracking.
# Free-tier Google AI Studio and local Ollama models default to $0.00; paid aggregator models
# carry explicit estimates so Stage 4 eval reports can compare price/quality cleanly.
MODEL_PRICING_USD_PER_1M: dict[str, tuple[Decimal, Decimal]] = {
    "gemma-4-26b-a4b-it": (Decimal("0.00"), Decimal("0.00")),
    "gemma-4-31b-it": (Decimal("0.00"), Decimal("0.00")),
    "google/gemma-4-26b-a4b-it": (Decimal("0.15"), Decimal("0.45")),
    "google/gemma-4-31b-it": (Decimal("0.30"), Decimal("0.90")),
    "qwen3.5:9b": (Decimal("0.00"), Decimal("0.00")),
}


class RetryAsyncTransport(httpx2.AsyncBaseTransport):
    """httpx2 async transport retrying HTTP 503/429 responses with configurable delay."""

    def __init__(
        self,
        wrapped: httpx2.AsyncBaseTransport,
        *,
        max_retries: int = 4,
        retry_delay_seconds: float = 2.5,
        sleep_fn: Callable[[float], Awaitable[None]] = asyncio.sleep,
    ) -> None:
        if max_retries < 0:
            raise ValueError("max_retries cannot be negative")
        if retry_delay_seconds < 0:
            raise ValueError("retry_delay_seconds cannot be negative")
        self._wrapped = wrapped
        self.max_retries = max_retries
        self.retry_delay_seconds = retry_delay_seconds
        self._sleep = sleep_fn
        self.retry_count = 0
        self.retry_statuses: list[int] = []

    def _compute_delay(self, response: httpx2.Response) -> float:
        raw_retry_after = response.headers.get("retry-after")
        if raw_retry_after is not None:
            try:
                parsed = float(raw_retry_after.strip())
                if parsed >= 0:
                    cap = max(self.retry_delay_seconds * 4.0, 30.0)
                    return min(parsed, cap)
            except ValueError:
                pass
        return self.retry_delay_seconds

    async def handle_async_request(self, request: httpx2.Request) -> httpx2.Response:
        attempt = 0
        while True:
            response = await self._wrapped.handle_async_request(request)
            if (
                response.status_code not in RETRYABLE_HTTP_STATUS_CODES
                or attempt >= self.max_retries
            ):
                return response
            delay = self._compute_delay(response)
            self.retry_statuses.append(response.status_code)
            await response.aclose()
            attempt += 1
            self.retry_count += 1
            await self._sleep(delay)

    async def aclose(self) -> None:
        await self._wrapped.aclose()


class AgentRunMetrics(BaseModel):
    """Token usage, latency, retries, and estimated USD cost captured from Pydantic AI."""

    model_config = ConfigDict(extra="forbid")

    model_name: str
    requests: int = Field(default=0, ge=0)
    tool_calls: int = Field(default=0, ge=0)
    input_tokens: int = Field(default=0, ge=0)
    output_tokens: int = Field(default=0, ge=0)
    total_tokens: int = Field(default=0, ge=0)
    elapsed_ms: float = Field(default=0.0, ge=0.0)
    estimated_cost_usd: Decimal = Decimal("0.000000")
    http_retries: int = Field(default=0, ge=0)


@dataclass
class AgentDeps:
    """Runtime dependencies injected into Pydantic AI RunContext[AgentDeps]."""

    session_factory: async_sessionmaker[AsyncSession] | None = None
    embedder: EmbeddingProvider | None = None
    settings: Settings = field(default_factory=get_settings)
    today: date | None = None
    tool_traces: list[ToolCallTrace] = field(default_factory=list)


def estimate_cost_usd(
    model_name: str,
    *,
    input_tokens: int,
    output_tokens: int,
    pricing_table: Mapping[str, tuple[Decimal, Decimal]] = MODEL_PRICING_USD_PER_1M,
) -> Decimal:
    """Compute estimated USD cost in Decimal from token counts and per-1M pricing."""
    if input_tokens < 0 or output_tokens < 0:
        raise ValueError("Token counts cannot be negative")
    rates = pricing_table.get(model_name)
    if rates is None:
        return Decimal("0.000000")
    in_rate, out_rate = rates
    raw_cost = (
        (Decimal(input_tokens) * in_rate) + (Decimal(output_tokens) * out_rate)
    ) / _ONE_MILLION
    return raw_cost.quantize(_COST_QUANT, rounding=ROUND_HALF_UP)


def compute_run_metrics(
    usage: RunUsage,
    *,
    elapsed_ms: float,
    model_name: str,
    http_retries: int = 0,
    pricing_table: Mapping[str, tuple[Decimal, Decimal]] = MODEL_PRICING_USD_PER_1M,
) -> AgentRunMetrics:
    """Build AgentRunMetrics directly from Pydantic AI result.usage()."""
    input_tokens = int(usage.input_tokens or 0)
    output_tokens = int(usage.output_tokens or 0)
    return AgentRunMetrics(
        model_name=model_name,
        requests=int(usage.requests or 0),
        tool_calls=int(usage.tool_calls or 0),
        input_tokens=input_tokens,
        output_tokens=output_tokens,
        total_tokens=input_tokens + output_tokens,
        elapsed_ms=round(max(elapsed_ms, 0.0), 1),
        estimated_cost_usd=estimate_cost_usd(
            model_name,
            input_tokens=input_tokens,
            output_tokens=output_tokens,
            pricing_table=pricing_table,
        ),
        http_retries=max(http_retries, 0),
    )


def create_llm_http_client(
    settings: Settings,
    *,
    transport: httpx2.AsyncBaseTransport | None = None,
    sleep_fn: Callable[[float], Awaitable[None]] = asyncio.sleep,
) -> tuple[httpx2.AsyncClient, RetryAsyncTransport]:
    """Build an httpx2.AsyncClient wrapped with RetryAsyncTransport for HTTP 503/429."""
    base_transport = transport or httpx2.AsyncHTTPTransport()
    retry_transport = RetryAsyncTransport(
        base_transport,
        max_retries=settings.llm_max_retries,
        retry_delay_seconds=settings.llm_retry_delay_seconds,
        sleep_fn=sleep_fn,
    )
    client = httpx2.AsyncClient(
        transport=retry_transport,
        timeout=httpx2.Timeout(settings.llm_timeout_seconds),
    )
    return client, retry_transport


def create_openai_model(
    settings: Settings,
    *,
    http_client: httpx2.AsyncClient | None = None,
) -> OpenAIChatModel:
    """Build an OpenAI-compatible Pydantic AI model configured from Settings (.env)."""
    # Disable SDK internal retries so RetryAsyncTransport owns the exact 503/429 policy.
    openai_client = AsyncOpenAI(
        api_key=settings.llm_api_key or "ollama",
        base_url=settings.llm_base_url,
        http_client=http_client,
        timeout=settings.llm_timeout_seconds,
        max_retries=0,
    )
    provider = OpenAIProvider(openai_client=openai_client)
    return OpenAIChatModel(settings.llm_model, provider=provider)


def build_usage_limits(settings: Settings) -> UsageLimits:
    """Build Pydantic AI UsageLimits capping tool calls per turn from Settings."""
    return UsageLimits(tool_calls_limit=settings.agent_max_tool_calls)


@dataclass(frozen=True)
class AgentTurnResult:
    """Complete outcome of a single multi-turn agent exchange."""

    answer: str
    message_history: list[ModelMessage]
    tool_traces: list[ToolCallTrace]
    metrics: AgentRunMetrics
    error: str | None = None


def _is_user_turn_start(message: ModelMessage) -> bool:
    if not isinstance(message, ModelRequest):
        return False
    has_user_prompt = any(isinstance(part, UserPromptPart) for part in message.parts)
    has_tool_return = any(isinstance(part, ToolReturnPart) for part in message.parts)
    return has_user_prompt and not has_tool_return


def trim_message_history(
    messages: Sequence[ModelMessage],
    *,
    max_messages: int = DEFAULT_MAX_HISTORY_MESSAGES,
) -> list[ModelMessage]:
    """Keep the most recent messages without ever splitting a tool-call/tool-return pair."""
    if max_messages <= 0:
        raise ValueError("max_messages must be positive")
    msg_list = list(messages)
    if len(msg_list) <= max_messages:
        return msg_list

    start_idx = len(msg_list) - max_messages
    for idx in range(start_idx, len(msg_list)):
        if _is_user_turn_start(msg_list[idx]):
            return msg_list[idx:]

    # Current turn itself spans more than max_messages (e.g. multiple tool calls):
    # walk back to keep the opening user prompt of the active turn intact.
    for idx in range(start_idx - 1, -1, -1):
        if _is_user_turn_start(msg_list[idx]):
            return msg_list[idx:]

    return msg_list[start_idx:]


def make_history_processor(
    max_messages: int = DEFAULT_MAX_HISTORY_MESSAGES,
) -> Callable[[list[ModelMessage]], list[ModelMessage]]:
    """Build a Pydantic AI ProcessHistory callback capping history on clean user boundaries."""
    if max_messages <= 0:
        raise ValueError("max_messages must be positive")

    def _processor(messages: list[ModelMessage]) -> list[ModelMessage]:
        return trim_message_history(messages, max_messages=max_messages)

    return _processor


def create_support_agent(
    settings: Settings | None = None,
    *,
    model: Model | None = None,
    http_client: httpx2.AsyncClient | None = None,
    instructions: str | None = None,
    register_tools: bool = True,
    max_history_messages: int = DEFAULT_MAX_HISTORY_MESSAGES,
    retries: int = 2,
) -> Agent[AgentDeps, str]:
    """Create the Pydantic AI consultation agent backed by the configured LLM provider."""
    resolved = settings or get_settings()
    resolved_model: Model = (
        model if model is not None else create_openai_model(resolved, http_client=http_client)
    )
    agent: Agent[AgentDeps, str] = Agent(
        resolved_model,
        deps_type=AgentDeps,
        output_type=str,
        instructions=instructions if instructions is not None else SYSTEM_PROMPT,
        retries=retries,
        capabilities=[ProcessHistory(make_history_processor(max_history_messages))],
        name="technovector-support-agent",
    )
    if register_tools:
        register_store_tools(agent)
    return agent


def _format_user_facing_error(exc: Exception) -> tuple[str, str]:
    """Map runtime/DB/API exceptions to clean Russian user messages without leaking tracebacks."""
    if isinstance(exc, UsageLimitExceeded):
        return (
            "Запрос оказался слишком сложным и превысил лимит обращений к каталогу. "
            "Пожалуйста, уточните вопрос или разбейте его на 2 коротких шага.",
            f"usage_limit_exceeded: {exc}",
        )
    if isinstance(exc, httpx2.TimeoutException):
        return (
            "Сервис ИИ не успел ответить вовремя (таймаут). "
            "Пожалуйста, повторите запрос через несколько секунд.",
            f"llm_timeout: {type(exc).__name__}",
        )
    if isinstance(exc, TimeoutError):
        return (
            "База данных каталога временно не отвечает (таймаут). "
            "Пожалуйста, повторите запрос через несколько секунд.",
            f"db_timeout: {type(exc).__name__}",
        )
    if isinstance(exc, (SQLAlchemyError, asyncpg.PostgresError)):
        return (
            "Не удалось получить данные из базы каталога. "
            "Пожалуйста, повторите запрос через несколько секунд.",
            f"db_error: {type(exc).__name__}",
        )
    if isinstance(exc, (ModelHTTPError, APIError, httpx2.HTTPError)):
        return (
            "Сервис ИИ временно недоступен или перегружен после нескольких попыток. "
            "Пожалуйста, повторите запрос чуть позже.",
            f"llm_api_error: {type(exc).__name__}",
        )
    if isinstance(exc, UnexpectedModelBehavior):
        return (
            "Не удалось корректно обработать запрос автоматически. "
            "Попробуйте переформулировать его чуть конкретнее (укажите категорию или SKU).",
            f"model_retry_exhausted: {type(exc).__name__}",
        )
    return (
        "Произошла непредвиденная ошибка при обработке запроса. "
        "Пожалуйста, попробуйте повторить его ещё раз.",
        f"unexpected_error: {type(exc).__name__}",
    )


async def run_agent_turn(
    agent: Agent[AgentDeps, str],
    user_prompt: str,
    *,
    deps: AgentDeps,
    message_history: Sequence[ModelMessage] | None = None,
    usage_limits: UsageLimits | None = None,
    retry_transport: RetryAsyncTransport | None = None,
    pricing_table: Mapping[str, tuple[Decimal, Decimal]] = MODEL_PRICING_USD_PER_1M,
    raise_on_error: bool = False,
) -> AgentTurnResult:
    """Execute one conversation turn with multi-turn history, traces, metrics, and resilience."""
    safe_history = list(message_history) if message_history is not None else []
    retries_before = retry_transport.retry_count if retry_transport is not None else 0
    traces_before = len(deps.tool_traces)
    started = time.perf_counter()

    try:
        result = await agent.run(
            user_prompt,
            deps=deps,
            message_history=safe_history or None,
            usage_limits=usage_limits or build_usage_limits(deps.settings),
        )
    except Exception as exc:
        if raise_on_error:
            raise
        elapsed_ms = (time.perf_counter() - started) * 1000.0
        retries_used = (
            retry_transport.retry_count - retries_before if retry_transport is not None else 0
        )
        user_msg, error_code = _format_user_facing_error(exc)
        return AgentTurnResult(
            answer=user_msg,
            message_history=safe_history,
            tool_traces=list(deps.tool_traces[traces_before:]),
            metrics=AgentRunMetrics(
                model_name=deps.settings.llm_model,
                elapsed_ms=round(max(elapsed_ms, 0.0), 1),
                http_retries=max(retries_used, 0),
            ),
            error=error_code,
        )

    elapsed_ms = (time.perf_counter() - started) * 1000.0
    retries_used = (
        retry_transport.retry_count - retries_before if retry_transport is not None else 0
    )
    metrics = compute_run_metrics(
        result.usage,
        elapsed_ms=elapsed_ms,
        model_name=deps.settings.llm_model,
        http_retries=retries_used,
        pricing_table=pricing_table,
    )
    return AgentTurnResult(
        answer=str(result.output),
        message_history=list(result.all_messages()),
        tool_traces=list(deps.tool_traces[traces_before:]),
        metrics=metrics,
        error=None,
    )


async def run_agent_with_metrics(
    agent: Agent[AgentDeps, str],
    user_prompt: str,
    *,
    deps: AgentDeps,
    message_history: Sequence[ModelMessage] | None = None,
    usage_limits: UsageLimits | None = None,
    retry_transport: RetryAsyncTransport | None = None,
    pricing_table: Mapping[str, tuple[Decimal, Decimal]] = MODEL_PRICING_USD_PER_1M,
) -> tuple[str, AgentRunMetrics]:
    """Execute one agent run (propagating errors) and return (answer_text, AgentRunMetrics)."""
    turn = await run_agent_turn(
        agent,
        user_prompt,
        deps=deps,
        message_history=message_history,
        usage_limits=usage_limits,
        retry_transport=retry_transport,
        pricing_table=pricing_table,
        raise_on_error=True,
    )
    return turn.answer, turn.metrics
