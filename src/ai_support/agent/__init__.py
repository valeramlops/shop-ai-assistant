"""Pydantic AI agent package."""

from ai_support.agent.agent import (
    DEFAULT_MAX_HISTORY_MESSAGES,
    MODEL_PRICING_USD_PER_1M,
    RETRYABLE_HTTP_STATUS_CODES,
    AgentDeps,
    AgentRunMetrics,
    AgentTurnResult,
    RetryAsyncTransport,
    build_usage_limits,
    compute_run_metrics,
    create_llm_http_client,
    create_openai_model,
    create_support_agent,
    estimate_cost_usd,
    make_history_processor,
    run_agent_turn,
    run_agent_with_metrics,
    trim_message_history,
)
from ai_support.agent.prompts import (
    SYSTEM_PROMPT,
    VALID_CATEGORY_SLUGS,
    build_system_prompt,
    prompt_hash,
)
from ai_support.agent.tools import (
    ToolCallTrace,
    register_store_tools,
    wrap_untrusted_text,
)

__all__ = [
    "DEFAULT_MAX_HISTORY_MESSAGES",
    "MODEL_PRICING_USD_PER_1M",
    "RETRYABLE_HTTP_STATUS_CODES",
    "SYSTEM_PROMPT",
    "VALID_CATEGORY_SLUGS",
    "AgentDeps",
    "AgentRunMetrics",
    "AgentTurnResult",
    "RetryAsyncTransport",
    "ToolCallTrace",
    "build_system_prompt",
    "build_usage_limits",
    "compute_run_metrics",
    "create_llm_http_client",
    "create_openai_model",
    "create_support_agent",
    "estimate_cost_usd",
    "make_history_processor",
    "prompt_hash",
    "register_store_tools",
    "run_agent_turn",
    "run_agent_with_metrics",
    "trim_message_history",
    "wrap_untrusted_text",
]
