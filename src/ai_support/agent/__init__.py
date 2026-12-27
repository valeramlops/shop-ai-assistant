"""Pydantic AI agent package."""

from ai_support.agent.agent import (
    MODEL_PRICING_USD_PER_1M,
    RETRYABLE_HTTP_STATUS_CODES,
    AgentDeps,
    AgentRunMetrics,
    RetryAsyncTransport,
    build_usage_limits,
    compute_run_metrics,
    create_llm_http_client,
    create_openai_model,
    create_support_agent,
    estimate_cost_usd,
    run_agent_with_metrics,
)
from ai_support.agent.tools import (
    ToolCallTrace,
    register_store_tools,
    wrap_untrusted_text,
)

__all__ = [
    "MODEL_PRICING_USD_PER_1M",
    "RETRYABLE_HTTP_STATUS_CODES",
    "AgentDeps",
    "AgentRunMetrics",
    "RetryAsyncTransport",
    "ToolCallTrace",
    "build_usage_limits",
    "compute_run_metrics",
    "create_llm_http_client",
    "create_openai_model",
    "create_support_agent",
    "estimate_cost_usd",
    "register_store_tools",
    "run_agent_with_metrics",
    "wrap_untrusted_text",
]
