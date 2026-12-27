"""Offline tests for Day 17: system prompt safety rules, hash stability, and agent delivery."""

import json
from pathlib import Path

from pydantic_ai.messages import ModelMessage, ModelResponse, TextPart
from pydantic_ai.models.function import AgentInfo, FunctionModel

from ai_support.agent import (
    SYSTEM_PROMPT,
    VALID_CATEGORY_SLUGS,
    AgentDeps,
    build_system_prompt,
    create_support_agent,
    prompt_hash,
)
from ai_support.config import Settings

REPO_ROOT = Path(__file__).resolve().parent.parent


def test_system_prompt_covers_all_grounding_math_and_security_invariants() -> None:
    prompt = build_system_prompt("ТехноВектор")
    assert prompt == SYSTEM_PROMPT
    assert "ТехноВектор" in prompt

    # All 5 tools must be documented in the system prompt.
    for tool_name in (
        "search_products",
        "get_product_details",
        "compare_products",
        "search_store_policies",
        "calculate_checkout",
    ):
        assert tool_name in prompt

    # All 12 real dataset category slugs must match VALID_CATEGORY_SLUGS and appear in the prompt.
    categories = json.loads((REPO_ROOT / "data" / "categories.json").read_text(encoding="utf-8"))
    dataset_slugs = {item["slug"] for item in categories}
    assert set(VALID_CATEGORY_SLUGS) == dataset_slugs
    for slug in VALID_CATEGORY_SLUGS:
        assert slug in prompt

    # Explicit anti-hallucination, no-mental-math, empty-result, clarifying, and injection rules.
    assert "Запрещено называть цены" in prompt
    assert "Запрещено считать деньги в уме" in prompt
    assert "пустой выдаче" in prompt
    assert "уточняющих вопроса" in prompt
    assert "<store_data" in prompt
    assert "jailbreak" in prompt


def test_prompt_hash_is_deterministic_and_changes_on_edits() -> None:
    h1 = prompt_hash(SYSTEM_PROMPT)
    h2 = prompt_hash(build_system_prompt("ТехноВектор"))
    h3 = prompt_hash(build_system_prompt("ДругойМагазин"))

    assert len(h1) == 12
    assert h1 == h2
    assert h1 != h3


async def test_support_agent_delivers_system_prompt_instructions_to_model() -> None:
    captured_instructions: list[str] = []

    def inspect_model(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        if info.instructions:
            captured_instructions.append(info.instructions)
        return ModelResponse(parts=[TextPart("Готов помочь с выбором техники.")])

    settings = Settings()
    agent = create_support_agent(settings, model=FunctionModel(inspect_model))
    result = await agent.run("Привет", deps=AgentDeps(settings=settings))

    assert result.output == "Готов помочь с выбором техники."
    assert len(captured_instructions) == 1
    assert "ТехноВектор" in captured_instructions[0]
    assert "<store_data" in captured_instructions[0]
