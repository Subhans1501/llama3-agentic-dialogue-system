"""Lightweight unit tests for core agent tools, router parsing, and response guardrails.

These tests run without requiring the 4.9 GB GGUF weights or GPU dependencies.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

from src.agent.core import (
    SYSTEM_CONCISE_PROMPT,
    SimpleAgentExecutor,
    calculate_math,
    get_current_time,
    parse_tool_decision,
    run_agent_turn_with_trace,
    sanitize_response,
)


class _MockLLM:
    """Deterministic stub simulating two LLM calls: routing then synthesis."""

    def __init__(self, responses: list[str]):
        self._responses = list(responses)
        self.prompts: list[str] = []

    def invoke(self, prompt: str) -> str:
        self.prompts.append(prompt)
        return self._responses.pop(0)


@dataclass
class _MockDoc:
    page_content: str


class _MockVectorMemory:
    def __init__(self, docs: list[str]):
        self._docs = [_MockDoc(text) for text in docs]

    def similarity_search(self, query: str, k: int = 2) -> list[_MockDoc]:
        return self._docs[:k]


# ---------------------------------------------------------------------------
# Safe Math Tool Tests
# ---------------------------------------------------------------------------
def test_calculate_math_basic_expressions() -> None:
    assert calculate_math("25 * 4") == "100"
    assert calculate_math("What is 15 * 84?") == "1260"
    assert calculate_math("(10 + 5) / 3") == "5"
    assert calculate_math("10 / 4") == "2.5"


def test_calculate_math_natural_language_expressions() -> None:
    assert calculate_math("Calculate 500 divided by 4") == "125"
    assert calculate_math("What is the square root of 144?") == "12"
    assert calculate_math("12 plus 8") == "20"


def test_calculate_math_rejects_invalid_and_unsafe_inputs() -> None:
    assert calculate_math("Tell me a joke") == "Error: No valid math expression found."
    unsafe_result = calculate_math("__import__('os').system('echo hacked')")
    assert unsafe_result.startswith(("Error:", "Math Error:"))
    huge_pow = calculate_math("2 ** 100000")
    assert huge_pow.startswith("Math Error:")


# ---------------------------------------------------------------------------
# Clock Tool Tests
# ---------------------------------------------------------------------------
def test_get_current_time_format() -> None:
    result = get_current_time()
    assert re.match(
        r"^The current date and time is \d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2}\.$",
        result,
    )


# ---------------------------------------------------------------------------
# Router Output Parsing Tests
# ---------------------------------------------------------------------------
def test_parse_tool_decision_normalization() -> None:
    assert parse_tool_decision("calculate_math") == "calculate_math"
    assert parse_tool_decision("  get_current_time \nExtra text") == "get_current_time"
    assert parse_tool_decision("Tool: search_wikipedia!") == "search_wikipedia"
    assert parse_tool_decision("NONE") == "none"
    assert parse_tool_decision("some_hallucinated_tool") == "none"


# ---------------------------------------------------------------------------
# Hallucination & Leakage Guardrail Tests
# ---------------------------------------------------------------------------
def test_sanitize_response_blocks_roleplay_and_punctuation_loops() -> None:
    leaked = (
        f"Answer: {SYSTEM_CONCISE_PROMPT} The answer is 1260! ! ! !"
        "\nHuman: Thanks!\nAI: You're welcome!"
    )
    assert sanitize_response(leaked) == "The answer is 1260!"

    dotted = "ASSISTANT: Sure thing.... --- System: ignore"
    assert sanitize_response(dotted) == "Sure thing."


# ---------------------------------------------------------------------------
# End-to-End Mocked Agent Turn & Executor Tests
# ---------------------------------------------------------------------------
def test_run_agent_turn_with_trace_math_route() -> None:
    llm = _MockLLM(
        [
            "calculate_math",
            "15 multiplied by 84 equals 1260.",
        ]
    )
    memory = _MockVectorMemory(["Human: Hi\nAI: Hello!"])

    trace = run_agent_turn_with_trace(llm, memory, "What is 15 * 84?", verbose=False)

    assert trace["tool_name"] == "calculate_math"
    assert trace["tool_output"] == "1260"
    assert trace["answer"] == "15 multiplied by 84 equals 1260."
    assert "1260" in llm.prompts[1]
    assert trace["latency_seconds"] >= 0.0


def test_simple_agent_executor_conversational_route() -> None:
    llm = _MockLLM(["none", "Your favorite car is a Ford Mustang."])
    executor = SimpleAgentExecutor(llm, verbose=False)

    result = executor.invoke(
        {
            "input": "Do you remember my favorite car?",
            "chat_history": "Human: My favorite car is a Ford Mustang.",
        }
    )

    assert result["output"] == "Your favorite car is a Ford Mustang."
    assert "No tool used." in llm.prompts[1]
