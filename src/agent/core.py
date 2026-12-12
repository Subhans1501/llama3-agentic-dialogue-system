"""Core Agentic Dialogue Engine.

Provides local Llama-3 (GGUF) inference via llama.cpp, few-shot autonomous tool
routing, safe Python tool execution, persistent FAISS RAG memory, and response
sanitization to mitigate conversational leakage and roleplay hallucination.
"""

from __future__ import annotations

import ast
import math
import operator
import os
import re
import sys
import time
import warnings
from datetime import datetime
from pathlib import Path
from typing import Any, Callable

warnings.filterwarnings("ignore")

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_MODEL_PATH = Path(
    os.getenv("MODEL_PATH", str(PROJECT_ROOT / "models" / "Llama3-Agent-Q4_K_M.gguf"))
)
DEFAULT_FAISS_PATH = Path(
    os.getenv("FAISS_DB_PATH", str(PROJECT_ROOT / "data" / "faiss_db"))
)
HF_MODEL_REPO = "subhan1501/My-Agent-Brain"

VALID_TOOLS = ("calculate_math", "get_current_time", "search_wikipedia", "none")

SYSTEM_CONCISE_PROMPT = (
    "You are a highly concise assistant. Answer in exactly 1 or 2 sentences. "
    "Do NOT repeat yourself."
)

_BINARY_OPS: dict[type[ast.operator], Callable[[float, float], float]] = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.FloorDiv: operator.floordiv,
    ast.Mod: operator.mod,
    ast.Pow: operator.pow,
}

_UNARY_OPS: dict[type[ast.unaryop], Callable[[float], float]] = {
    ast.UAdd: operator.pos,
    ast.USub: operator.neg,
}

_SAFE_FUNCS: dict[str, Callable[[float], float]] = {
    "sqrt": math.sqrt,
    "abs": abs,
    "round": round,
}


def _safe_eval_node(node: ast.AST) -> float:
    """Recursively evaluate a restricted arithmetic AST node."""
    if isinstance(node, ast.Expression):
        return _safe_eval_node(node.body)
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
        return node.value
    if isinstance(node, ast.BinOp) and type(node.op) in _BINARY_OPS:
        left = _safe_eval_node(node.left)
        right = _safe_eval_node(node.right)
        if isinstance(node.op, ast.Pow) and abs(right) > 1000:
            raise ValueError("Exponent too large.")
        return _BINARY_OPS[type(node.op)](left, right)
    if isinstance(node, ast.UnaryOp) and type(node.op) in _UNARY_OPS:
        return _UNARY_OPS[type(node.op)](_safe_eval_node(node.operand))
    if (
        isinstance(node, ast.Call)
        and isinstance(node.func, ast.Name)
        and node.func.id in _SAFE_FUNCS
        and len(node.args) == 1
        and not node.keywords
    ):
        arg = _safe_eval_node(node.args[0])
        return _SAFE_FUNCS[node.func.id](arg)
    raise ValueError("Unsupported mathematical expression.")


def _normalize_math_expression(expression: str) -> str:
    """Convert common natural-language arithmetic phrases into a math expression."""
    text = expression.lower().strip()

    # Handle patterns like "square root of 144"
    text = re.sub(r"square\s+root\s+of\s+([0-9.]+)", r"sqrt(\1)", text)
    text = re.sub(r"\bdivided\s+by\b", "/", text)
    text = re.sub(r"\bmultiplied\s+by\b|\btimes\b", "*", text)
    text = re.sub(r"\bplus\b", "+", text)
    text = re.sub(r"\bminus\b", "-", text)
    text = re.sub(r"\bto\s+the\s+power\s+of\b", "**", text)

    # Keep only valid characters for numbers, operators, parentheses, and sqrt
    tokens = re.findall(r"sqrt\([0-9.+\-*/()\s]+\)|[0-9.+\-*/()%]+", text)
    clean_expr = " ".join(tokens).strip()
    clean_expr = re.sub(r"[+\-*/.\s]+$", "", clean_expr).strip()
    return clean_expr


def calculate_math(expression: str) -> str:
    """Safely evaluate a mathematical expression without using raw eval()."""
    try:
        clean_expr = _normalize_math_expression(expression)
        if not clean_expr or not re.search(r"\d", clean_expr):
            return "Error: No valid math expression found."

        tree = ast.parse(clean_expr, mode="eval")
        result = _safe_eval_node(tree)

        if isinstance(result, float) and result.is_integer():
            return str(int(result))
        return str(round(result, 6) if isinstance(result, float) else result)
    except Exception as exc:
        return f"Math Error: {exc}"


def get_current_time(query: str = "") -> str:
    """Return the current local date and time."""
    return f"The current date and time is {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}."


def search_wikipedia(query: str) -> str:
    """Search Wikipedia and return a concise 2-sentence factual summary."""
    import wikipedia

    try:
        return wikipedia.summary(query, sentences=2)
    except wikipedia.exceptions.DisambiguationError as exc:
        try:
            return wikipedia.summary(exc.options[0], sentences=2)
        except Exception:
            return f"Wikipedia found multiple results: {', '.join(exc.options[:3])}"
    except Exception as exc:
        return f"Wikipedia search failed: {exc}"


TOOLS: dict[str, tuple[Callable[[str], str], str]] = {
    "calculate_math": (
        calculate_math,
        "Useful for math calculations like 2+2, 150*4, or square root of 144",
    ),
    "get_current_time": (
        get_current_time,
        "Useful for getting the current date and time",
    ),
    "search_wikipedia": (
        search_wikipedia,
        "Useful for looking up factual information or topics on Wikipedia",
    ),
}


def parse_tool_decision(raw_output: str) -> str:
    """Normalize raw LLM routing output into one of VALID_TOOLS."""
    tool_name = raw_output.strip().split("\n")[0].strip().lower()
    tool_name = re.sub(r"[^a-z_]", "", tool_name)

    if tool_name in VALID_TOOLS:
        return tool_name
    return next((tool for tool in VALID_TOOLS if tool in tool_name), "none")


def sanitize_response(raw_output: str) -> str:
    """Clean generated text to mitigate dataset leakage and punctuation loops."""
    cleaned = raw_output.strip()
    cleaned = cleaned.replace("Answer:", "").replace("ASSISTANT:", "").strip()

    for stop_marker in ("---", "User:", "Human:", "System:"):
        cleaned = cleaned.split(stop_marker)[0].strip()

    # Collapse repeated punctuation loops (e.g., "! ! ! !" or "....")
    cleaned = re.sub(r"([!?.])(?:\s*\1)+", r"\1", cleaned)

    # Strip leaked system prompt if echoed
    cleaned = cleaned.replace(SYSTEM_CONCISE_PROMPT, "").strip()
    return cleaned


def setup_memory(db_path: str | Path | None = None):
    """Initialize or load the persistent FAISS vector store for RAG memory."""
    from langchain_community.vectorstores import FAISS
    from langchain_huggingface import HuggingFaceEmbeddings

    print("Loading Sentence Embeddings (all-MiniLM-L6-v2) for Vector DB...")
    try:
        embeddings = HuggingFaceEmbeddings(
            model_name="all-MiniLM-L6-v2",
            model_kwargs={"local_files_only": True},
        )
    except Exception:
        print("Local embedding cache not found; downloading all-MiniLM-L6-v2...")
        embeddings = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")

    target_path = Path(db_path) if db_path is not None else DEFAULT_FAISS_PATH
    target_path.parent.mkdir(parents=True, exist_ok=True)

    if (target_path / "index.faiss").exists():
        print(f"Loading existing FAISS Database from {target_path}...")
        vectorstore = FAISS.load_local(
            str(target_path),
            embeddings,
            allow_dangerous_deserialization=True,
        )
    else:
        print(f"Creating new FAISS Database at {target_path}...")
        vectorstore = FAISS.from_texts(
            ["System: Conversation memory initialized."],
            embeddings,
        )
        vectorstore.save_local(str(target_path))

    return vectorstore


def load_llm(model_path: str | Path | None = None):
    """Load the quantized Llama-3 GGUF model locally via llama.cpp."""
    from langchain_community.llms import LlamaCpp

    resolved_path = Path(model_path) if model_path is not None else DEFAULT_MODEL_PATH
    if not resolved_path.exists():
        raise FileNotFoundError(
            f"GGUF model not found at '{resolved_path}'.\n"
            "Download it from Hugging Face using:\n"
            "    python src/utils/download_model.py\n"
            f"Or manually download from: https://huggingface.co/{HF_MODEL_REPO}"
        )

    print(f"Loading Quantized Llama-3 GGUF Model from {resolved_path}...")
    return LlamaCpp(
        model_path=str(resolved_path),
        temperature=0.0,
        max_tokens=100,
        repeat_penalty=1.2,
        n_ctx=4096,
        stop=[
            "---",
            "User:",
            "Human:",
            "AI:",
            "System:",
            "\n\n\n",
            "\n\n",
        ],
        verbose=False,
    )


def classify_tool(llm: Any, user_input: str) -> tuple[str, str]:
    """Use few-shot prompting to route a user query to exactly one tool."""
    prompt = f"""--- SYSTEM ---
You are a strict routing agent. Choose EXACTLY ONE tool to handle the user's request.
Options: calculate_math, get_current_time, search_wikipedia, none.

--- EXAMPLES ---
User: What is 25 * 4?
Tool: calculate_math

User: What time is it right now?
Tool: get_current_time

User: What is the capital of Japan?
Tool: search_wikipedia

User: Hi! I am studying for an exam.
Tool: none

User: Do you remember what my favorite car is?
Tool: none

--- USER ---
{user_input}

--- ASSISTANT ---
Tool:"""

    raw = llm.invoke(prompt)
    tool_name = parse_tool_decision(raw)
    return (tool_name, user_input)


def generate_response(
    llm: Any,
    user_input: str,
    context: str,
    tool_result: str = "",
) -> str:
    """Synthesize a concise conversational reply grounded in memory and tool outputs."""
    prompt = f"""--- SYSTEM ---
{SYSTEM_CONCISE_PROMPT}

--- CONTEXT / MEMORY ---
{context}

--- TOOL RESULT ---
{tool_result if tool_result else "No tool used."}

--- USER ---
{user_input}

--- ASSISTANT ---
"""

    raw = llm.invoke(prompt)
    return sanitize_response(raw)


def run_agent_turn_with_trace(
    llm: Any,
    vector_memory: Any,
    user_input: str,
    verbose: bool = True,
) -> dict[str, Any]:
    """Execute one full agent turn and return both the final answer and trace metadata."""
    start_time = time.perf_counter()

    docs = vector_memory.similarity_search(user_input, k=2)
    relevant_context = "\n".join(doc.page_content for doc in docs)

    if verbose:
        print(f"  Memory context: {relevant_context[:75]}...")

    tool_name, tool_input = classify_tool(llm, user_input)
    if verbose:
        print(f"  Tool decision: {tool_name}")

    tool_result = ""
    if tool_name != "none" and tool_name in TOOLS:
        tool_fn, _ = TOOLS[tool_name]
        if verbose:
            print(f"  Executing {tool_name}...")
        tool_result = tool_fn(tool_input)
        if verbose:
            print(f"  Tool output: {tool_result}")

    final_answer = generate_response(llm, user_input, relevant_context, tool_result)
    elapsed = time.perf_counter() - start_time

    return {
        "answer": final_answer,
        "tool_name": tool_name,
        "tool_output": tool_result,
        "memory_context": relevant_context,
        "latency_seconds": round(elapsed, 2),
    }


def run_agent_turn(
    llm: Any,
    vector_memory: Any,
    user_input: str,
    verbose: bool = True,
) -> str:
    """Execute one turn of the agent and return the final synthesized response."""
    trace = run_agent_turn_with_trace(
        llm,
        vector_memory,
        user_input,
        verbose=verbose,
    )
    return trace["answer"]


class SimpleAgentExecutor:
    """Lightweight executor wrapping intent routing, tool execution, and response synthesis."""

    def __init__(self, llm: Any, verbose: bool = True):
        self.llm = llm
        self.verbose = verbose

    def invoke(self, inputs: dict[str, Any], vector_memory: Any = None) -> dict[str, str]:
        user_input = inputs.get("input", "")

        if vector_memory is None:
            context = inputs.get("chat_history", "")
            tool_name, tool_input = classify_tool(self.llm, user_input)
            tool_result = ""
            if tool_name != "none" and tool_name in TOOLS:
                tool_fn, _ = TOOLS[tool_name]
                tool_result = tool_fn(tool_input)
                if self.verbose:
                    print(f"  Tool: {tool_name} -> {tool_result}")
            final = generate_response(self.llm, user_input, context, tool_result)
        else:
            final = run_agent_turn(self.llm, vector_memory, user_input, self.verbose)

        return {"output": final}


def setup_agent(model_path: str | Path | None = None) -> SimpleAgentExecutor:
    """Load the local LLM and wrap it in SimpleAgentExecutor."""
    llm = load_llm(model_path=model_path)
    return SimpleAgentExecutor(llm, verbose=True)


if __name__ == "__main__":
    try:
        agent = setup_agent()
        vector_memory = setup_memory()

        print("\n" + "=" * 54)
        print("Llama-3 Agentic Dialogue System Initiated!")
        print("Persistent FAISS Vector Memory Online.")
        print("Type 'quit' or 'exit' to shut down safely.")
        print("=" * 54 + "\n")

        while True:
            user_input = input(">> You: ").strip()
            if not user_input:
                continue
            if user_input.lower() in {"quit", "exit"}:
                print("\nSaving memory and shutting down safely...")
                break

            final_text = run_agent_turn(agent.llm, vector_memory, user_input, verbose=True)
            print(f"\nAgent Final Answer: {final_text}\n")

            new_memory = f"Human: {user_input}\nAI: {final_text}"
            vector_memory.add_texts([new_memory])
            vector_memory.save_local(str(DEFAULT_FAISS_PATH))

    except KeyboardInterrupt:
        print("\n\nProcess interrupted by user. Shutting down safely. Goodbye!")
        sys.exit(0)
    except Exception as exc:
        import traceback

        traceback.print_exc()
        print(f"\nAgent Framework Error: {exc}\n")
