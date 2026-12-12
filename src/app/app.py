"""Streamlit Web Interface for the Llama-3 Agentic Dialogue System."""

from __future__ import annotations

import os
import sys
from pathlib import Path

import streamlit as st

ROOT_DIR = Path(__file__).resolve().parents[2]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.agent.core import (
    DEFAULT_FAISS_PATH,
    HF_MODEL_REPO,
    run_agent_turn_with_trace,
    setup_agent,
    setup_memory,
)

st.set_page_config(
    page_title="Llama-3 Agentic Dialogue System",
    page_icon="🤖",
    layout="wide",
)


@st.cache_resource(show_spinner="Initializing Quantized Llama-3 (8B) & FAISS Memory...")
def load_backend():
    agent = setup_agent()
    vector_memory = setup_memory()
    return agent.llm, vector_memory


with st.sidebar:
    st.title("⚙️ System Architecture")
    st.success("🧠 Brain: LoRA Llama-3-8B (Q4_K_M GGUF)")
    st.success("💾 Memory: FAISS Persistent Vector DB")

    st.markdown(
        f"🤗 **Model Weights:** [{HF_MODEL_REPO}](https://huggingface.co/{HF_MODEL_REPO})"
    )

    st.markdown("### 🛠️ Integrated Tools")
    st.markdown("- 🧮 **Calculator** (`calculate_math`)")
    st.markdown("- 🕒 **Live Clock** (`get_current_time`)")
    st.markdown("- 🌐 **Wikipedia Search** (`search_wikipedia`)")
    st.markdown("- 🧠 **RAG Memory** (FAISS + `all-MiniLM-L6-v2`)")

    st.markdown("---")
    show_trace = st.toggle("🔍 Show Agent Reasoning Trace", value=True)

    if st.button("🗑️ Clear Chat History", use_container_width=True):
        st.session_state.messages = []
        st.rerun()

    st.markdown("---")
    st.caption("Built by **Subhan Shahid**")
    st.caption("BS(AI) | FAST NUCES")

st.title("🤖 Llama-3 Agentic Dialogue System")
st.markdown("*Bridging Conversational AI and Autonomous Local Tool Execution*")

try:
    llm, vector_memory = load_backend()
except FileNotFoundError as exc:
    st.error("Quantized GGUF model weights were not found locally.")
    st.code("python src/utils/download_model.py", language="bash")
    st.info(
        f"Download `Llama3-Agent-Q4_K_M.gguf` from "
        f"[Hugging Face ({HF_MODEL_REPO})](https://huggingface.co/{HF_MODEL_REPO}) "
        f"into the `models/` directory, then refresh this page."
    )
    st.stop()

if "messages" not in st.session_state:
    st.session_state.messages = [
        {
            "role": "assistant",
            "content": (
                "Hello! I am your local Llama-3 Agentic Dialogue System. "
                "I have access to Wikipedia, a calculator, a live clock, and a persistent "
                "FAISS memory database. How can I help you today?"
            ),
            "trace": None,
        }
    ]

for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])
        if show_trace and message.get("trace"):
            trace = message["trace"]
            with st.expander(
                f"🔍 Agent Trace — Tool: `{trace['tool_name']}` ({trace['latency_seconds']}s)"
            ):
                st.markdown(f"**Routed Tool:** `{trace['tool_name']}`")
                if trace["tool_output"]:
                    st.markdown(f"**Tool Output:** {trace['tool_output']}")
                st.markdown("**Retrieved Memory Context:**")
                st.code(trace["memory_context"], language="text")

if user_prompt := st.chat_input("Ask a question, calculate math, or test long-term memory..."):
    st.session_state.messages.append({"role": "user", "content": user_prompt, "trace": None})
    with st.chat_message("user"):
        st.markdown(user_prompt)

    with st.chat_message("assistant"):
        with st.spinner("Analyzing intent, retrieving memory, and routing tools..."):
            try:
                trace = run_agent_turn_with_trace(
                    llm,
                    vector_memory,
                    user_prompt,
                    verbose=False,
                )
                response = trace["answer"]
                st.markdown(response)

                if show_trace:
                    with st.expander(
                        f"🔍 Agent Trace — Tool: `{trace['tool_name']}` ({trace['latency_seconds']}s)"
                    ):
                        st.markdown(f"**Routed Tool:** `{trace['tool_name']}`")
                        if trace["tool_output"]:
                            st.markdown(f"**Tool Output:** {trace['tool_output']}")
                        st.markdown("**Retrieved Memory Context:**")
                        st.code(trace["memory_context"], language="text")

                new_memory = f"Human: {user_prompt}\nAI: {response}"
                vector_memory.add_texts([new_memory])
                DEFAULT_FAISS_PATH.parent.mkdir(parents=True, exist_ok=True)
                vector_memory.save_local(str(DEFAULT_FAISS_PATH))
            except Exception as exc:
                st.error(f"Framework Error: {exc}")
                response = "Sorry, I encountered an internal framework error."
                trace = None

    st.session_state.messages.append(
        {"role": "assistant", "content": response, "trace": trace}
    )
