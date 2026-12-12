# Llama-3 Agentic Dialogue System

[![CI](https://github.com/Subhans1501/llama3-agentic-dialogue-system/actions/workflows/ci.yml/badge.svg)](https://github.com/Subhans1501/llama3-agentic-dialogue-system/actions/workflows/ci.yml)
[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![Hugging Face Model](https://img.shields.io/badge/%F0%9F%A4%97%20Hugging%20Face-My--Agent--Brain-FFD21E)](https://huggingface.co/subhan1501/My-Agent-Brain)
[![Llama-3 8B](https://img.shields.io/badge/Base%20Model-Meta--Llama--3--8B--Instruct-0467DF)](https://huggingface.co/meta-llama/Meta-Llama-3-8B-Instruct)
[![Streamlit](https://img.shields.io/badge/UI-Streamlit-FF4B4B?logo=streamlit&logoColor=white)](https://streamlit.io/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

An end-to-end, fully local **Agentic Dialogue System** that upgrades passive conversational chatbots into an autonomous, tool-using AI assistant. Built by fine-tuning **Meta-Llama-3-8B-Instruct** with **QLoRA (PEFT)** on **DailyDialog**, merging and quantizing to **4-bit GGUF (`Q4_K_M`)** via `llama.cpp`, and integrating **few-shot intent routing**, **safe local Python tools**, **persistent FAISS RAG memory**, and a **Streamlit** web interface.

> **Pre-trained Quantized Weights:** Hosted publicly on Hugging Face at [**subhan1501/My-Agent-Brain**](https://huggingface.co/subhan1501/My-Agent-Brain) (`Llama3-Agent-Q4_K_M.gguf`, ~4.9 GB).

---

## Why This Project Matters

Traditional sequence-to-sequence dialogue models (such as our `DialoGPT-small` baseline) are **passive**: they rely exclusively on static training weights, forget user details across sessions, and hallucinate when asked for live facts, dates, or arithmetic.

This project demonstrates how to engineer a **privacy-first, offline-capable 8B agent** on consumer hardware without paid cloud APIs:
- **Zero-API Local Execution:** Runs a 4-bit quantized 8B LLM locally via `llama.cpp` (`LlamaCpp`).
- **Autonomous Tool Routing (95.00% Accuracy / 96.25% Precision):** Dynamically decides whether to call a math engine, live clock, Wikipedia retriever, or answer conversationally—with **0% false-positive tool triggers** on casual dialogue.
- **Persistent Long-Term Memory:** Embeds every turn with `all-MiniLM-L6-v2` into a local **FAISS** vector store for semantic recall across sessions.
- **Hallucination & Leakage Guardrails:** Mitigates DailyDialog-induced roleplay hallucinations via strict stop-token controls and regex post-processing.

---

## System Architecture

```mermaid
flowchart TD
    U[User Query] --> M[FAISS Vector Memory<br/>all-MiniLM-L6-v2 RAG Retrieval]
    U --> R[Few-Shot Intent Router<br/>Quantized Llama-3 8B GGUF]

    R -->|calculate_math| T1[Safe AST Math Engine]
    R -->|get_current_time| T2[System Clock Tool]
    R -->|search_wikipedia| T3[Wikipedia Summary API]
    R -->|none| T4[Direct Conversation]

    M --> G[Response Synthesizer<br/>Llama-3 8B + Stop Tokens & Regex Sanitizer]
    T1 --> G
    T2 --> G
    T3 --> G
    T4 --> G

    G --> O[Final Concise Response<br/>Streamlit UI / CLI]
    G -->|Persist Turn| M
```

---

## Evaluation Results

The routing engine was benchmarked on a **100-prompt hybrid evaluation suite** (`src/evaluation/evaluate.py`) combining **50 casual conversational prompts** from DailyDialog (`none`) with **50 synthetic tool-triggering prompts** across `calculate_math`, `get_current_time`, and `search_wikipedia`.

| Metric | Score | Significance |
| :--- | :---: | :--- |
| **Accuracy** | **95.00%** | Overall correct autonomous routing decisions across all 4 classes |
| **Precision (Weighted)** | **96.25%** | Confirms the agent suppresses unnecessary ("trigger-happy") tool calls |
| **Recall (Weighted)** | **95.00%** | High detection rate whenever external tool execution is required |
| **F1-Score (Weighted)** | **95.00%** | Balanced routing performance between casual dialogue and tool execution |
| **Routing Latency** | **0.9s – 2.0s** | Real-time local CPU/GPU inference on a 4.9 GB GGUF model |

<p align="center">
  <img src="assets/confusion_matrix.png" alt="Agent Routing Confusion Matrix" width="720" />
</p>

### Key Empirical Findings
1. **Zero Tool Hallucination on Casual Chat (`50 / 50`):** Every conversational prompt from DailyDialog was accurately classified as `none`.
2. **100% Recall on Math & Time Tools (`15 / 15` each):** Arithmetic and temporal queries routed cleanly without misclassification.
3. **Fault-Tolerant Execution:** When a tool encounters invalid input or external lookup failure, the generator gracefully recovers in natural language rather than crashing the dialogue loop.
4. **Roleplay & Leakage Mitigation:** Fine-tuning on multi-turn scripts like DailyDialog can cause LLMs to hallucinate both sides of a conversation (`Human:` / `AI:`). Combining strict stop tokens (`["---", "User:", "Human:", "AI:", "System:"]`) with a regex sanitization layer eliminates turn-bleeding and punctuation loops.

> Full academic write-up available in [docs/report.pdf](docs/report.pdf).

---

## Model Training & Quantization Pipeline

The end-to-end model creation workflow is reproducible via the two notebooks in `notebooks/`:

| Stage | Notebook / Artifact | Technical Details |
| :--- | :--- | :--- |
| **1. Data Preparation** | `src/utils/download_dataset.py`<br>`src/utils/preprocess_dataset.py` | Downloads `DeepPavlov/daily_dialog` and flattens multi-turn conversations into prompt-response pairs |
| **2. QLoRA Fine-Tuning** | [`notebooks/llama3_lora_training.ipynb`](notebooks/llama3_lora_training.ipynb) | Base: `meta-llama/Meta-Llama-3-8B-Instruct` · 4-bit NF4 double quantization · LoRA (`r=16`, `alpha=32`, `dropout=0.05`, targets: `q_proj, k_proj, v_proj, o_proj`) · 25,000 Llama-3 chat-formatted samples · `paged_adamw_32bit`, cosine LR `2e-4` |
| **3. Adapter Fusion & GGUF Quantization** | [`notebooks/gguf-model-conversion.ipynb`](notebooks/gguf-model-conversion.ipynb) | Merges PEFT LoRA weights via `merge_and_unload()`, converts FP16 Hugging Face weights with `llama.cpp`, and quantizes to **`Q4_K_M`** (~4.9 GB) |
| **4. Model Hosting** | [Hugging Face Hub](https://huggingface.co/subhan1501/My-Agent-Brain) | Published publicly as `subhan1501/My-Agent-Brain` (`Llama3-Agent-Q4_K_M.gguf`) |

---

## Quickstart

### 1. Clone the Repository
```bash
git clone https://github.com/Subhans1501/llama3-agentic-dialogue-system.git
cd llama3-agentic-dialogue-system
```

### 2. Create a Virtual Environment & Install Dependencies
```bash
python -m venv .venv
# Windows (PowerShell)
.venv\Scripts\Activate.ps1
# macOS / Linux
source .venv/bin/activate

pip install -r requirements.txt
```

> **Note for `llama-cpp-python`:** On Windows or GPU systems, refer to the [llama-cpp-python installation docs](https://github.com/abetlen/llama-cpp-python) if you want CUDA/Metal acceleration.

### 3. Download the Quantized GGUF Model (~4.9 GB)
```bash
python src/utils/download_model.py
```
This automatically downloads `Llama3-Agent-Q4_K_M.gguf` from [subhan1501/My-Agent-Brain](https://huggingface.co/subhan1501/My-Agent-Brain) into `models/`.

### 4. Launch the Application

**Option A — Streamlit Web UI (Recommended):**
```bash
streamlit run src/app/app.py
```
Includes an expandable **Agent Reasoning Trace** showing the selected tool, raw tool output, retrieved FAISS memory context, and turn latency.

**Option B — Interactive Terminal CLI:**
```bash
python src/agent/core.py
```

**Option C — Compare Against the Static Baseline (`DialoGPT-small`):**
```bash
python src/models/baseline_inference.py
```

**Option D — Reproduce the Routing Evaluation Suite:**
```bash
python src/utils/download_dataset.py
python src/utils/preprocess_dataset.py
python src/evaluation/evaluate.py
```

---

## Running Unit Tests

Core non-LLM components (safe AST math evaluation, natural-language math normalization, tool-decision parsing, response sanitization, and executor routing with mock LLMs) are covered by fast unit tests that run without downloading the 4.9 GB model:

```bash
pytest -v
```

---

## Repository Structure

```text
llama3-agentic-dialogue-system/
├── .github/
│   └── workflows/
│       └── ci.yml                       # Automated pytest & syntax CI workflow
├── assets/
│   └── confusion_matrix.png             # 100-prompt routing evaluation heatmap
├── docs/
│   ├── adapter_config.json              # Saved PEFT LoRA configuration
│   ├── huggingface_model_card.md        # Ready-to-use Hugging Face model card
│   └── report.pdf                       # Full technical project report
├── notebooks/
│   ├── llama3_lora_training.ipynb       # QLoRA fine-tuning on DailyDialog (Kaggle)
│   └── gguf-model-conversion.ipynb      # LoRA merge & llama.cpp Q4_K_M quantization
├── src/
│   ├── agent/
│   │   └── core.py                      # Local LLM loader, router, safe tools & FAISS RAG
│   ├── app/
│   │   └── app.py                       # Streamlit chat UI with reasoning trace
│   ├── evaluation/
│   │   └── evaluate.py                  # Automated routing metrics & confusion matrix
│   ├── models/
│   │   └── baseline_inference.py        # DialoGPT-small static baseline chat
│   └── utils/
│       ├── download_model.py            # Downloads GGUF weights from Hugging Face
│       ├── download_dataset.py          # Downloads DailyDialog parquet splits
│       └── preprocess_dataset.py        # Flattens dialogues to prompt-response CSVs
├── tests/
│   └── test_agent_utils.py              # Unit tests for tools, router parser & sanitizer
├── requirements.txt                     # Runtime, UI & evaluation dependencies
├── requirements-train.txt               # QLoRA fine-tuning dependencies
├── LICENSE                              # MIT License
└── README.md
```

---

## Engineering Highlights & Security Practices

- **Safe Arithmetic Execution:** Replaced raw Python `eval()` with a restricted `ast`-based mathematical evaluator (`_safe_eval_node`) preventing arbitrary code injection while supporting natural-language math expressions (e.g., `"square root of 144"`, `"500 divided by 4"`).
- **Environment-Driven Credentials:** Training and conversion notebooks read `HF_TOKEN` from environment variables / secrets managers rather than hardcoded tokens.
- **Portable Configuration:** Supports overriding local paths via `MODEL_PATH` and `FAISS_DB_PATH` environment variables.

---

## Roadmap

- [ ] Integrate cyclic multi-step reasoning workflows using **LangGraph**
- [ ] Add structured JSON / tool-schema calling for dynamic external API registration
- [ ] Support token-by-token streaming in the Streamlit interface
- [ ] Benchmark `Q4_K_M` vs `Q5_K_M` and `Q8_0` quantization latency/accuracy trade-offs

---

## Author

**Subhan Shahid**  
BS Artificial Intelligence — FAST NUCES  
- GitHub: [@Subhans1501](https://github.com/Subhans1501)
- Hugging Face: [subhan1501/My-Agent-Brain](https://huggingface.co/subhan1501/My-Agent-Brain)

---

## License

This project is licensed under the **MIT License** — see the [LICENSE](LICENSE) file for details.  
Note: The underlying base model (`meta-llama/Meta-Llama-3-8B-Instruct`) is governed by the [Meta Llama 3 Community License](https://llama.meta.com/llama3/license/).
