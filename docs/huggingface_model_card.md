---
license: llama3
base_model: meta-llama/Meta-Llama-3-8B-Instruct
datasets:
  - DeepPavlov/daily_dialog
language:
  - en
pipeline_tag: text-generation
tags:
  - llama-3
  - lora
  - qlora
  - gguf
  - quantized
  - agentic-ai
  - tool-calling
  - conversational
  - nlp
  - llama-cpp
---

# My-Agent-Brain — Llama-3-8B Agentic Dialogue Model (Q4_K_M GGUF)

This repository hosts the merged and 4-bit quantized (**`Q4_K_M` GGUF**) weights for the [**Llama-3 Agentic Dialogue System**](https://github.com/Subhans1501/llama3-agentic-dialogue-system).

The model was fine-tuned from **`meta-llama/Meta-Llama-3-8B-Instruct`** using **QLoRA (PEFT)** on 25,000 dialogue turns from **DailyDialog**, merged into FP16 weights, and quantized with `llama.cpp` for fast, privacy-first local inference on consumer hardware.

## Model Summary

| Property | Value |
| :--- | :--- |
| **Base Model** | `meta-llama/Meta-Llama-3-8B-Instruct` |
| **Fine-Tuning Method** | QLoRA (4-bit NF4, `r=16`, `lora_alpha=32`, `lora_dropout=0.05`) |
| **Target Modules** | `q_proj`, `k_proj`, `v_proj`, `o_proj` |
| **Training Dataset** | `DeepPavlov/daily_dialog` (25,000 sampled prompt-response pairs) |
| **Quantization Format** | GGUF `Q4_K_M` (~4.92 GB) via `llama.cpp` |
| **Source Code & UI** | [github.com/Subhans1501/llama3-agentic-dialogue-system](https://github.com/Subhans1501/llama3-agentic-dialogue-system) |

## Evaluation Results

Evaluated inside the full agentic routing framework on a 100-prompt benchmark (50 DailyDialog casual chat prompts + 50 synthetic tool-triggering prompts across math, clock, and Wikipedia retrieval):

- **Accuracy:** `95.00%`
- **Precision (Weighted):** `96.25%`
- **Recall (Weighted):** `95.00%`
- **F1-Score (Weighted):** `95.00%`
- **Average Local Routing Latency:** `0.9s – 2.0s / turn`

## Usage

### Download with Python (`huggingface_hub`)
```python
from huggingface_hub import hf_hub_download

model_path = hf_hub_download(
    repo_id="subhan1501/My-Agent-Brain",
    filename="Llama3-Agent-Q4_K_M.gguf",
    local_dir="models",
)
print("Downloaded to:", model_path)
```

### Run Inside the Full Agentic Dialogue System
```bash
git clone https://github.com/Subhans1501/llama3-agentic-dialogue-system.git
cd llama3-agentic-dialogue-system
pip install -r requirements.txt
python src/utils/download_model.py
streamlit run src/app/app.py
```

## Limitations & Intended Use

- Designed for educational, research, and local privacy-first agentic dialogue workflows.
- Because the model is quantized to 4-bit (`Q4_K_M`), very complex multi-step reasoning may degrade compared to full-precision models.
- Always pair tool execution with safe sandboxing and strict stop-token controls (`User:`, `Human:`, `System:`, `---`).

## Author

Developed by **Subhan Shahid** ([GitHub](https://github.com/Subhans1501)).
