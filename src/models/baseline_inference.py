"""Baseline Conversational Model (DialoGPT-small).

Provides a passive, sequence-to-sequence conversational baseline relying solely
on pre-trained weights—with no persistent vector memory or external tools—for
qualitative comparison against the Llama-3 Agentic Dialogue System.
"""

from __future__ import annotations

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer


def chat_with_baseline(model_name: str = "microsoft/DialoGPT-small") -> None:
    """Run an interactive CLI chat session with the DialoGPT baseline."""
    print(f"Loading baseline model ({model_name})...")
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForCausalLM.from_pretrained(model_name)

    print("\n" + "=" * 54)
    print("DialoGPT Baseline Chat Initiated!")
    print("Type 'quit' or 'exit' to end the session.")
    print("Note: Static weights only — no persistent memory or tools.")
    print("=" * 54 + "\n")

    chat_history_ids = None
    step = 0

    while True:
        user_input = input(">> You: ").strip()
        if not user_input:
            continue
        if user_input.lower() in {"quit", "exit"}:
            print("Ending chat. See you next time!")
            break

        new_user_input_ids = tokenizer.encode(
            user_input + tokenizer.eos_token,
            return_tensors="pt",
        )

        if step > 0 and chat_history_ids is not None:
            bot_input_ids = torch.cat([chat_history_ids, new_user_input_ids], dim=-1)
        else:
            bot_input_ids = new_user_input_ids

        chat_history_ids = model.generate(
            bot_input_ids,
            max_length=1000,
            pad_token_id=tokenizer.eos_token_id,
        )

        response = tokenizer.decode(
            chat_history_ids[:, bot_input_ids.shape[-1] :][0],
            skip_special_tokens=True,
        )
        print(f"DialoGPT: {response}")
        step += 1


if __name__ == "__main__":
    chat_with_baseline()
