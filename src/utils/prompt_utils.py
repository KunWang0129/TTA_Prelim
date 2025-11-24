"""Prompt formatting helpers for model-family specific templates."""

from __future__ import annotations

from typing import Dict, Optional


def format_alpaca_prompt(text: str, system_message: Optional[str] = None) -> str:
    """Format a user prompt using the Alpaca instruction template."""
    cleaned_text = text.strip()
    if not cleaned_text:
        raise ValueError("Prompt text is empty after stripping whitespace.")

    prefix = ""
    if system_message:
        prefix = f"{system_message.rstrip()}\n\n"

    return f"{prefix}### Instruction:\n{cleaned_text}\n\n### Response:\n"


def _format_llama3_prompt(text: str, system_message: Optional[str] = None) -> str:
    cleaned_text = text.strip()
    if not cleaned_text:
        raise ValueError("Prompt text is empty after stripping whitespace.")

    formatted = "<bos_token>"
    if system_message:
        formatted += (
            "<|start_header_id|>system<|end_header_id|>\n\n"
            f"{system_message}<|eot_id|>"
        )

    formatted += (
        "<|start_header_id|>user<|end_header_id|>\n\n"
        f"{cleaned_text}<|eot_id|>"
        "<|start_header_id|>assistant<|end_header_id|>\n\n"
    )
    return formatted


def _format_gemma_prompt(text: str, system_message: Optional[str] = None) -> str:
    cleaned_text = text.strip()
    if not cleaned_text:
        raise ValueError("Prompt text is empty after stripping whitespace.")

    formatted = "<bos_token>"
    if system_message:
        formatted += f"{system_message.rstrip()}\n\n"

    formatted += (
        "<start_of_turn>user\n"
        f"{cleaned_text}<end_of_turn>\n"
        "<start_of_turn>model\n"
    )
    return formatted


def _format_qwen_prompt(text: str, system_message: Optional[str] = None) -> str:
    cleaned_text = text.strip()
    if not cleaned_text:
        raise ValueError("Prompt text is empty after stripping whitespace.")

    formatted = ""
    if system_message:
        formatted += (
            "<|im_start|>system\n"
            f"{system_message}<|im_end|>\n"
        )

    formatted += (
        "<|im_start|>user\n"
        f"{cleaned_text}<|im_end|>\n"
        "<|im_start|>assistant\n"
    )
    return formatted


def _format_zephyr_prompt(text: str, system_message: Optional[str] = None) -> str:
    cleaned_text = text.strip()
    if not cleaned_text:
        raise ValueError("Prompt text is empty after stripping whitespace.")

    # Use default system message if none provided
    if system_message is None:
        system_message = "You are Zephyr, a helpful assistant."

    formatted = (
        "<|system|>\n"
        f"{system_message}\n"
        "<|user|>\n"
        f"{cleaned_text}\n"
        "<|assistant|>\n"
    )
    return formatted


PROMPT_BUILDERS = {
    "fla": format_alpaca_prompt,
    "llama": _format_llama3_prompt,
    "gemma": _format_gemma_prompt,
    "qwen": _format_qwen_prompt,
    "nope": _format_zephyr_prompt,
}


def format_prompt(
    model_family: str,
    user_content: str,
    system_message: Optional[str] = None,
) -> str:
    """Format a single user message for the specified model family."""
    family_key = model_family.lower()
    if family_key not in PROMPT_BUILDERS:
        raise ValueError(
            f"Unsupported model family '{model_family}'. "
            f"Supported families: {sorted(PROMPT_BUILDERS.keys())}"
        )
    builder = PROMPT_BUILDERS[family_key]
    return builder(user_content, system_message)


def build_context_question_prompts(
    model_family: str,
    context: str,
    question: str,
    system_message: Optional[str] = None,
) -> Dict[str, str]:
    """Build prompts for context+question and question-only inputs."""
    context_clean = context.strip()
    question_clean = question.strip()
    if not question_clean:
        raise ValueError("Question text is empty after stripping whitespace.")

    combined_parts = [part for part in (context_clean, question_clean) if part]
    combined_instruction = " ".join(combined_parts) if combined_parts else question_clean

    combined_prompt = format_prompt(
        model_family=model_family,
        user_content=combined_instruction,
        system_message=system_message,
    )
    question_prompt = format_prompt(
        model_family=model_family,
        user_content=question_clean,
        system_message=system_message,
    )
    return {
        "combined_prompt": combined_prompt,
        "question_prompt": question_prompt,
    }


__all__ = [
    "build_context_question_prompts",
    "format_alpaca_prompt",
    "format_prompt",
]

