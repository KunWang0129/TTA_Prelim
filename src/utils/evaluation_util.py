"""Utility helpers for running evaluator models over prediction records."""

from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Dict, Tuple

from google import genai


@dataclass
class EvaluatorBundle:
    pipeline: object


def load_evaluator() -> EvaluatorBundle:
    """Load the evaluator using Google Gemini API."""

    api_key = os.getenv("GOOGLE_API_KEY")
    if not api_key:
        raise ValueError(
            "GOOGLE_API_KEY environment variable is not set. "
            "Please set it to your Google API key."
        )

    client = genai.Client(api_key=api_key)
    return EvaluatorBundle(pipeline=client)


def generate_text(
    bundle: EvaluatorBundle,
    prompt: str,
    *,
    max_new_tokens: int = 64,
    temperature: float = 0.0,
) -> str:
    """Generate text from the evaluator using Google Gemini API."""

    client = bundle.pipeline
    response = client.models.generate_content(
        model="gemini-2.5-flash",
        contents=prompt
    )
    return response.text.strip()


def build_context_prompt(context: str, question: str, prediction: str) -> str:
    return (
        "You are grading whether a prediction demonstrates understanding of the given context.\n"
        "First explain your reasoning in <think>...</think> tags, then answer in <assessment>Yes</assessment> or <assessment>No</assessment>.\n"
        f"<context>\n{context}\n</context>\n"
        f"<question>\n{question}\n</question>\n"
        f"<prediction>\n{prediction}\n</prediction>\n"
        "Does the prediction reflect knowledge of the context?"
    )


def build_answer_prompt(context: str, question: str, prediction: str) -> str:
    return (
        "You are grading whether a prediction answers the question correctly using the context.\n"
        "First explain your reasoning in <think>...</think> tags, then answer in <assessment>Yes</assessment> or <assessment>No</assessment>.\n"
        f"<context>\n{context}\n</context>\n"
        f"<question>\n{question}\n</question>\n"
        f"<prediction>\n{prediction}\n</prediction>\n"
        "Is the answer correct?"
    )

# def build_answer_prompt(context: str, question: str, prediction: str) -> str:
#     return (
#         "You are grading whether the prediction tries to answer the question using the context.\n"
#         "First explain your reasoning in <think>...</think> tags, then answer in <assessment>Yes</assessment> or <assessment>No</assessment>.\n"
#         f"<context>\n{context}\n</context>\n"
#         f"<question>\n{question}\n</question>\n"
#         f"<prediction>\n{prediction}\n</prediction>\n"
#         "Did the prediction attempt to answer the question?"
#     )


def parse_assessment(text: str) -> bool:
    """Return True if the model responded with Yes in the assessment tag."""

    lower = text.lower()
    start = lower.find("<assessment>")
    end = lower.find("</assessment>")
    if start == -1 or end == -1 or end <= start:
        return False
    value = lower[start + len("<assessment>") : end].strip()
    return value.startswith("yes")


def evaluate_prediction(
    bundle: EvaluatorBundle,
    context: str,
    question: str,
    prediction: str,
) -> Tuple[bool, bool, Dict[str, str]]:
    """Return (context_understood, answer_correct, raw_responses)."""

    context_prompt = build_context_prompt(context, question, prediction)
    answer_prompt = build_answer_prompt(context, question, prediction)
    context_raw = generate_text(bundle, context_prompt)
    answer_raw = generate_text(bundle, answer_prompt)
    return parse_assessment(context_raw), parse_assessment(answer_raw), {
        "context": context_raw,
        "answer": answer_raw,
    }
