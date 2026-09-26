"""Opt-in conversion of structured communication observations to text."""

from __future__ import annotations

import os
from typing import Any

import numpy as np
import torch


PAPER_INFERENCE_SYSTEM_PROMPT = """
You have the following information:
- x_h: whether you've seen Andrea.
- x_t: time since you last saw them (1 timestep = 0.035 seconds).
- x_l: the egocentric location where you last saw them (3D coordinates relative
to you: x=left-right, y=up-down, z=front-back).
- x_d: the direction they were heading (also a 3D vector).
- x_p: your last 100 steps as 3D points, with your current position being
(0, 0, 0).

Your task:
Tell me if you've seen Andrea, provide only a sentence.
- If you've seen Andrea say, from your perspective, where they were, how far,
and where they were going. Mention the path you came from using directional
words.
- If you haven't seen the person, say so, but still mention the path you are
coming from, using distances and directional words like "I came from 2 meters
right and one behind me" or "I walked from the right".
Use meters (round naturally). Be friendly but concise. Output only the sentence
you'd say - nothing else. No explanations. One sentence. Use directional terms
like "to my left", "behind me", "in front of me", or "to my right". Do not use
vague words like "there" or "over here", or refer to specific rooms or
hallways; you don't have semantics of the environment.

Follow these examples:
"I saw them about 4 meters in front of me and a little to my right; they were
heading to the left. I came from behind me."
"No, I haven't seen them. I came from about 6 meters behind me and half a meter
to my left."

Here are your inputs:
""".strip()

DATA_COLLECTION_SYSTEM_PROMPT = """
You're a humanoid agent standing inside a house. A friendly robot approaches and
asks if you've seen a person.

You will answer only using your own perspective - the robot's position is
unknown, so do not say things like "to your left" or "behind you". Instead,
speak as a human would from their own point of view, using directional terms
like "to my left", "behind me", "in front of me", or "to my right". Do not use
vague words like "there" or "over here", or refer to specific rooms or
hallways; you don't have semantics of the environment.

You have the following information:
- x_h: whether you've seen the person.
- x_t: time since you last saw them (1 timestep = 0.035 seconds).
- x_l: the egocentric location where you last saw them (3D coordinates relative
to you: x=left-right, y=up-down, z=front-back).
- x_d: the direction they were heading (also a 3D vector).
- x_p: your last 100 steps as 3D points, with your current position being
(0, 0, 0).

Your task:
Respond naturally, like you're talking to another person in the room.
- If you've seen the person, say where they were from your perspective, how far,
and where they were going. Mention the path you came from using directional
words.
- If you haven't seen the person, say so, but still mention the path you are
coming from, using distances and directional words like "I came from 2 meters
right and one behind me" or "I walked from the right".
Use meters (round naturally). Be friendly but concise. Output only the sentence
you'd say - nothing else.
""".strip()

DEFAULT_SYSTEM_PROMPT = PAPER_INFERENCE_SYSTEM_PROMPT


def _to_serializable(value: Any) -> Any:
    if isinstance(value, torch.Tensor):
        return value.detach().cpu().tolist()
    if isinstance(value, np.ndarray):
        return value.tolist()
    return value


class CoordinateToTextGenerator:
    """Generate a natural-language communication message through an API."""

    def __init__(
        self,
        api_key_env: str,
        base_url: str,
        model: str,
        max_tokens: int,
        timeout_seconds: float,
        max_retries: int,
        system_prompt: str = DEFAULT_SYSTEM_PROMPT,
        user_prompt_style: str = "paper_inference",
    ) -> None:
        if max_tokens <= 0:
            raise ValueError("LLM max_tokens must be positive.")
        if timeout_seconds <= 0:
            raise ValueError("LLM timeout_seconds must be positive.")
        if max_retries < 0:
            raise ValueError("LLM max_retries cannot be negative.")
        if user_prompt_style not in {"paper_inference", "data_collection"}:
            raise ValueError(
                "LLM user_prompt_style must be 'paper_inference' or "
                "'data_collection'."
            )
        api_key = os.getenv(api_key_env)
        if not api_key:
            raise RuntimeError(
                "LLM communication is enabled, but no API key was found. Set "
                f"the {api_key_env} environment variable."
            )
        try:
            from openai import OpenAI
        except ImportError as error:
            raise ImportError(
                "LLM communication requires the optional 'openai' package."
            ) from error

        self._client = OpenAI(
            api_key=api_key,
            base_url=base_url,
            timeout=timeout_seconds,
            max_retries=max_retries,
        )
        self._model = model
        self._max_tokens = max_tokens
        self._system_prompt = system_prompt
        self._user_prompt_style = user_prompt_style

    def generate(self, communication_info: Any) -> str:
        try:
            has_seen, steps_ago, where_seen, target_direction, trajectory = (
                communication_info
            )
        except (TypeError, ValueError) as error:
            raise ValueError(
                "Expected communication info with x_h, x_t, x_l, x_d, and x_p."
            ) from error

        values = [
            _to_serializable(value)
            for value in (
                has_seen,
                steps_ago,
                where_seen,
                target_direction,
                trajectory,
            )
        ]
        if self._user_prompt_style == "paper_inference":
            user_prompt = (
                f"x_h={values[0]}, x_t={values[1]}, x_l={values[2]}; "
                f"x_d= {values[3]}, x_p={values[4]}"
            )
        else:
            user_prompt = (
                f"x_h: {values[0]}, x_t: {values[1]}, x_l: {values[2]}, "
                f"x_d: {values[3]}, x_p: {values[4]}"
            )
        response = self._client.chat.completions.create(
            model=self._model,
            messages=[
                {"role": "system", "content": self._system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            temperature=0.0,
            max_tokens=self._max_tokens,
        )
        choices = getattr(response, "choices", None)
        if not choices:
            raise RuntimeError("The LLM returned no communication choices.")
        message = getattr(choices[0], "message", None)
        content = getattr(message, "content", None)
        if not content:
            raise RuntimeError("The LLM returned an empty communication message.")
        return content.strip()
