"""
Response parsing and reward utilities for the navigation environment.

Formats:
 - free_think: <think>...</think><answer>...</answer>
 - wm: <observation>...</observation><think>...</think><answer>...</answer><prediction>...</prediction>
 - no_think: <answer>...</answer>
 - eval_mode: only requires <answer>...</answer> (everything else optional, lenient)
"""

from __future__ import annotations

import re
from typing import Any, Dict, List


_PARSE_PATTERNS = {
    "free_think": r"<think>(.*?)</think>\s*<answer>(.*?)</answer>",
    "wm": (
        r"<observation>(.*?)</observation>\s*"
        r"<think>(.*?)</think>\s*"
        r"<answer>(.*?)</answer>\s*"
        r"<prediction>(.*?)</prediction>"
    ),
    "no_think": r"^\s*<answer>(.*?)</answer>\s*$",
    "eval_mode": r"<answer>(.*?)</answer>",
}


def parse_response(
    response: str,
    prompt_format: str = "free_think",
    action_sep: str = "|",
    max_actions: int = 5,
) -> Dict[str, Any]:
    """Parse an LLM response and extract actions.

    Returns dict with keys:
      llm_raw_response, actions, format_correct,
      and optional think/observation/prediction text.
    """
    result: Dict[str, Any] = {"llm_raw_response": response, "actions": [], "format_correct": False}

    pattern = _PARSE_PATTERNS.get(prompt_format)
    if pattern is None:
        raise ValueError(f"Unknown prompt_format: {prompt_format}")
    match = re.search(pattern, response, re.DOTALL)
    if not match:
        return result

    if prompt_format == "free_think":
        result["think"] = match.group(1).strip()
        action_text = match.group(2).strip()
    elif prompt_format == "wm":
        result["observation"] = match.group(1).strip()
        result["think"] = match.group(2).strip()
        action_text = match.group(3).strip()
        result["prediction"] = match.group(4).strip()
    else:
        action_text = match.group(1).strip()

    result["format_correct"] = True
    actions = [a.strip().lower() for a in action_text.split(action_sep) if a.strip()][:max_actions]
    result["actions"] = actions
    return result


def compute_reward(
    parsed: Dict[str, Any],
    valid_actions: List[str],
    success: bool,
    format_reward: float = 0.5,
    per_turn_format_reward: float = 0.0,
    success_reward: float = 10.0,
    is_format_correct_so_far: bool = True,
) -> float:
    """Compute step reward.

    - per_turn_format_reward: given every step if format is correct this turn
    - format_reward: given at episode end only if ALL turns had correct format
    - success_reward: given when goal is reached
    """
    reward = 0.0

    if parsed["format_correct"] and valid_actions:
        reward += per_turn_format_reward

    if success:
        reward += success_reward
        if is_format_correct_so_far and parsed["format_correct"]:
            reward += format_reward

    return reward
