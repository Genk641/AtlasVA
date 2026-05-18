import re
import numpy as np
from typing import Dict, List, Optional, Tuple
from PIL import Image


def parse_free_think(response: str, action_sep: str = ",", max_actions: int = 3) -> Dict:
    """
    Parse free_think format response: <think>...</think><answer>...</answer>

    Args:
        response: Raw LLM response string
        action_sep: Separator between actions
        max_actions: Maximum number of actions to extract

    Returns:
        Dict containing parsed components and validation info
    """
    # Pattern to match <think>...</think><answer>...</answer>
    pattern = r'<think>(.*?)</think>\s*<answer>(.*?)</answer>'
    match = re.search(pattern, response, re.DOTALL)

    format_correct = match is not None

    if not match:
        think_content = ""
        action_content = ""
        actions = []
    else:
        think_content = match.group(1).strip()
        action_content = match.group(2).strip()

        # Split actions by separator and clean them
        actions = [action.strip().lower() for action in action_content.split(action_sep) if action.strip()]

        # Limit to max_actions
        if len(actions) > max_actions:
            actions = actions[:max_actions]
            action_content = action_sep.join(actions)

    # Reconstruct formatted response
    llm_response = f"<think>{think_content}</think><answer>{action_content}</answer>"

    return {
        "llm_raw_response": response,
        "llm_response": llm_response,
        "think_content": think_content,
        "action_content": action_content,
        "actions": actions,
        "format_correct": format_correct,
    }


def parse_wm(response: str, action_sep: str = ",", max_actions: int = 3) -> Dict:
    """
    Parse wm format response:
    <observation>...</observation>
    <think>...</think>
    <answer>...</answer>
    <prediction>...</prediction>
    """
    pattern = (
        r'<observation>(.*?)</observation>\s*'
        r'<think>(.*?)</think>\s*'
        r'<answer>(.*?)</answer>\s*'
        r'<prediction>(.*?)</prediction>'
    )

    match = re.search(pattern, response, re.DOTALL)
    format_correct = match is not None

    if not match:
        observation_content = ""
        think_content = ""
        prediction_content = ""
        action_content = ""
        actions: List[str] = []
    else:
        observation_content = match.group(1).strip()
        think_content = match.group(2).strip()
        action_content = match.group(3).strip()
        prediction_content = match.group(4).strip()

        # Parse actions
        actions = [
            action.strip().lower()
            for action in action_content.split(action_sep)
            if action.strip()
        ]

        # Limit number of actions
        if len(actions) > max_actions:
            actions = actions[:max_actions]
            action_content = action_sep.join(actions)

    # Reconstruct formatted response (canonical)
    llm_response = (
        f"<observation>{observation_content}</observation>"
        f"<think>{think_content}</think>"
        f"<answer>{action_content}</answer>"
        f"<prediction>{prediction_content}</prediction>"
    )

    # For backward-compat with old keys: treat think as reasoning
    reasoning_content = think_content

    return {
        "llm_raw_response": response,
        "llm_response": llm_response,
        "observation_content": observation_content,
        "think_content": think_content,
        "reasoning_content": reasoning_content,
        "prediction_content": prediction_content,
        "action_content": action_content,
        "actions": actions,
        "format_correct": format_correct,
    }


def parse_response(response: str, prompt_format: str = "free_think", action_sep: str = ",", max_actions: int = 3) -> Dict:
    """Parse LLM response based on the specified prompt format"""
    if prompt_format == "free_think":
        return parse_free_think(response, action_sep, max_actions)
    elif prompt_format == "wm":
        return parse_wm(response, action_sep, max_actions)
    else:
        raise ValueError(f"Unknown prompt format: {prompt_format}")


def numpy_to_pil(numpy_array: np.ndarray) -> Image.Image:
    """Convert numpy (H, W, 3) to PIL.Image in RGB."""
    if numpy_array.shape[-1] == 3:
        return Image.fromarray(numpy_array.astype(np.uint8), mode="RGB")
    raise ValueError(f"Unsupported channels: {numpy_array.shape[-1]}. Expected 3 (RGB).")


def shortest_path_length(board: np.ndarray) -> int:
    """Return BFS shortest path length from S to G, or -1 if unreachable."""
    from collections import deque

    nrow, ncol = board.shape
    start = goal = None
    for i in range(nrow):
        for j in range(ncol):
            if board[i, j] == "S":
                start = (i, j)
            elif board[i, j] == "G":
                goal = (i, j)

    if start is None or goal is None:
        return -1

    visited = {start}
    queue = deque([(start, 0)])
    directions = [(0, 1), (0, -1), (1, 0), (-1, 0)]

    while queue:
        (r, c), dist = queue.popleft()
        if (r, c) == goal:
            return dist
        for dr, dc in directions:
            nr, nc = r + dr, c + dc
            if (0 <= nr < nrow and 0 <= nc < ncol
                    and (nr, nc) not in visited
                    and board[nr, nc] != "H"):
                visited.add((nr, nc))
                queue.append(((nr, nc), dist + 1))
    return -1


def generate_random_map(
    size: int = 8,
    p: float = 0.8,
    seed: Optional[int] = None,
    min_path_length: Optional[Tuple[int, int]] = None,
    max_tries: int = 5000,
) -> List[str]:
    """
    Generate a random valid FrozenLake map with random start and goal.

    Args:
        size: Size of the map (size x size)
        p: Probability that a tile is frozen (not a hole)
        seed: Random seed for reproducibility
        min_path_length: (min, max) shortest path length filter; None to skip
        max_tries: Max attempts when min_path_length is set

    Returns:
        List of strings representing the map
    """
    rng = np.random.default_rng(seed)

    best_map = None
    best_dist = 0

    for _try in range(max_tries):
        random_map = rng.choice(["F", "H"], size=(size, size), p=[p, 1 - p])
        start_r, start_c = rng.integers(size, size=2)
        goal_r, goal_c = rng.integers(size, size=2)
        if (start_r, start_c) == (goal_r, goal_c):
            continue
        random_map[start_r, start_c] = "S"
        random_map[goal_r, goal_c] = "G"

        dist = shortest_path_length(random_map)
        if dist < 0:
            continue

        if min_path_length is None:
            return ["".join(row) for row in random_map]

        lo, hi = min_path_length
        if lo <= dist <= hi:
            return ["".join(row) for row in random_map]

        if dist > best_dist:
            best_dist = dist
            best_map = random_map.copy()

    if best_map is not None:
        return ["".join(row) for row in best_map]

    # Absolute fallback: generate any valid map without path constraint
    while True:
        random_map = rng.choice(["F", "H"], size=(size, size), p=[p, 1 - p])
        start_r, start_c = rng.integers(size, size=2)
        goal_r, goal_c = rng.integers(size, size=2)
        if (start_r, start_c) == (goal_r, goal_c):
            continue
        random_map[start_r, start_c] = "S"
        random_map[goal_r, goal_c] = "G"
        if shortest_path_length(random_map) > 0:
            return ["".join(row) for row in random_map]


def is_valid(board: np.ndarray) -> bool:
    """Check if there is a valid path from start (S) to goal (G)."""
    return shortest_path_length(board) > 0
