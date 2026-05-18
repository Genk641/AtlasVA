#!/usr/bin/env python3
"""
Zero-shot Sokoban evaluation for proprietary VLMs via OpenRouter.
All models (GPT-5, GPT-4o, Gemini-2.5 Pro, Gemini-3 Flash, Claude-4.5 Sonnet)
go through a single OpenAI-compatible endpoint.

Feed game screenshots + task prompt directly — no training, no memory.
Establishes a performance baseline for general-purpose large models.

Usage:
    python eval_sokoban_api.py \
        --model openai/gpt-5 \
        --num_seeds 256 --seed_start 10001 \
        --max_turns 5 --output_dir results/gpt5
"""

import argparse
import asyncio
import base64
import io
import json
import os
import sys
import traceback
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from PIL import Image
from tqdm import tqdm

# ---------------------------------------------------------------------------
# Add project root to path so we can import the Sokoban environment
# ---------------------------------------------------------------------------
SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SCRIPT_DIR.parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from atlasva.envs.sokoban.sokoban_env import Sokoban
from atlasva.envs.sokoban.utils.prompt import (
    action_template,
    format_prompt,
    init_observation_template,
    system_prompt,
)
from atlasva.envs.sokoban.utils.utils import parse_response

# ===================== OpenRouter (OpenAI-compatible) =======================

OPENROUTER_BASE_URL = "https://openrouter.ai/api/v1"
OPENROUTER_API_KEY = ""


MODEL_REGISTRY = {
    "gpt-5":             "openai/gpt-5",
    "gpt-4o":            "openai/gpt-4o-2024-11-20",
    "gemini-2.5-pro":    "google/gemini-2.5-pro",
    "gemini-2.5-flash":    "google/gemini-2.5-flash",
    "claude-4.5-sonnet": "anthropic/claude-sonnet-4.5",
}


def _pil_to_base64(img: Image.Image, fmt: str = "PNG") -> str:
    buf = io.BytesIO()
    img.save(buf, format=fmt)
    return base64.b64encode(buf.getvalue()).decode("utf-8")


def _build_openai_messages(
    system_msg: str, conversation: List[Dict]
) -> List[Dict]:
    """Convert internal conversation format to OpenAI chat messages."""
    api_msgs: List[Dict] = [{"role": "system", "content": system_msg}]
    for m in conversation:
        parts: List[Dict] = []
        for c in m["content"]:
            if c["type"] == "text":
                parts.append({"type": "text", "text": c["text"]})
            elif c["type"] == "image":
                b64 = _pil_to_base64(c["image"])
                parts.append({
                    "type": "image_url",
                    "image_url": {
                        "url": f"data:image/png;base64,{b64}",
                        "detail": "high",
                    },
                })
        api_msgs.append({"role": m["role"], "content": parts})
    return api_msgs


async def call_openrouter(
    client,  # openai.AsyncOpenAI
    model: str,
    system_msg: str,
    messages: List[Dict],
    max_tokens: int = 512,
    temperature: float = 0.0,
) -> str:
    api_messages = _build_openai_messages(system_msg, messages)
    resp = await client.chat.completions.create(
        model=model,
        messages=api_messages,
        max_tokens=max_tokens,
        temperature=temperature,
    )
    return resp.choices[0].message.content


# ===================== Episode Runner ======================================

@dataclass
class EpisodeResult:
    seed: int
    success: bool = False
    total_reward: float = 0.0
    num_turns: int = 0
    format_correct_turns: int = 0
    effective_action_turns: int = 0
    conversation: List[Dict[str, str]] = field(default_factory=list)
    error: Optional[str] = None


async def run_episode(
    client,
    api_model: str,
    seed: int,
    env_config: Dict[str, Any],
    max_turns: int = 5,
    max_actions_per_step: int = 3,
    action_sep: str = ",",
    prompt_format: str = "free_think",
    max_tokens: int = 512,
    temperature: float = 0.0,
    save_images: bool = False,
    output_dir: Optional[str] = None,
) -> EpisodeResult:
    result = EpisodeResult(seed=seed)
    env = Sokoban(env_config)

    try:
        sys_prompt_str = env.get_system_prompt()
        obs, info = await env.reset(seed=seed)

        conversation: List[Dict] = []

        for turn in range(max_turns):
            obs_text = obs["obs_str"]
            user_content: List[Dict] = []

            if "multi_modal_input" in obs:
                placeholder = env.config.image_placeholder
                img = obs["multi_modal_input"][placeholder][0]
                if save_images and output_dir:
                    img_dir = Path(output_dir) / "images" / str(seed)
                    img_dir.mkdir(parents=True, exist_ok=True)
                    img.save(img_dir / f"turn_{turn}.png")
                obs_text_clean = obs_text.replace(placeholder, "").strip()
                if obs_text_clean:
                    user_content.append({"type": "text", "text": obs_text_clean})
                user_content.append({"type": "image", "image": img})
            else:
                user_content.append({"type": "text", "text": obs_text})

            conversation.append({"role": "user", "content": user_content})

            resp_text = await call_openrouter(
                client=client,
                model=api_model,
                system_msg=sys_prompt_str,
                messages=conversation,
                max_tokens=max_tokens,
                temperature=temperature,
            )

            conversation.append({
                "role": "assistant",
                "content": [{"type": "text", "text": resp_text}],
            })
            result.conversation.append({
                "turn": turn, "obs": obs_text, "response": resp_text,
            })

            parsed = parse_response(
                response=resp_text,
                action_sep=action_sep,
                max_actions=max_actions_per_step,
                prompt_format=prompt_format,
            )
            if parsed.get("format_correct", False):
                result.format_correct_turns += 1

            obs, reward, done, step_info = await env.step(resp_text)
            result.total_reward += reward
            result.num_turns = turn + 1

            metrics = step_info.get("metrics", {})
            if metrics.get("turn_metrics", {}).get("action_is_effective", False):
                result.effective_action_turns += 1

            if done:
                result.success = step_info.get("success", False)
                break

    except Exception as e:
        result.error = f"{type(e).__name__}: {e}\n{traceback.format_exc()}"
    finally:
        await env.close()

    return result


# ===================== Main ================================================

async def main():
    parser = argparse.ArgumentParser(
        description="Zero-shot Sokoban eval for proprietary VLMs (via OpenRouter)"
    )
    parser.add_argument("--model", type=str, required=True,
                        help="Model alias (gpt-5, gpt-4o, gemini-2.5-pro, "
                             "gemini-3-flash, claude-4.5-sonnet) or full "
                             "OpenRouter model ID (e.g. openai/gpt-4o)")
    parser.add_argument("--num_seeds", type=int, default=256)
    parser.add_argument("--seed_start", type=int, default=10001)
    parser.add_argument("--max_turns", type=int, default=5)
    parser.add_argument("--max_actions_per_step", type=int, default=3)
    parser.add_argument("--prompt_format", type=str, default="free_think",
                        choices=["free_think", "wm", "free_wm"])
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--max_tokens", type=int, default=512)
    parser.add_argument("--concurrency", type=int, default=8,
                        help="Max concurrent API calls")
    parser.add_argument("--output_dir", type=str, default=None)
    parser.add_argument("--save_images", action="store_true")
    parser.add_argument("--base_url", type=str, default=OPENROUTER_BASE_URL,
                        help="Override API base URL (default: OpenRouter)")

    # Env config
    parser.add_argument("--dim_room", type=int, nargs=2, default=[6, 6])
    parser.add_argument("--num_boxes", type=int, default=1)
    parser.add_argument("--min_solution_steps", type=int, nargs=2, default=[1, 5])

    args = parser.parse_args()

    # Resolve short alias -> OpenRouter model ID
    api_model = MODEL_REGISTRY.get(args.model, args.model)

    if args.output_dir is None:
        safe_name = args.model.replace("/", "_").replace(" ", "_")
        args.output_dir = str(PROJECT_ROOT / "exps" / "giants" / f"sokoban_{safe_name}")
    Path(args.output_dir).mkdir(parents=True, exist_ok=True)

    # Single OpenAI-compatible client for all models
    import openai

    api_key = OPENROUTER_API_KEY or os.environ.get("OPENROUTER_API_KEY", "")
    if not api_key:
        sys.exit("ERROR: Please set OPENROUTER_API_KEY (in script or env var).")

    client = openai.AsyncOpenAI(
        base_url=args.base_url,
        api_key=api_key,
    )

    env_config = {
        "render_mode": "vision",
        "dim_room": tuple(args.dim_room),
        "num_boxes": args.num_boxes,
        "max_actions_per_step": args.max_actions_per_step,
        "action_sep": ",",
        "min_solution_steps": tuple(args.min_solution_steps),
        "prompt_format": args.prompt_format,
    }

    seeds = list(range(args.seed_start, args.seed_start + args.num_seeds))
    semaphore = asyncio.Semaphore(args.concurrency)

    async def run_with_sem(seed: int) -> EpisodeResult:
        async with semaphore:
            return await run_episode(
                client=client,
                api_model=api_model,
                seed=seed,
                env_config=env_config,
                max_turns=args.max_turns,
                max_actions_per_step=args.max_actions_per_step,
                prompt_format=args.prompt_format,
                max_tokens=args.max_tokens,
                temperature=args.temperature,
                save_images=args.save_images,
                output_dir=args.output_dir,
            )

    print(f"{'=' * 60}")
    print(f"  Sokoban Zero-Shot Eval (OpenRouter)")
    print(f"  Model: {args.model}  ->  {api_model}")
    print(f"  Seeds: {args.seed_start} .. {args.seed_start + args.num_seeds - 1}")
    print(f"  Max turns: {args.max_turns}  |  Concurrency: {args.concurrency}")
    print(f"  Base URL: {args.base_url}")
    print(f"  Output: {args.output_dir}")
    print(f"{'=' * 60}")

    tasks = [run_with_sem(s) for s in seeds]
    results: List[EpisodeResult] = []
    for coro in tqdm(asyncio.as_completed(tasks), total=len(tasks), desc="Episodes"):
        r = await coro
        results.append(r)

    results.sort(key=lambda r: r.seed)

    # ---- Aggregate metrics ----
    n = len(results)
    successes = sum(1 for r in results if r.success)
    errors = sum(1 for r in results if r.error)
    avg_reward = np.mean([r.total_reward for r in results])
    avg_turns = np.mean([r.num_turns for r in results])
    total_turns = sum(r.num_turns for r in results)
    format_correct = sum(r.format_correct_turns for r in results)
    effective = sum(r.effective_action_turns for r in results)

    summary = {
        "model": args.model,
        "api_model": api_model,
        "provider": "openrouter",
        "base_url": args.base_url,
        "num_episodes": n,
        "success_rate": successes / n if n else 0,
        "successes": successes,
        "errors": errors,
        "avg_reward": float(avg_reward),
        "avg_turns": float(avg_turns),
        "format_correct_rate": format_correct / total_turns if total_turns else 0,
        "effective_action_rate": effective / total_turns if total_turns else 0,
        "env_config": env_config,
        "args": vars(args),
    }

    print(f"\n{'=' * 60}")
    print(f"  Results for {args.model}")
    print(f"  Success rate:           {summary['success_rate']:.2%} ({successes}/{n})")
    print(f"  Avg reward:             {summary['avg_reward']:.4f}")
    print(f"  Avg turns:              {summary['avg_turns']:.2f}")
    print(f"  Format correct rate:    {summary['format_correct_rate']:.2%}")
    print(f"  Effective action rate:  {summary['effective_action_rate']:.2%}")
    print(f"  Errors:                 {errors}")
    print(f"{'=' * 60}")

    summary_path = Path(args.output_dir) / "summary.json"
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)

    details_path = Path(args.output_dir) / "episodes.jsonl"
    with open(details_path, "w", encoding="utf-8") as f:
        for r in results:
            d = asdict(r)
            f.write(json.dumps(d, ensure_ascii=False) + "\n")

    print(f"\nSaved summary  -> {summary_path}")
    print(f"Saved episodes -> {details_path}")


if __name__ == "__main__":
    asyncio.run(main())
