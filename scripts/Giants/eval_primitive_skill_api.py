#!/usr/bin/env python3
"""
Zero-shot PrimitiveSkill (ManiSkill) evaluation for proprietary VLMs via OpenRouter.

All models (GPT-5, GPT-4o, Gemini-2.5 Pro, Gemini-2.5 Flash, Claude-4.5 Sonnet)
go through a single OpenAI-compatible endpoint.

Feed rendered images + task prompt directly. No training, no memory.
Establishes a performance baseline for general-purpose large models on
the PrimitiveSkill suite (AlignTwoCube / PlaceTwoCube / PutAppleInDrawer /
StackThreeCube / SwapTwoCube).

The environment can be instantiated in two ways:
  1. local  : directly build `PrimitiveSkill` locally (requires ManiSkill + GPU)
  2. remote : connect to a running `primitive_skill` RemoteEnv service via HTTP
              (see `atlasva/envs/primitive_skill/serve.py` and
               `scripts/primitive_skill/val_swap_vision_remote.yaml`)

Usage:
    # Local env (needs ManiSkill install and a GPU)
    python eval_primitive_skill_api.py \
        --model gpt-5 --env_id SwapTwoCube \
        --num_seeds <NUM_SEEDS> --seed_start <SEED_START> \
        --max_turns <MAX_TURNS> --output_dir <OUTPUT_DIR>

    # Remote env (recommended; matches val_swap_vision_remote.yaml)
    python eval_primitive_skill_api.py \
        --model gpt-5 --env_id SwapTwoCube \
        --use_remote \
        --base_urls <BASE_URLS> \
        --num_seeds <NUM_SEEDS> --seed_start <SEED_START> \
        --max_turns <MAX_TURNS> --output_dir <OUTPUT_DIR>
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
from typing import Any, Dict, List, Optional

import numpy as np
from PIL import Image
from tqdm import tqdm

SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SCRIPT_DIR.parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from atlasva.envs.primitive_skill.parse import PARSE_FUNC_MAP

OPENROUTER_BASE_URL = "https://openrouter.ai/api/v1"
OPENROUTER_API_KEY = ""


MODEL_REGISTRY = {
    "gpt-5":             "openai/gpt-5",
    "gpt-4o":            "openai/gpt-4o-2024-11-20",
    "o3":                "openai/o3",
    "o3-mini":           "openai/o3-mini",
    "gemini-2.5-pro":    "google/gemini-2.5-pro",
    "gemini-2.5-flash":  "google/gemini-2.5-flash",
    "claude-4.5-sonnet": "anthropic/claude-sonnet-4.5",
}

VALID_ENV_IDS = {
    "AlignTwoCube",
    "PlaceTwoCube",
    "PutAppleInDrawer",
    "StackThreeCube",
    "SwapTwoCube",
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
    client,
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


def _build_env(use_remote: bool, env_config: Dict[str, Any]):
    """Build either a local PrimitiveSkill env or a remote client."""
    if use_remote:
        from atlasva.envs_remote.gym_image_env_client import GymImageEnvClient
        return GymImageEnvClient(env_config)
    from atlasva.envs.primitive_skill.primitive_skill_env import PrimitiveSkill
    return PrimitiveSkill(env_config)


async def _get_system_prompt(env, use_remote: bool) -> str:
    """Retrieve system prompt from env (local) or remote server."""
    if use_remote:
        sp = await env.system_prompt()
        return sp.get("obs_str", "")
    return env._system_prompt()


@dataclass
class EpisodeResult:
    seed: int
    env_id: str = ""
    success: bool = False
    total_reward: float = 0.0
    num_turns: int = 0
    format_correct_turns: int = 0
    action_valid_turns: int = 0
    conversation: List[Dict[str, Any]] = field(default_factory=list)
    error: Optional[str] = None


async def run_episode(
    client,
    api_model: str,
    seed: int,
    env_config: Dict[str, Any],
    use_remote: bool,
    max_turns: int = 4,
    max_actions_per_step: int = 2,
    action_sep: str = "|",
    prompt_format: str = "grounding_worldmodeling",
    max_tokens: int = 1024,
    temperature: float = 0.0,
    save_images: bool = False,
    output_dir: Optional[str] = None,
) -> EpisodeResult:
    result = EpisodeResult(seed=seed, env_id=env_config.get("env_id", ""))
    env = _build_env(use_remote, env_config)
    parse_func = PARSE_FUNC_MAP[prompt_format]
    placeholder = env_config.get("image_placeholder", "<image>")

    try:
        # NOTE: remote env requires reset() first to establish the session
        # before system_prompt() is callable. Local env doesn't care about order.
        obs, _ = await env.reset(seed=seed)
        sys_prompt_str = await _get_system_prompt(env, use_remote)

        conversation: List[Dict] = []

        for turn in range(max_turns):
            obs_text = obs.get("obs_str", "")
            user_content: List[Dict] = []

            if "multi_modal_input" in obs:
                imgs = obs["multi_modal_input"].get(placeholder, [])
                if not imgs and obs["multi_modal_input"]:
                    imgs = list(obs["multi_modal_input"].values())[0]
                img = imgs[0] if imgs else None
                if img is not None:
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
            resp_text = resp_text or ""

            conversation.append({
                "role": "assistant",
                "content": [{"type": "text", "text": resp_text}],
            })
            result.conversation.append({
                "turn": turn,
                "obs": obs_text,
                "response": resp_text,
            })

            parsed = parse_func(
                response=resp_text,
                action_sep=action_sep,
                max_actions=max_actions_per_step,
            )
            if parsed.get("format_correct", False):
                result.format_correct_turns += 1

            obs, reward, done, step_info = await env.step(resp_text)
            result.total_reward += reward
            result.num_turns = turn + 1

            metrics = step_info.get("metrics", {})
            if metrics.get("turn_metrics", {}).get("action_is_valid", False):
                result.action_valid_turns += 1

            if done:
                result.success = bool(
                    step_info.get("success", False)
                    or step_info.get("task_success", False)
                    or metrics.get("traj_metrics", {}).get("success", False)
                )
                break

    except Exception as e:
        result.error = f"{type(e).__name__}: {e}\n{traceback.format_exc()}"
        print(f"[seed={seed}] ERROR: {type(e).__name__}: {e}", file=sys.stderr)
    finally:
        try:
            await env.close()
        except Exception:
            pass

    return result


async def main():
    parser = argparse.ArgumentParser(
        description="Zero-shot PrimitiveSkill eval for proprietary VLMs (via OpenRouter)"
    )
    parser.add_argument("--model", type=str, required=True,
                        help="Model alias (gpt-5, gpt-4o, gemini-2.5-pro, "
                             "gemini-2.5-flash, claude-4.5-sonnet) or full "
                             "OpenRouter model ID (e.g. openai/gpt-5)")
    parser.add_argument("--env_id", type=str, default="SwapTwoCube",
                        choices=sorted(VALID_ENV_IDS))
    parser.add_argument("--num_seeds", type=int, default=256)
    parser.add_argument("--seed_start", type=int, default=40001)
    parser.add_argument("--max_turns", type=int, default=4)
    parser.add_argument("--max_actions_per_step", type=int, default=2)
    parser.add_argument("--action_sep", type=str, default="|")
    parser.add_argument("--prompt_format", type=str, default="grounding_worldmodeling",
                        choices=sorted(PARSE_FUNC_MAP.keys()))
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--max_tokens", type=int, default=1024)
    parser.add_argument("--concurrency", type=int, default=8,
                        help="Max concurrent API calls / env sessions")
    parser.add_argument("--output_dir", type=str, default=None)
    parser.add_argument("--save_images", action="store_true")
    parser.add_argument("--base_url", type=str, default=OPENROUTER_BASE_URL,
                        help="OpenRouter-compatible LLM base URL")
    parser.add_argument("--llm_timeout", type=float, default=120.0,
                        help="Per-request timeout (s) for the LLM call. "
                             "Caps token waste from stalled generations.")
    parser.add_argument("--llm_max_retries", type=int, default=0,
                        help="OpenAI SDK client-side retries on network / 5xx. "
                             "Default 0 to avoid accidentally billing twice.")

    # Remote env options
    parser.add_argument("--use_remote", action="store_true",
                        help="Connect to a remote PrimitiveSkill service "
                             "instead of building ManiSkill locally.")
    parser.add_argument("--base_urls", type=str, nargs="+",
                        default=["http://10.0.2.166:8037",
                                 "http://10.0.2.166:8038",
                                 "http://10.0.2.166:8039"],
                        help="RemoteEnv base URLs (used with --use_remote).")
    parser.add_argument("--remote_timeout", type=float, default=500.0)
    parser.add_argument("--remote_retries", type=int, default=3)
    parser.add_argument("--remote_backoff", type=float, default=2.0)

    # Env config
    parser.add_argument("--workspace_grid_size", type=int, nargs=2, default=[12, 12])
    parser.add_argument("--render_mode", type=str, default="vision",
                        choices=["vision", "text"])

    args = parser.parse_args()

    api_model = MODEL_REGISTRY.get(args.model, args.model)

    if args.output_dir is None:
        safe_name = args.model.replace("/", "_").replace(" ", "_")
        args.output_dir = str(
            PROJECT_ROOT / "exps" / "giants" /
            f"primitive_skill_{args.env_id.lower()}_{safe_name}"
        )
    Path(args.output_dir).mkdir(parents=True, exist_ok=True)

    import openai

    api_key = OPENROUTER_API_KEY or os.environ.get("OPENROUTER_API_KEY", "")
    if not api_key:
        sys.exit("ERROR: Please set OPENROUTER_API_KEY (in script or env var).")

    client = openai.AsyncOpenAI(
        base_url=args.base_url,
        api_key=api_key,
        timeout=args.llm_timeout,
        max_retries=args.llm_max_retries,
    )

    env_config: Dict[str, Any] = {
        "env_name": "primitive_skill",
        "env_id": args.env_id,
        "render_mode": args.render_mode,
        "max_actions_per_step": args.max_actions_per_step,
        "action_sep": args.action_sep,
        "workspace_grid_size": tuple(args.workspace_grid_size),
        "prompt_format": args.prompt_format,
    }

    if args.use_remote:
        env_config.update({
            "base_urls": args.base_urls,
            "timeout": args.remote_timeout,
            "retries": args.remote_retries,
            "backoff": args.remote_backoff,
        })

    seeds = list(range(args.seed_start, args.seed_start + args.num_seeds))
    semaphore = asyncio.Semaphore(args.concurrency)

    async def run_with_sem(seed: int) -> EpisodeResult:
        async with semaphore:
            return await run_episode(
                client=client,
                api_model=api_model,
                seed=seed,
                env_config=env_config,
                use_remote=args.use_remote,
                max_turns=args.max_turns,
                max_actions_per_step=args.max_actions_per_step,
                action_sep=args.action_sep,
                prompt_format=args.prompt_format,
                max_tokens=args.max_tokens,
                temperature=args.temperature,
                save_images=args.save_images,
                output_dir=args.output_dir,
            )

    print(f"{'=' * 64}")
    print(f"  PrimitiveSkill Zero-Shot Eval (OpenRouter)")
    print(f"  Env:        {args.env_id}  ({'remote' if args.use_remote else 'local'})")
    print(f"  Model:      {args.model}  ->  {api_model}")
    print(f"  Seeds:      {args.seed_start} .. {args.seed_start + args.num_seeds - 1}")
    print(f"  Max turns:  {args.max_turns} | Concurrency: {args.concurrency}")
    print(f"  Prompt fmt: {args.prompt_format}")
    print(f"  LLM URL:    {args.base_url}")
    if args.use_remote:
        print(f"  Env URLs:   {args.base_urls}")
    print(f"  Output:     {args.output_dir}")
    print(f"{'=' * 64}")

    tasks = [run_with_sem(s) for s in seeds]
    results: List[EpisodeResult] = []
    for coro in tqdm(asyncio.as_completed(tasks), total=len(tasks), desc="Episodes"):
        r = await coro
        results.append(r)

    results.sort(key=lambda r: r.seed)

    n = len(results)
    successes = sum(1 for r in results if r.success)
    errors = sum(1 for r in results if r.error)
    avg_reward = float(np.mean([r.total_reward for r in results])) if n else 0.0
    avg_turns = float(np.mean([r.num_turns for r in results])) if n else 0.0
    total_turns = sum(r.num_turns for r in results)
    format_correct = sum(r.format_correct_turns for r in results)
    action_valid = sum(r.action_valid_turns for r in results)

    summary = {
        "model": args.model,
        "api_model": api_model,
        "env_id": args.env_id,
        "provider": "openrouter",
        "base_url": args.base_url,
        "use_remote": args.use_remote,
        "num_episodes": n,
        "success_rate": successes / n if n else 0.0,
        "successes": successes,
        "errors": errors,
        "avg_reward": avg_reward,
        "avg_turns": avg_turns,
        "format_correct_rate": format_correct / total_turns if total_turns else 0.0,
        "action_valid_rate": action_valid / total_turns if total_turns else 0.0,
        "env_config": {
            k: (list(v) if isinstance(v, tuple) else v)
            for k, v in env_config.items()
        },
        "args": vars(args),
    }

    print(f"\n{'=' * 64}")
    print(f"  Results for {args.model} on {args.env_id}")
    print(f"  Success rate:           {summary['success_rate']:.2%} ({successes}/{n})")
    print(f"  Avg reward:             {summary['avg_reward']:.4f}")
    print(f"  Avg turns:              {summary['avg_turns']:.2f}")
    print(f"  Format correct rate:    {summary['format_correct_rate']:.2%}")
    print(f"  Action valid rate:      {summary['action_valid_rate']:.2%}")
    print(f"  Errors:                 {errors}")
    print(f"{'=' * 64}")

    summary_path = Path(args.output_dir) / "summary.json"
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)

    details_path = Path(args.output_dir) / "episodes.jsonl"
    with open(details_path, "w", encoding="utf-8") as f:
        for r in results:
            f.write(json.dumps(asdict(r), ensure_ascii=False) + "\n")

    print(f"\nSaved summary  -> {summary_path}")
    print(f"Saved episodes -> {details_path}")


if __name__ == "__main__":
    asyncio.run(main())
