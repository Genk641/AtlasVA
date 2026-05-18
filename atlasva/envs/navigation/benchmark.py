"""
Benchmark: async multi-client stress test for the Navigation remote service.

Usage:
    python -m atlasva.envs.navigation.benchmark \
        --base_url http://localhost:8000 \
        --num_rounds 10 \
        --num_clients 64 \
        --num_steps 5
"""

from __future__ import annotations

import asyncio
import logging
import random
import time
from dataclasses import dataclass, field
from typing import List

import fire

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
LOGGER = logging.getLogger("benchmark")

VALID_ACTIONS = [
    "move_forward", "move_backward", "move_right", "move_left",
    "turn_right", "turn_left", "look_up", "look_down",
]


def random_action_str(max_actions: int = 3, action_sep: str = "|") -> str:
    n = random.randint(1, max_actions)
    actions = [random.choice(VALID_ACTIONS) for _ in range(n)]
    action_text = action_sep.join(actions)
    think = f"I will {actions[0]} to explore the environment."
    return f"<think>{think}</think><answer>{action_text}</answer>"


@dataclass
class ClientResult:
    client_id: int
    seed: int
    steps_completed: int = 0
    reset_time: float = 0.0
    step_times: List[float] = field(default_factory=list)
    close_time: float = 0.0
    total_time: float = 0.0
    error: str = ""


async def run_single_client(
    client_id: int,
    base_url: str,
    num_steps: int,
    seed: int,
    timeout: float,
    env_config_overrides: dict,
) -> ClientResult:
    from atlasva.envs_remote import GymImageEnvClient

    result = ClientResult(client_id=client_id, seed=seed)
    t0 = time.perf_counter()

    env_config = {
        "base_urls": [base_url],
        "timeout": timeout,
        "retries": 3,
        "backoff": 1.0,
        "eval_set": "base",
        "prompt_format": "free_think",
        **env_config_overrides,
    }

    env = GymImageEnvClient(env_config)
    try:
        t_reset = time.perf_counter()
        obs, info = await env.reset(seed)
        result.reset_time = time.perf_counter() - t_reset

        for step_i in range(num_steps):
            action = random_action_str()
            t_step = time.perf_counter()
            obs, reward, done, info = await env.step(action)
            result.step_times.append(time.perf_counter() - t_step)
            result.steps_completed += 1
            if done:
                break

        t_close = time.perf_counter()
        await env.close()
        result.close_time = time.perf_counter() - t_close

    except Exception as e:
        result.error = str(e)
        LOGGER.error(f"[Client {client_id}] Error: {e}")
        try:
            await env.close()
        except Exception:
            pass

    result.total_time = time.perf_counter() - t0
    return result


async def _run_benchmark(
    base_url: str = "http://localhost:8000",
    num_rounds: int = 10,
    num_clients: int = 64,
    num_steps: int = 5,
    timeout: float = 300.0,
    env_config_overrides: dict | None = None,
):
    overrides = env_config_overrides or {}

    LOGGER.info(
        f"Benchmark: {num_rounds} rounds x {num_clients} clients x {num_steps} steps"
    )
    LOGGER.info(f"Server: {base_url}")

    import httpx
    async with httpx.AsyncClient(timeout=10) as hc:
        try:
            resp = await hc.get(f"{base_url}/health")
            LOGGER.info(f"Health check: {resp.json()}")
        except Exception as e:
            LOGGER.error(f"Health check failed: {e}. Is the server running?")
            return

    benchmark_start = time.perf_counter()
    all_round_stats = []

    for round_idx in range(num_rounds):
        LOGGER.info(f"--- Round {round_idx + 1}/{num_rounds} ---")
        round_start = time.perf_counter()

        tasks = [
            run_single_client(
                client_id=i, base_url=base_url, num_steps=num_steps,
                seed=round_idx * num_clients + i, timeout=timeout,
                env_config_overrides=overrides,
            )
            for i in range(num_clients)
        ]
        results: List[ClientResult] = await asyncio.gather(*tasks)
        round_time = time.perf_counter() - round_start

        errors = [r for r in results if r.error]
        successful = [r for r in results if not r.error]
        reset_times = [r.reset_time for r in successful]
        all_step_times = [t for r in successful for t in r.step_times]
        total_steps = sum(r.steps_completed for r in successful)

        stats = {
            "round": round_idx + 1,
            "round_time": round_time,
            "num_successful": len(successful),
            "num_errors": len(errors),
            "total_steps": total_steps,
            "throughput_steps_per_sec": total_steps / round_time if round_time > 0 else 0,
            "avg_reset_time": sum(reset_times) / len(reset_times) if reset_times else 0,
            "avg_step_time": sum(all_step_times) / len(all_step_times) if all_step_times else 0,
            "max_step_time": max(all_step_times) if all_step_times else 0,
        }
        all_round_stats.append(stats)

        LOGGER.info(f"  Round time: {stats['round_time']:.2f}s")
        LOGGER.info(f"  Successful: {stats['num_successful']}/{num_clients}, Errors: {stats['num_errors']}")
        LOGGER.info(f"  Steps: {total_steps}, {stats['throughput_steps_per_sec']:.1f} steps/s")
        LOGGER.info(f"  Avg reset: {stats['avg_reset_time']:.3f}s, Avg step: {stats['avg_step_time']:.3f}s")

    benchmark_total = time.perf_counter() - benchmark_start
    LOGGER.info("=" * 60)
    LOGGER.info(f"BENCHMARK SUMMARY | Total: {benchmark_total:.2f}s | Rounds: {num_rounds}")
    LOGGER.info("=" * 60)


def main(
    base_url: str = "http://localhost:8000",
    num_rounds: int = 10,
    num_clients: int = 64,
    num_steps: int = 5,
    timeout: float = 300.0,
    eval_set: str = "base",
    prompt_format: str = "free_think",
):
    asyncio.run(
        _run_benchmark(
            base_url=base_url, num_rounds=num_rounds, num_clients=num_clients,
            num_steps=num_steps, timeout=timeout,
            env_config_overrides={"eval_set": eval_set, "prompt_format": prompt_format},
        )
    )


if __name__ == "__main__":
    fire.Fire(main)
