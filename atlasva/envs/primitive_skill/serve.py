"""
PrimitiveSkill environment server.

Usage:
    # Default settings (port 8037):
    python -m atlasva.envs.primitive_skill.serve

    # Specify GPU and limits:
    CUDA_VISIBLE_DEVICES=0,1 python -m atlasva.envs.primitive_skill.serve --port=8037 --max_envs=64

    # All options:
    python -m atlasva.envs.primitive_skill.serve --host=0.0.0.0 --port=8037 --max_envs=64 --thread_pool_size=128
"""

from __future__ import annotations

import asyncio
import concurrent.futures
import logging
import os
from typing import Optional

import fire
import uvicorn

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(name)s: %(message)s")
LOGGER = logging.getLogger(__name__)


def main(
    host: str = "0.0.0.0",
    port: int = 8037,
    max_envs: int = 64,
    max_inflight: int = 128,
    thread_pool_size: int = 128,
    session_timeout: float = 86400.0,
    api_key: str = "",
    workers: int = 1,
):
    """Start the PrimitiveSkill environment server."""
    os.environ["GYM_MAX_INFLIGHT"] = str(max_inflight)
    os.environ["GYM_API_KEY"] = api_key

    from atlasva.envs.primitive_skill.handler import PrimitiveSkillHandler
    from atlasva.envs_remote.service import build_gym_service

    executor = concurrent.futures.ThreadPoolExecutor(max_workers=thread_pool_size)

    LOGGER.info(f"max_envs: {max_envs} | threads: {thread_pool_size} | port: {port}")

    handler = PrimitiveSkillHandler(session_timeout=session_timeout, max_sessions=max_envs)
    app = build_gym_service(handler)

    @app.on_event("startup")
    async def _configure_executor():
        asyncio.get_running_loop().set_default_executor(executor)

    @app.on_event("shutdown")
    def _shutdown_executor():
        executor.shutdown(wait=True)

    uvicorn.run(app, host=host, port=port, workers=workers)


if __name__ == "__main__":
    fire.Fire(main)
