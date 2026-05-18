"""
Handler for ManiSkill PrimitiveSkill environments.

Simple handler that creates PrimitiveSkill environments on demand.
GPU selection is controlled via CUDA_VISIBLE_DEVICES when starting the server.
"""

from __future__ import annotations

import logging
from typing import Any, Dict

from atlasva.envs_remote.handler import BaseGymHandler

LOGGER = logging.getLogger(__name__)


class PrimitiveSkillHandler(BaseGymHandler):
    """
    Handler for PrimitiveSkill environments.

    Usage:
        handler = PrimitiveSkillHandler(max_sessions=64, session_timeout=3600.0)
        app = build_gym_service(handler)
    """

    async def create_env(self, env_config: Dict[str, Any]):
        from .primitive_skill_env import PrimitiveSkill

        LOGGER.info(f"[PrimitiveSkillHandler] Creating env: env_id={env_config.get('env_id', 'unknown')}")
        return PrimitiveSkill(env_config)
