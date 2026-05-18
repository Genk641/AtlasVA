from __future__ import annotations

import asyncio
from dataclasses import dataclass, field, fields
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from PIL import Image

from atlasva.envs.gym_image_env import GymImageEnv

from .parse import PARSE_FUNC_MAP
from .prompt import action_template, format_prompt, init_observation_template, system_prompt


@dataclass
class PrimitiveSkillEnvConfig:
    env_name: str = "primitive_skill"
    env_id: str = "AlignTwoCube"
    render_mode: str = "vision"
    max_actions_per_step: int = 2
    action_sep: str = "|"
    workspace_grid_size: Tuple[int, int] = (12, 12)
    record_video: bool = False
    video_record_dir: str = "./test_manipulation_video"
    mask_success: bool = True
    prompt_format: str = "grounding_worldmodeling"
    format_reward: float = 0.5
    success_reward: float = 10.0
    failure_penalty: float = -0.1
    stage_reward_scale: float = 2.0
    image_placeholder: str = "<image>"
    special_token_list: List[str] = field(
        default_factory=lambda: [
            "<think>",
            "</think>",
            "<answer>",
            "</answer>",
            "<observation>",
            "</observation>",
            "<reasoning>",
            "</reasoning>",
            "<prediction>",
            "</prediction>",
        ]
    )

    # Compatibility with legacy configs. Lite local envs do not currently call
    # the legacy LLM-as-judge state reward server from inside this wrapper.
    use_state_reward: bool = False
    grounding_reward_weight: float = 0.5
    worldmodeling_reward_weight: float = 0.5


class PrimitiveSkill(GymImageEnv):
    """Lite wrapper for the legacy ManiSkill PrimitiveSkill environments."""

    VALID_ENV_IDS = {"AlignTwoCube", "PlaceTwoCube", "PutAppleInDrawer", "StackThreeCube", "SwapTwoCube"}

    def __init__(self, env_config: Dict[str, Any]):
        super().__init__(env_config)
        valid = {f.name for f in fields(PrimitiveSkillEnvConfig)}
        self.cfg = PrimitiveSkillEnvConfig(
            **{k: v for k, v in env_config.items() if k in valid}
        )
        if self.cfg.env_id not in self.VALID_ENV_IDS:
            raise ValueError(f"Unsupported PrimitiveSkill env_id: {self.cfg.env_id}")
        if self.cfg.prompt_format not in PARSE_FUNC_MAP:
            raise ValueError(f"Unsupported PrimitiveSkill prompt_format: {self.cfg.prompt_format}")

        try:
            from .maniskill.utils import build_env, get_workspace_limits, handle_info
            import atlasva.envs.primitive_skill.maniskill.env  # noqa: F401
        except ModuleNotFoundError as exc:
            raise ModuleNotFoundError(
                "PrimitiveSkill requires ManiSkill dependencies. Install them with: "
                "pip install mani_skill==3.0.0b20; "
                "python -m mani_skill.utils.download_asset PickSingleYCB-v1 -y; "
                "python -m mani_skill.utils.download_asset partnet_mobility_cabinet -y"
            ) from exc

        self._handle_info = handle_info
        self._get_workspace_limits = get_workspace_limits
        record_dir = self.cfg.video_record_dir if self.cfg.record_video else None
        self.env = build_env(self.cfg.env_id, record_dir=record_dir)
        self.parse_func = PARSE_FUNC_MAP[self.cfg.prompt_format]
        self.format_prompt_func = format_prompt[self.cfg.prompt_format]
        self.state_keys = self.env.state_keys
        self.last_info: Dict[str, Any] = {}
        self.initial_reward = 0.0
        self.total_reward = 0.0
        self.steps = 0
        self.valid_actions: List[str] = []
        self._cached_grid_state = None

    async def system_prompt(self) -> Dict[str, Any]:
        return {"obs_str": self._system_prompt()}

    async def reset(self, seed: int) -> Tuple[Dict[str, Any], Dict[str, Any]]:
        return await asyncio.to_thread(self._sync_reset, seed)

    async def step(self, action_str: str) -> Tuple[Dict[str, Any], float, bool, Dict[str, Any]]:
        return await asyncio.to_thread(self._sync_step, action_str)

    async def close(self) -> None:
        await asyncio.to_thread(self.env.close)

    def get_env_state(self) -> Dict[str, Any]:
        state = self._handle_info(
            self.last_info.copy(),
            state_keys=self.state_keys,
            mask_success=self.cfg.mask_success,
            env=self.env,
        )
        return state["obj_positions"]

    def _system_prompt(self) -> str:
        format_prompt_text = self.format_prompt_func(
            max_actions_per_step=self.cfg.max_actions_per_step,
            action_sep=self.cfg.action_sep,
            state_keys=self.state_keys,
            add_example=True,
        )
        return system_prompt() + "\n" + format_prompt_text

    def _sync_reset(self, seed: int) -> Tuple[Dict[str, Any], Dict[str, Any]]:
        _, info = self.env.reset(seed=seed)
        self.last_info = info
        self.initial_reward = self._compute_reward()
        self.total_reward = 0.0
        self.steps = 0
        self.valid_actions = []
        self._update_cached_grid_state()
        reset_info: Dict[str, Any] = {}
        if self._cached_grid_state is not None:
            reset_info["grid_state"] = self._cached_grid_state.to_dict()
        return self._render(init_obs=True), reset_info

    def _sync_step(self, action_str: str) -> Tuple[Dict[str, Any], float, bool, Dict[str, Any]]:
        parsed = self.parse_func(
            response=action_str,
            special_token_list=self.cfg.special_token_list,
            action_sep=self.cfg.action_sep,
            max_actions=self.cfg.max_actions_per_step,
        )
        reward = 0.0
        terminated = False
        truncated = False
        info = self.last_info
        self.valid_actions = []
        output_info: Dict[str, Any] = {**parsed}
        metrics = {
            "turn_metrics": {
                "action_is_valid": False,
                "format_correct": parsed["format_correct"],
            },
            "traj_metrics": {
                "success": False,
            },
        }

        for action in parsed["actions"]:
            parsed_action = self._parse_action(action)
            if parsed_action is None:
                break
            _, _, terminated, truncated, info = self.env.step(parsed_action)
            self.valid_actions.append(action)
            self.last_info = info
            self.steps += 1
            if terminated or truncated:
                break

        all_actions_valid = len(self.valid_actions) > 0 and len(self.valid_actions) == len(parsed["actions"])
        metrics["turn_metrics"]["action_is_valid"] = all_actions_valid
        if all_actions_valid and parsed["format_correct"]:
            reward += self.cfg.format_reward
            output_info["is_format_rewarded"] = True
        else:
            output_info["is_format_rewarded"] = False

        success = bool(info.get("is_success", False) or info.get("success", False))
        if success:
            reward += self.cfg.success_reward
            metrics["traj_metrics"]["success"] = True
        elif self.valid_actions:
            reward += self._stage_reward() + self.cfg.failure_penalty

        done = bool(terminated or truncated or success)
        output_info["metrics"] = metrics
        output_info["success"] = success
        output_info["task_success"] = success

        self._update_cached_grid_state()
        if self._cached_grid_state is not None:
            output_info["grid_state"] = self._cached_grid_state.to_dict()

        self.total_reward += reward
        obs = self._render(init_obs=False, valid_actions=self.valid_actions)
        return obs, reward, done, output_info

    def _compute_reward(self) -> float:
        if self.last_info.get("success", False) or self.last_info.get("is_success", False):
            return self.cfg.success_reward
        return self._stage_reward()

    def _stage_reward(self) -> float:
        max_stage = -1
        for key, value in self.last_info.items():
            if not (key.startswith("stage_") and key.endswith("_success")):
                continue
            try:
                stage_num = int(key.split("_")[1])
            except (ValueError, IndexError):
                continue
            if value:
                max_stage = max(max_stage, stage_num)
        return (max_stage + 1) * self.cfg.stage_reward_scale

    def _render(self, init_obs: bool, valid_actions: Optional[List[str]] = None) -> Dict[str, Any]:
        info = self.last_info.copy()
        new_info = self._handle_info(
            info,
            state_keys=self.state_keys,
            mask_success=self.cfg.mask_success,
            env=self.env,
        )
        object_positions = str(list(new_info["obj_positions"].values()))
        other_information = str(new_info["other_info"])
        instruction = self.env.instruction()
        ph = self.cfg.image_placeholder
        x_workspace, y_workspace, z_workspace = self._get_workspace_limits(self.env)
        format_prompt_text = self.format_prompt_func(
            max_actions_per_step=self.cfg.max_actions_per_step,
            action_sep=self.cfg.action_sep,
            state_keys=self.state_keys,
            add_example=False,
        )
        observation = ph if self.cfg.render_mode == "vision" else ""

        if init_obs:
            obs_str = init_observation_template(
                observation=observation,
                instruction=instruction,
                x_workspace=x_workspace,
                y_workspace=y_workspace,
                z_workspace=z_workspace,
                object_positions=object_positions,
                other_information=other_information,
            )
        else:
            obs_str = action_template(
                valid_actions=valid_actions or [],
                observation=observation,
                instruction=instruction,
                x_workspace=x_workspace,
                y_workspace=y_workspace,
                z_workspace=z_workspace,
                object_positions=object_positions,
                other_information=other_information,
            )
        obs: Dict[str, Any] = {"obs_str": obs_str + "\n" + format_prompt_text}
        if self.cfg.render_mode == "vision":
            img = self.env.render()
            obs["multi_modal_input"] = {ph: [Image.fromarray(np.asarray(img)).convert("RGB")]}
        return obs

    def _parse_action(self, action_str: str):
        action_array = np.zeros(9)
        workspace_x, workspace_y, workspace_z = self._get_workspace_limits(self.env)
        if not action_str:
            return None
        try:
            action_name = action_str.split("(")[0].strip().lower()
            if action_name == "pick":
                action_array[0] = 1
            elif action_name == "place":
                action_array[1] = 1
            elif action_name == "push":
                action_array[2] = 1
            else:
                return None

            params_str = action_str.split("(")[1].split(")")[0]
            params = [float(p.strip()) for p in params_str.split(",")]
            if action_name in ["pick", "place"] and len(params) != 3:
                return None
            if action_name == "push" and len(params) != 6:
                return None

            params[0] = np.clip(params[0], workspace_x[0], workspace_x[1])
            params[1] = np.clip(params[1], workspace_y[0], workspace_y[1])
            params[2] = np.clip(params[2], workspace_z[0], workspace_z[1])
            if action_name == "push":
                params[3] = np.clip(params[3], workspace_x[0], workspace_x[1])
                params[4] = np.clip(params[4], workspace_y[0], workspace_y[1])
                params[5] = np.clip(params[5], workspace_z[0], workspace_z[1])

            for i, param in enumerate(params):
                action_array[i + 3] = param / 1000.0
            return action_array
        except (IndexError, ValueError):
            return None

    def _update_cached_grid_state(self):
        try:
            from atlasva.skills.grid_state import extract_primitive_skill_grid_state
            self._cached_grid_state = extract_primitive_skill_grid_state(self)
        except Exception:
            self._cached_grid_state = None


