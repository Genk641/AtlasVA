# Copyright 2025 Bytedance Ltd.
# Licensed under the Apache License, Version 2.0

import asyncio
import logging
import os
import re
from enum import Enum
from typing import Any, Dict, List, Optional
from uuid import uuid4

from PIL import Image
from verl.experimental.agent_loop.agent_loop import AgentLoopBase, AgentLoopOutput, register
from verl.utils.profiler import simple_timer
from verl.utils.rollout_trace import rollout_trace_op
from ..envs.gym_image_env import GymImageEnv
from omegaconf import OmegaConf
import traceback
import importlib
logger = logging.getLogger(__file__)
logger.setLevel(os.getenv("VERL_LOGGING_LEVEL", "WARN"))

def _flatten_text_only_content(msg):
    """
    convert message['content'] from multimodal list to plain text
    - only allow type == 'text'
    - concatenate multiple text blocks in order
    """
    content = msg.get("content")

    if isinstance(content, str):
        return msg

    if not isinstance(content, list):
        raise TypeError(f"Unsupported content type: {type(content)}")

    texts = []
    for block in content:
        if not isinstance(block, dict):
            raise TypeError(f"Invalid content block: {block}")

        block_type = block.get("type")
        if block_type != "text":
            raise AssertionError(
                f"Non-text block found in text-only tokenizer path: {block_type}"
            )
        texts.append(block.get("text", ""))

    new_msg = dict(msg)
    new_msg["content"] = "".join(texts)
    return new_msg


class AgentState(Enum):
    PENDING = "pending"
    GENERATING = "generating"
    INTERACTING = "interacting"
    TERMINATED = "terminated"


class AgentData:
    """Container for all mutable trajectory state."""
    def __init__(
        self,
        messages: List[Dict[str, Any]],
        image_data: List[Image.Image],
        metrics: Dict[str, Any],
        request_id: str,
        env: GymImageEnv,
        response_limit: int,
        env_name: str,
    ):
        self.messages = messages
        self.image_data = image_data
        self.metrics = metrics
        self.request_id = request_id
        self.env = env
        self.response_limit = response_limit
        self.env_name = env_name

        # Token buffers
        self.prompt_ids: List[int] = []
        self.response_ids: List[int] = []
        self.response_mask: List[int] = []
        self.response_logprobs: List[float] = []

        # Env stats
        self.env_rewards: List[float] = []
        self.traj_success: bool = False
        self.env_turns: int = 0

        # Cached assistant text to step env
        self.last_assistant_text: Optional[str] = None

        # Trajectory logging for skill distillation
        self.trajectory_log: List[Dict[str, Any]] = []

        # Accumulated image grid dimensions for Qwen2-VL RoPE computation.
        # Each entry is a [t, h, w] list from the processor's image_grid_thw.
        self.image_grid_thw: List[List[int]] = []

        # Number of system-level (pinned) images that should never be evicted
        # (e.g. heatmaps, exemplars injected at the start).
        self.num_sys_images: int = 0


# -------------------- MM helpers --------------------

def _normalize_images(imgs: List[Image.Image]) -> List[Image.Image]:
    """Ensure PIL RGB and drop Nones."""
    out: List[Image.Image] = []
    for im in imgs or []:
        if im is None:
            continue
        out.append(im.convert("RGB") if isinstance(im, Image.Image) else im)
    return out

def extract_success(info: Dict[str, Any], success_keys: str = "success|is_success") -> bool:
    """Extract success flag from env info dict."""
    for key in success_keys.split("|"):
        if key in info:
            return bool(info[key])
    return False

def convert_obs_to_content(
    obs: Dict[str, Any],
    obs_text_key: str = "obs_str",
    image_placeholder: str = "<image>",
    video_placeholder: str = "<video>",
    multi_modal_key: str = "multi_modal_input",
    **kwargs,
) -> List[Dict[str, Any]]:
    """Convert obs['obs_str'] containing <image>/<video> into structured content."""
    text = obs[obs_text_key]
    mmi = obs.get(multi_modal_key, {}) or {}

    # Simple strict consistency check
    num_img_tok = text.count(image_placeholder)
    num_vid_tok = text.count(video_placeholder)
    num_imgs = len(mmi.get(image_placeholder, []) or [])
    num_vids = len(mmi.get(video_placeholder, []) or [])
    assert num_img_tok == num_imgs, f"#images ({num_imgs}) != #{image_placeholder} ({num_img_tok})"
    assert num_vid_tok == num_vids, f"#videos ({num_vids}) != #{video_placeholder} ({num_vid_tok})"

    # Split and keep tokens
    pattern = f"({re.escape(image_placeholder)}|{re.escape(video_placeholder)})"
    segments = re.split(pattern, text)

    content: List[Dict[str, Any]] = []
    for seg in segments:
        if not seg:
            continue
        if seg == image_placeholder:
            content.append({"type": "image"})
        elif seg == video_placeholder:
            content.append({"type": "video"})
        else:
            content.append({"type": "text", "text": seg})
    return content


def _append_text_to_content(message: Dict[str, Any], text: str):
    """Append text to a message's content, handling both str and list formats."""
    content = message.get("content")
    if isinstance(content, str):
        message["content"] = content + text
    elif isinstance(content, list):
        message["content"].append({"type": "text", "text": text})
    else:
        message["content"] = [{"type": "text", "text": text}]


# -------------------- Image-aware truncation --------------------

def _find_image_blocks(token_ids, vis_start_id, vis_end_id, img_pad_id):
    """Find all complete <|vision_start|> <|image_pad|>+ <|vision_end|> blocks.

    Returns list of (start_inclusive, end_exclusive) index pairs.
    """
    blocks = []
    i = 0
    while i < len(token_ids):
        if token_ids[i] == vis_start_id:
            j = i + 1
            while j < len(token_ids) and token_ids[j] == img_pad_id:
                j += 1
            if j < len(token_ids) and token_ids[j] == vis_end_id:
                blocks.append((i, j + 1))
                i = j + 1
                continue
        i += 1
    return blocks


def _image_aware_truncate(
    full_ids,
    resp_len,
    response_mask,
    response_logprobs,
    image_grid_thw,
    image_data,
    prompt_length,
    response_length,
    processor,
):
    """Truncate prompt/response while keeping image blocks intact and metadata in sync.

    Instead of blind left/right truncation (which can split image blocks and
    desync ``image_grid_thw``), this function:

    1. Identifies every complete image block in the full token sequence.
    2. Computes which blocks would be split by the truncation boundaries.
    3. Removes those partial blocks entirely (orphaned tokens are deleted).
    4. Returns cleaned prompt_ids, response_ids, response_mask,
       response_logprobs, image_grid_thw and image_data — all in sync.
    """
    prompt_end = len(full_ids) - resp_len
    prompt_ids_raw = full_ids[:prompt_end]
    response_ids_raw = full_ids[prompt_end:]

    if processor is None or not image_grid_thw:
        return (
            list(prompt_ids_raw[-prompt_length:]),
            list(response_ids_raw[:response_length]),
            list((response_mask or [])[:response_length]),
            list(response_logprobs[:response_length]) if response_logprobs else None,
            image_grid_thw or [],
            image_data or [],
        )

    vs_id = processor.tokenizer.convert_tokens_to_ids("<|vision_start|>")
    ve_id = processor.tokenizer.convert_tokens_to_ids("<|vision_end|>")
    ip_id = processor.tokenizer.convert_tokens_to_ids("<|image_pad|>")

    blocks = _find_image_blocks(full_ids, vs_id, ve_id, ip_id)

    # Surviving range after truncation: [p_start, prompt_end) + [prompt_end, r_end)
    p_start = max(0, prompt_end - prompt_length)
    r_end = min(len(full_ids), prompt_end + response_length)

    surviving_block_indices = []
    orphan_positions = set()
    for idx, (bs, be) in enumerate(blocks):
        if bs >= p_start and be <= r_end:
            surviving_block_indices.append(idx)
        else:
            # Partial overlap — mark overlapping positions as orphans to remove
            for pos in range(max(bs, p_start), min(be, r_end)):
                orphan_positions.add(pos)

    # --- Build cleaned prompt ---
    clean_prompt = [full_ids[pos] for pos in range(p_start, prompt_end)
                    if pos not in orphan_positions]

    # --- Build cleaned response (keep mask/logprobs aligned) ---
    clean_response = []
    clean_mask = []
    clean_logprobs = [] if response_logprobs is not None else None
    for ri in range(min(response_length, resp_len)):
        pos = prompt_end + ri
        if pos >= r_end:
            break
        if pos in orphan_positions:
            continue
        clean_response.append(full_ids[pos])
        if response_mask and ri < len(response_mask):
            clean_mask.append(response_mask[ri])
        if response_logprobs is not None and ri < len(response_logprobs):
            clean_logprobs.append(response_logprobs[ri])

    # --- Sync image metadata ---
    synced_grid = [image_grid_thw[i] for i in surviving_block_indices
                   if i < len(image_grid_thw)]
    synced_data = [image_data[i] for i in surviving_block_indices
                   if i < len(image_data)]

    return (clean_prompt, clean_response, clean_mask, clean_logprobs,
            synced_grid, synced_data)


# -------------------- Observation image eviction --------------------

def _evict_oldest_obs_images(agent_data, max_obs_images: int, processor):
    """Keep only the latest *max_obs_images* observation images.

    System-level images (heatmaps, exemplars) whose count is recorded in
    ``agent_data.num_sys_images`` are pinned and never evicted.

    When eviction is needed the function removes the corresponding
    ``<|vision_start|> <|image_pad|>+ <|vision_end|>`` token blocks from
    ``prompt_ids`` and keeps ``response_mask``, ``response_logprobs``,
    ``image_data`` and ``image_grid_thw`` in sync.
    """
    if processor is None:
        return

    total_images = len(agent_data.image_data)
    num_obs = total_images - agent_data.num_sys_images
    if num_obs <= max_obs_images:
        return

    vs_id = processor.tokenizer.convert_tokens_to_ids("<|vision_start|>")
    ve_id = processor.tokenizer.convert_tokens_to_ids("<|vision_end|>")
    ip_id = processor.tokenizer.convert_tokens_to_ids("<|image_pad|>")

    blocks = _find_image_blocks(agent_data.prompt_ids, vs_id, ve_id, ip_id)

    num_to_evict = num_obs - max_obs_images
    evict_indices = list(range(
        agent_data.num_sys_images,
        agent_data.num_sys_images + num_to_evict,
    ))

    positions_to_remove: set = set()
    for bi in evict_indices:
        if bi < len(blocks):
            bs, be = blocks[bi]
            for pos in range(bs, be):
                positions_to_remove.add(pos)

    if not positions_to_remove:
        return

    initial_prompt_len = len(agent_data.prompt_ids) - len(agent_data.response_mask)

    new_prompt_ids: List[int] = []
    new_response_mask: List[int] = []
    has_logprobs = bool(agent_data.response_logprobs)
    new_response_logprobs: List[float] = [] if has_logprobs else []

    for i, tok in enumerate(agent_data.prompt_ids):
        if i in positions_to_remove:
            continue
        new_prompt_ids.append(tok)
        if i >= initial_prompt_len:
            ri = i - initial_prompt_len
            if ri < len(agent_data.response_mask):
                new_response_mask.append(agent_data.response_mask[ri])
            if has_logprobs and ri < len(agent_data.response_logprobs):
                new_response_logprobs.append(agent_data.response_logprobs[ri])

    agent_data.prompt_ids = new_prompt_ids
    agent_data.response_mask = new_response_mask
    if has_logprobs:
        agent_data.response_logprobs = new_response_logprobs

    for bi in sorted(evict_indices, reverse=True):
        if bi < len(agent_data.image_data):
            agent_data.image_data.pop(bi)
        if bi < len(agent_data.image_grid_thw):
            agent_data.image_grid_thw.pop(bi)

    logger.info(
        "Evicted %d oldest observation image(s); %d sys + %d obs images remain",
        num_to_evict,
        agent_data.num_sys_images,
        len(agent_data.image_data) - agent_data.num_sys_images,
    )


# -------------------- Gym Agent Loop --------------------

class GymAgentLoop(AgentLoopBase):
    @classmethod
    def init_class(cls, config, tokenizer, processor, **kwargs):
        if cls._class_initialized:
            return
        cls._class_initialized = True
        print("Performing class-level GymAgentLoop initialization")

        cls.tokenizer = tokenizer
        cls.processor = processor
        cls.multi_turn_cfg = config.actor_rollout_ref.rollout.multi_turn
        
        cls.env_registry = {}

        for k, v in config.env_registry.items():
            module_path, class_name = v.rsplit(".", 1)
            module = importlib.import_module(module_path)
            cls.env_registry[k] = getattr(module, class_name)
            
        cls.apply_chat_template_kwargs = config.data.get("apply_chat_template_kwargs", {})
        cls.prompt_length = config.actor_rollout_ref.rollout.prompt_length
        cls.response_length = config.actor_rollout_ref.rollout.response_length
        cls.max_obs_images = int(cls.multi_turn_cfg.get("max_obs_images", 0))
        if cls.max_obs_images > 0:
            print(f"[GymAgentLoop] Observation image budget: keep latest {cls.max_obs_images}")
        cls.system_prompt = tokenizer.apply_chat_template(
            [{}], add_generation_prompt=False, tokenize=True, **cls.apply_chat_template_kwargs
        )

        # Skill system initialization
        skill_cfg = config.get("skill_system", None)
        if skill_cfg and skill_cfg.get("enable", False):
            from atlasva.skills import SkillMemory
            cls.skill_memory = SkillMemory(
                skills_json_path=skill_cfg.skills_json_path,
                retrieval_mode=skill_cfg.get("retrieval_mode", "template"),
                embedding_model_path=skill_cfg.get("embedding", {}).get("model_path", None),
                task_specific_top_k=skill_cfg.get("task_specific_top_k", None),
            )
            cls.skill_top_k = skill_cfg.get("top_k", 6)
            print(f"[GymAgentLoop] Skill system enabled: {cls.skill_memory.get_skill_count()}")
        else:
            cls.skill_memory = None
            cls.skill_top_k = 0

        # Visual skill system initialization
        vs_cfg = config.get("visual_skill_system", None)
        if vs_cfg and vs_cfg.get("enable", False):
            from atlasva.skills import VisualSkillMemory
            hm_cfg = vs_cfg.get("heatmap", {})
            ex_cfg = vs_cfg.get("exemplar", {})
            ts_cfg = vs_cfg.get("text_skills", {})
            cls.visual_skill_memory = VisualSkillMemory(
                heatmap_enable=hm_cfg.get("enable", True),
                heatmap_ema_alpha=hm_cfg.get("ema_alpha", 0.85),
                heatmap_render_cell_px=hm_cfg.get("render_cell_px", 40),
                heatmap_types=hm_cfg.get("types", ["danger", "affinity"]),
                exemplar_enable=ex_cfg.get("enable", True),
                exemplar_max_positive=ex_cfg.get("max_positive", 3),
                exemplar_max_negative=ex_cfg.get("max_negative", 3),
                exemplar_max_inject=ex_cfg.get("max_inject", 4),
                text_skills_json_path=ts_cfg.get("skills_json_path", None),
                text_skills_top_k=ts_cfg.get("top_k", 3),
                text_retrieval_mode=ts_cfg.get("retrieval_mode", "template"),
            )
            # Load persisted state if available
            load_dir = vs_cfg.get("load_dir", None)
            if load_dir and os.path.isdir(load_dir):
                cls.visual_skill_memory.load(load_dir)
            print(f"[GymAgentLoop] Visual skill system enabled: {cls.visual_skill_memory.get_skill_count()}")

            # Visual-aware reward config
            vr_cfg = vs_cfg.get("visual_reward", {})
            cls._visual_reward_enable = vr_cfg.get("enable", False)
            cls._visual_reward_kwargs = {
                "danger_weight": vr_cfg.get("danger_weight", 0.05),
                "affinity_weight": vr_cfg.get("affinity_weight", 0.05),
            }
            if cls._visual_reward_enable:
                print(f"[GymAgentLoop] Visual-aware reward enabled: {cls._visual_reward_kwargs}")
        else:
            cls.visual_skill_memory = None
            cls._visual_reward_enable = False
            cls._visual_reward_kwargs = {}

    @rollout_trace_op
    async def run(self, sampling_params: Dict[str, Any], **kwargs) -> AgentLoopOutput:
        metrics: Dict[str, Any] = {}
        request_id = uuid4().hex

        # Build env
        env_cls = self.env_registry[kwargs["env_name"]]
        env_config = kwargs["config"]
        seed = kwargs["seed"]
        self.env_max_turns = kwargs.get("max_turns", None)
        env: GymImageEnv = env_cls(env_config=env_config)

        # Bootstrap: reset -> system_prompt (message order: system, then initial user)
        init_obs, info = await env.reset(seed=seed)
        sys_obs = await env.system_prompt()

        messages: List[Dict[str, Any]] = []
        image_data: List[Image.Image] = []

        if sys_obs:
            messages.append({"role": "system", "content": convert_obs_to_content(sys_obs, **kwargs)})
            sys_imgs = sys_obs.get("multi_modal_input", {}).get("<image>", []) or []
            image_data.extend(_normalize_images(sys_imgs))

        # Skill injection: retrieve relevant skills and append to system prompt
        if self.skill_memory is not None:
            task_desc = ""
            if init_obs:
                task_desc = init_obs.get("obs_str", "")
            task_desc = task_desc or kwargs.get("env_name", "")
            retrieved_skills = self.skill_memory.retrieve(task_desc, top_k=self.skill_top_k)
            skill_text = self.skill_memory.format_for_prompt(retrieved_skills)
            if skill_text:
                skill_block = (
                    "\n\n## Learned Skills & Guidelines\n"
                    "Use the following skills to guide your actions:\n\n"
                    f"{skill_text}"
                )
                if messages and messages[0]["role"] == "system":
                    _append_text_to_content(messages[0], skill_block)
                else:
                    messages.insert(0, {"role": "system", "content": [{"type": "text", "text": skill_block}]})

        # Visual skill injection: heatmaps + exemplars + compact text (multimodal)
        if getattr(self, "visual_skill_memory", None) is not None and self.processor is not None:
            from atlasva.skills.grid_state import extract_grid_state
            grid_state = extract_grid_state(env, kwargs["env_name"], step_info=info)
            task_desc_vs = (init_obs.get("obs_str", "") if init_obs else "") or kwargs.get("env_name", "")
            retrieved_vs = self.visual_skill_memory.retrieve_visual(grid_state, task_desc_vs)
            vs_content, vs_images = self.visual_skill_memory.format_for_multimodal_prompt(retrieved_vs)
            if vs_content and vs_images:
                if messages and messages[0]["role"] == "system":
                    content = messages[0].get("content")
                    if isinstance(content, str):
                        messages[0]["content"] = [{"type": "text", "text": content}] + vs_content
                    elif isinstance(content, list):
                        messages[0]["content"].extend(vs_content)
                    else:
                        messages[0]["content"] = vs_content
                else:
                    messages.insert(0, {"role": "system", "content": vs_content})
                image_data.extend(_normalize_images(vs_images))

        # Pin count: everything added so far (sys prompt imgs + skill imgs) is immutable.
        num_sys_images = len(image_data)

        if init_obs:
            messages.append({"role": "user", "content": convert_obs_to_content(init_obs, **kwargs)})
            init_imgs = init_obs.get("multi_modal_input", {}).get("<image>", []) or []
            image_data.extend(_normalize_images(init_imgs))

        per_turn_response_limit = int(kwargs.get("response_length_per_turn") or self.response_length)
        per_turn_response_limit = min(per_turn_response_limit, self.response_length)
        if per_turn_response_limit <= 0:
            per_turn_response_limit = 1

        agent_data = AgentData(
            messages=messages,
            image_data=image_data,
            metrics=metrics,
            request_id=request_id,
            env=env,
            response_limit=per_turn_response_limit,
            env_name=kwargs["env_name"],
        )
        agent_data.num_sys_images = num_sys_images

        # State machine: always GENERATE -> INTERACT, and decide termination inside INTERACT
        state = AgentState.PENDING
        while state != AgentState.TERMINATED:
            if state == AgentState.PENDING:
                state = await self._handle_pending_state(agent_data, sampling_params)
            elif state == AgentState.GENERATING:
                state = await self._handle_generating_state(agent_data, sampling_params)
            elif state == AgentState.INTERACTING:
                state = await self._handle_env_state(agent_data, **kwargs)
            else:
                logger.error(f"Invalid state: {state}")
                state = AgentState.TERMINATED

        # Close env after loop
        await env.close()

        # Finalize output — image-aware truncation keeps grid_thw in sync
        resp_len = len(agent_data.response_mask)

        (prompt_ids, response_ids, response_mask,
         response_logprobs, synced_grid_thw, synced_image_data,
        ) = _image_aware_truncate(
            full_ids=agent_data.prompt_ids,
            resp_len=resp_len,
            response_mask=agent_data.response_mask,
            response_logprobs=agent_data.response_logprobs or None,
            image_grid_thw=agent_data.image_grid_thw,
            image_data=agent_data.image_data,
            prompt_length=self.prompt_length,
            response_length=self.response_length,
            processor=self.processor,
        )

        multi_modal_data = {"image": synced_image_data} if synced_image_data else {}

        output = AgentLoopOutput(
            prompt_ids=prompt_ids,
            response_ids=response_ids,
            response_mask=response_mask,
            multi_modal_data=multi_modal_data,
            response_logprobs=response_logprobs,
            reward_score=sum(agent_data.env_rewards) if agent_data.env_rewards else 0.0,
            num_turns=agent_data.env_turns,
            metrics=agent_data.metrics,
            extra_fields={
                "image_data": synced_image_data,
                "reward_extra_info": {"traj_success": float(agent_data.traj_success)},
                "trajectory_log": agent_data.trajectory_log,
                "image_grid_thw": synced_grid_thw,
            },
        )
        return output

    async def _handle_pending_state(self, agent_data: AgentData, sampling_params: Dict[str, Any]) -> AgentState:
        """Encode initial (system + first user) messages into prompt_ids."""
        if self.processor is not None:
            raw_prompt = await self.loop.run_in_executor(
                None,
                lambda: self.processor.apply_chat_template(
                    agent_data.messages,
                    add_generation_prompt=True,
                    tokenize=False,
                    **self.apply_chat_template_kwargs,
                ),
            )
            model_inputs = self.processor(text=[raw_prompt], images=agent_data.image_data or None, return_tensors="pt")
            agent_data.prompt_ids = model_inputs.pop("input_ids").squeeze(0).tolist()
            if "image_grid_thw" in model_inputs:
                agent_data.image_grid_thw = model_inputs["image_grid_thw"].tolist()
        else:
            if agent_data.image_data:
                raise ValueError("Environment returned images but `processor` is None.")
            try:
                agent_data.prompt_ids = await self.loop.run_in_executor(
                    None,
                    lambda: self.tokenizer.apply_chat_template(
                        agent_data.messages,
                        add_generation_prompt=True,
                        tokenize=True,
                        **self.apply_chat_template_kwargs,
                    ),
                )
            except TypeError as e:
                logger.warning(f"TypeError Warning in apply_chat_template in AgentLoop: {e}, switching to flattened text-only content.")
                # Fallback for text-only tokenizer
                flat_messages = [_flatten_text_only_content(msg) for msg in agent_data.messages]
                agent_data.prompt_ids = await self.loop.run_in_executor(
                    None,
                    lambda: self.tokenizer.apply_chat_template(
                        flat_messages,
                        add_generation_prompt=True,
                        tokenize=True,
                        **self.apply_chat_template_kwargs,
                    ),
                )
        
        if len(agent_data.prompt_ids)>self.prompt_length:
            logger.warning(f"In env:{agent_data.env_name}, initial prompt length {len(agent_data.prompt_ids)} exceeds prompt_length {self.prompt_length}")
        return AgentState.GENERATING

    async def _handle_generating_state(
        self, agent_data: AgentData, sampling_params: Dict[str, Any]
    ) -> AgentState:
        """Generate assistant output and mark generated tokens with mask=1."""
        sampling_params_for_turn = sampling_params.copy()
        max_new_tokens = sampling_params_for_turn.pop("max_new_tokens", None) or agent_data.response_limit
        max_new_tokens = min(max_new_tokens, agent_data.response_limit)
        sampling_params_for_turn["max_tokens"] = max_new_tokens
            

        with simple_timer("generate_sequences", agent_data.metrics):
            output = await self.server_manager.generate(
                request_id=agent_data.request_id,
                prompt_ids=agent_data.prompt_ids,
                sampling_params=sampling_params_for_turn,
                image_data=agent_data.image_data,
            )


        agent_data.response_ids = output.token_ids
        if len(output.token_ids)>agent_data.response_limit:
            logger.warning(f"In env:{agent_data.env_name}, generated response length {len(output.token_ids)} exceeds per-turn response_limit {agent_data.response_limit}")
        agent_data.prompt_ids += agent_data.response_ids
        agent_data.response_mask += [1] * len(agent_data.response_ids)
        if output.log_probs:
            agent_data.response_logprobs += output.log_probs

        # Cache assistant text and add assistant message (text-only)
        assistant_message = await self.loop.run_in_executor(
            None, lambda: self.tokenizer.decode(agent_data.response_ids, skip_special_tokens=True)
        )
        agent_data.last_assistant_text = assistant_message
        agent_data.messages.append({"role": "assistant", "content": assistant_message})
        return AgentState.INTERACTING

    async def _handle_env_state(self, agent_data: AgentData, **kwargs) -> AgentState:
        """
        Step the environment with last assistant action; always collect reward first.
        If terminal (done/success/turn-limit/token-limit), stop WITHOUT appending user suffix,
        so the episode ends on an assistant turn.
        """
        action_str = agent_data.last_assistant_text or ""

        # Snapshot grid state BEFORE env step (needed for visual-aware reward)
        prev_gs = None
        if getattr(self, "_visual_reward_enable", False):
            from atlasva.skills.grid_state import extract_grid_state
            prev_gs = extract_grid_state(agent_data.env, agent_data.env_name)

        try:
            obs, reward, done, info = await agent_data.env.step(action_str)
        except Exception as exc:
            logger.error(
                "Environment step failed in '%s' with action %r: %s",
                agent_data.env_name,
                action_str,
                exc,
            )
            logger.error("Environment traceback:\n%s", traceback.format_exc())
            obs, reward, done, info = {"obs_str":"Environment Error"}, 0.0, True, {"traj_success": False}

        # Grid state AFTER env step (pass step info for remote env support)
        curr_gs = None
        if getattr(self, "visual_skill_memory", None) is not None:
            from atlasva.skills.grid_state import extract_grid_state
            curr_gs = extract_grid_state(agent_data.env, agent_data.env_name, step_info=info)

        # Visual-aware reward: dense shaping signal from atlas heatmaps
        vs_reward_total = 0.0
        vs_info = {}
        if (
            prev_gs is not None
            and curr_gs is not None
            and getattr(self, "_visual_reward_enable", False)
            and self.visual_skill_memory is not None
            and self.visual_skill_memory.heatmap_generator is not None
        ):
            from atlasva.skills.visual_reward import compute_visual_reward
            vs_reward_total, vs_info = compute_visual_reward(
                prev_gs, curr_gs,
                self.visual_skill_memory.heatmap_generator,
                **self._visual_reward_kwargs,
            )
            reward += vs_reward_total

        agent_data.env_rewards.append(float(reward))
        agent_data.traj_success = extract_success(info)
        agent_data.env_turns += 1

        # Record trajectory step for skill distillation
        traj_entry = {
            "step": agent_data.env_turns,
            "action": action_str,
            "observation": obs.get("obs_str", "")[:500],
            "reward": float(reward),
            "done": done,
            "success": agent_data.traj_success,
        }
        if curr_gs is not None:
            traj_entry["grid_state"] = curr_gs.to_dict()
        if vs_reward_total != 0.0:
            traj_entry["visual_reward"] = vs_reward_total
        if vs_info:
            traj_entry["visual_reward_info"] = vs_info
        agent_data.trajectory_log.append(traj_entry)

        # Termination rule #3: env done or success
        if done or agent_data.traj_success:
            return AgentState.TERMINATED

        # Termination rule #2: env turn-limit (if set)
        if self.env_max_turns is not None and agent_data.env_turns >= int(self.env_max_turns):
            return AgentState.TERMINATED

        # Termination rule #1: response token-limit
        if len(agent_data.response_mask) >= self.response_length:
            return AgentState.TERMINATED

        # Not terminal -> append user suffix for next turn
        user_content = convert_obs_to_content(obs, **kwargs)
        user_msg = {"role": "user", "content": user_content}
        agent_data.messages.append(user_msg)

        new_images = obs.get("multi_modal_input", {}).get("<image>", []) or []
        new_images = _normalize_images(new_images)

        if self.processor is not None:
            raw_user_suffix = await self.loop.run_in_executor(
                None,
                lambda: self.processor.apply_chat_template(
                    [{},user_msg],
                    add_generation_prompt=True,
                    tokenize=False,
                    **self.apply_chat_template_kwargs,
                ),
            )
            model_inputs = self.processor(text=[raw_user_suffix], images=new_images or None, return_tensors="pt")
            response_ids = model_inputs.pop("input_ids").squeeze(0).tolist()
            if "image_grid_thw" in model_inputs:
                agent_data.image_grid_thw.extend(model_inputs["image_grid_thw"].tolist())
        else:
            if new_images:
                raise ValueError("Environment returned images but `processor` is None.")
            try:
                response_ids = await self.loop.run_in_executor(
                    None,
                    lambda: self.tokenizer.apply_chat_template(
                        [{},user_msg], add_generation_prompt=True, tokenize=True, **self.apply_chat_template_kwargs
                    ),
                )
            except TypeError as e:
                logger.warning(f"TypeError Warning in apply_chat_template in AgentLoop: {e}, switching to flattened text-only content.")
                # Fallback for text-only tokenizer
                flat_user_msg = _flatten_text_only_content(user_msg) 
                response_ids = await self.loop.run_in_executor(
                    None,
                    lambda: self.tokenizer.apply_chat_template(
                        [{},flat_user_msg],
                        add_generation_prompt=True,
                        tokenize=True,
                        **self.apply_chat_template_kwargs,
                    ),
                )
        response_ids = response_ids[len(self.system_prompt) :]
        agent_data.prompt_ids += response_ids
        agent_data.response_mask += [0] * len(response_ids)
        if agent_data.response_logprobs:
            agent_data.response_logprobs += [0.0] * len(response_ids)

        if new_images:
            agent_data.image_data.extend(new_images)

        if self.max_obs_images > 0:
            _evict_oldest_obs_images(agent_data, self.max_obs_images, self.processor)

        return AgentState.GENERATING
