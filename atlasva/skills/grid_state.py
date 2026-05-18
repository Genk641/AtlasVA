"""
Structured state extraction for visual skill system.

Provides environment-agnostic GridState representations that enable heatmap
and visual reward analysis across 2D grid tasks and continuous 3D manipulation
workspaces.  PrimitiveSkill is represented as a 2.5D state: x-y positions are
projected to a grid while z/object/task metadata stays attached to the state.
"""

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

import numpy as np


@dataclass
class GridState:
    """Environment-agnostic state representation used by visual skills."""

    grid_size: Tuple[int, int]
    player_pos: Optional[Tuple[int, int]] = None
    walls: np.ndarray = field(default_factory=lambda: np.zeros((0, 0), dtype=bool))
    targets: np.ndarray = field(default_factory=lambda: np.zeros((0, 0), dtype=bool))

    # Sokoban
    boxes: np.ndarray = field(default_factory=lambda: np.zeros((0, 0), dtype=bool))
    boxes_on_target: int = 0

    # FrozenLake
    holes: np.ndarray = field(default_factory=lambda: np.zeros((0, 0), dtype=bool))
    goal_pos: Optional[Tuple[int, int]] = None

    # Agent orientation (Navigation and other 3D-projected environments).
    # rotation: yaw in degrees (0 = north / +z, 90 = east / +x).
    # horizon: camera pitch in degrees (positive = looking down).
    agent_rotation: Optional[float] = None
    agent_horizon: Optional[float] = None

    env_type: str = "unknown"

    # PrimitiveSkill / 3D manipulation.  The grid is the discretized x-y
    # workspace; z and semantic positions remain continuous metadata in mm.
    task_id: Optional[str] = None
    workspace_x: Optional[Tuple[float, float]] = None
    workspace_y: Optional[Tuple[float, float]] = None
    workspace_z: Optional[Tuple[float, float]] = None
    object_positions: Dict[str, Tuple[float, float, float]] = field(default_factory=dict)
    target_positions: Dict[str, Tuple[float, float, float]] = field(default_factory=dict)
    other_info: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        d: Dict[str, Any] = {
            "grid_size": list(self.grid_size),
            "player_pos": list(self.player_pos) if self.player_pos else None,
            "env_type": self.env_type,
        }
        if self.walls.size > 0:
            d["walls"] = self.walls.astype(int).tolist()
        if self.targets.size > 0:
            d["targets"] = self.targets.astype(int).tolist()
        if self.boxes.size > 0:
            d["boxes"] = self.boxes.astype(int).tolist()
            d["boxes_on_target"] = self.boxes_on_target
        if self.holes.size > 0:
            d["holes"] = self.holes.astype(int).tolist()
        if self.goal_pos:
            d["goal_pos"] = list(self.goal_pos)
        if self.agent_rotation is not None:
            d["agent_rotation"] = self.agent_rotation
        if self.agent_horizon is not None:
            d["agent_horizon"] = self.agent_horizon
        if self.task_id:
            d["task_id"] = self.task_id
        if self.workspace_x is not None:
            d["workspace_x"] = list(self.workspace_x)
        if self.workspace_y is not None:
            d["workspace_y"] = list(self.workspace_y)
        if self.workspace_z is not None:
            d["workspace_z"] = list(self.workspace_z)
        if self.object_positions:
            d["object_positions"] = {k: list(v) for k, v in self.object_positions.items()}
        if self.target_positions:
            d["target_positions"] = {k: list(v) for k, v in self.target_positions.items()}
        if self.other_info:
            d["other_info"] = _jsonable(self.other_info)
        return d

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> "GridState":
        gs = cls(
            grid_size=tuple(d["grid_size"]),
            player_pos=tuple(d["player_pos"]) if d.get("player_pos") else None,
            env_type=d.get("env_type", "unknown"),
        )
        if "walls" in d:
            gs.walls = np.array(d["walls"], dtype=bool)
        if "targets" in d:
            gs.targets = np.array(d["targets"], dtype=bool)
        if "boxes" in d:
            gs.boxes = np.array(d["boxes"], dtype=bool)
            gs.boxes_on_target = d.get("boxes_on_target", 0)
        if "holes" in d:
            gs.holes = np.array(d["holes"], dtype=bool)
        if "goal_pos" in d and d["goal_pos"]:
            gs.goal_pos = tuple(d["goal_pos"])
        if "agent_rotation" in d:
            gs.agent_rotation = float(d["agent_rotation"])
        if "agent_horizon" in d:
            gs.agent_horizon = float(d["agent_horizon"])
        if d.get("task_id"):
            gs.task_id = str(d["task_id"])
        if d.get("workspace_x") is not None:
            gs.workspace_x = _as_range_tuple(d["workspace_x"])
        if d.get("workspace_y") is not None:
            gs.workspace_y = _as_range_tuple(d["workspace_y"])
        if d.get("workspace_z") is not None:
            gs.workspace_z = _as_range_tuple(d["workspace_z"])
        if d.get("object_positions"):
            gs.object_positions = {
                str(k): _as_xyz_tuple(v) for k, v in d["object_positions"].items()
            }
        if d.get("target_positions"):
            gs.target_positions = {
                str(k): _as_xyz_tuple(v) for k, v in d["target_positions"].items()
            }
        if d.get("other_info") is not None:
            gs.other_info = d["other_info"]
        return gs


# ---------------------------------------------------------------------------
# Serialization helpers
# ---------------------------------------------------------------------------

def _jsonable(value: Any) -> Any:
    """Convert numpy/torch-like scalars and arrays to JSON-like values."""
    if hasattr(value, "detach") and callable(getattr(value, "detach")):
        value = value.detach().cpu().numpy()
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, dict):
        return {str(k): _jsonable(v) for k, v in value.items()}
    if isinstance(value, tuple):
        return [_jsonable(v) for v in value]
    if isinstance(value, list):
        return [_jsonable(v) for v in value]
    return value


def _as_xyz_tuple(value: Any) -> Tuple[float, float, float]:
    arr = np.asarray(_jsonable(value), dtype=float).reshape(-1)
    if arr.size < 3:
        raise ValueError(f"Expected xyz position with at least 3 values, got {value!r}")
    return (float(arr[0]), float(arr[1]), float(arr[2]))


def _as_range_tuple(value: Any) -> Tuple[float, float]:
    arr = np.asarray(_jsonable(value), dtype=float).reshape(-1)
    if arr.size < 2:
        raise ValueError(f"Expected range with 2 values, got {value!r}")
    return (float(arr[0]), float(arr[1]))


def _is_target_position_name(name: str) -> bool:
    lname = name.lower()
    return "target" in lname or lname in {"drawer_position", "goal_position"}


_PRIMITIVE_DYNAMIC_EXCLUDE = frozenset(
    {"drawer_position", "goal_position", "drawer_handle_position"}
)


def primitive_dynamic_items(gs: "GridState") -> List[Tuple[str, Tuple[float, float, float]]]:
    """Return movable (non-target) objects from a PrimitiveSkill GridState.

    Shared by heatmap generation and visual reward so that the filter logic
    stays in one place.
    """
    items: List[Tuple[str, Tuple[float, float, float]]] = []
    for name, pos in gs.object_positions.items():
        lname = name.lower()
        if "target" in lname or lname in _PRIMITIVE_DYNAMIC_EXCLUDE:
            continue
        items.append((name, pos))
    return items


def _coerce_grid_size(value: Any, default: Tuple[int, int] = (12, 12)) -> Tuple[int, int]:
    if value is None:
        return default
    arr = np.asarray(value, dtype=int).reshape(-1)
    if arr.size < 2:
        return default
    rows, cols = int(arr[0]), int(arr[1])
    return (max(rows, 2), max(cols, 2))


# ---------------------------------------------------------------------------
# Per-environment extractors
# ---------------------------------------------------------------------------

def extract_sokoban_grid_state(env) -> GridState:
    """Extract GridState from a Sokoban env (expects env.env = PatchedSokobanEnv)."""
    inner = env.env
    room_state = inner.room_state
    room_fixed = inner.room_fixed
    rows, cols = room_state.shape

    return GridState(
        grid_size=(rows, cols),
        player_pos=tuple(int(x) for x in inner.player_position),
        walls=(room_fixed == 0),
        targets=(room_fixed == 2),
        boxes=((room_state == 4) | (room_state == 3)),
        boxes_on_target=int(inner.boxes_on_target),
        env_type="sokoban",
    )


def extract_frozenlake_grid_state(env) -> GridState:
    """Extract GridState from a FrozenLake env (expects env.gym_env)."""
    gym_env = env.gym_env
    desc = gym_env.desc
    nrow, ncol = desc.shape

    holes = np.zeros((nrow, ncol), dtype=bool)
    goal_pos = None
    for r in range(nrow):
        for c in range(ncol):
            if desc[r, c] == b"H":
                holes[r, c] = True
            elif desc[r, c] == b"G":
                goal_pos = (r, c)

    player_r = gym_env.s // ncol
    player_c = gym_env.s % ncol

    return GridState(
        grid_size=(nrow, ncol),
        player_pos=(player_r, player_c),
        holes=holes,
        goal_pos=goal_pos,
        env_type="frozenlake",
    )


def extract_primitive_skill_grid_state(env) -> Optional[GridState]:
    """Extract 2.5D workspace state from a Lite PrimitiveSkill wrapper.

    Coordinates are stored in millimeters, matching the prompt format exposed by
    ``PrimitiveSkill._render``.  The x-y workspace is discretized into a grid;
    z values remain continuous metadata for reward shaping and text/debug logs.
    """
    handle_info = getattr(env, "_handle_info", None)
    inner = getattr(env, "env", None)
    last_info = getattr(env, "last_info", None)
    if handle_info is None or inner is None or last_info is None:
        return None

    state_keys = getattr(env, "state_keys", [])
    structured = handle_info(
        dict(last_info),
        state_keys=state_keys,
        mask_success=False,
        env=inner,
    )

    positions: Dict[str, Tuple[float, float, float]] = {}
    for name, value in structured.get("obj_positions", {}).items():
        try:
            positions[str(name)] = _as_xyz_tuple(value)
        except (TypeError, ValueError):
            continue
    if not positions:
        return None

    targets = {
        name: pos for name, pos in positions.items() if _is_target_position_name(name)
    }

    get_workspace = getattr(env, "_get_workspace_limits", None)
    if callable(get_workspace):
        workspace_x, workspace_y, workspace_z = get_workspace(inner)
    else:
        workspace_x = tuple(np.asarray(getattr(inner, "workspace_x")) * 1000.0)
        workspace_y = tuple(np.asarray(getattr(inner, "workspace_y")) * 1000.0)
        workspace_z = tuple(np.asarray(getattr(inner, "workspace_z")) * 1000.0)

    cfg = getattr(env, "cfg", None)
    env_id = getattr(cfg, "env_id", getattr(inner, "spec", None))
    if not isinstance(env_id, str):
        env_id = getattr(getattr(inner, "spec", None), "id", "PrimitiveSkill")

    grid_size = _coerce_grid_size(getattr(cfg, "workspace_grid_size", None))
    return GridState(
        grid_size=grid_size,
        env_type="primitive_skill",
        task_id=env_id,
        workspace_x=_as_range_tuple(workspace_x),
        workspace_y=_as_range_tuple(workspace_y),
        workspace_z=_as_range_tuple(workspace_z),
        object_positions=positions,
        target_positions=targets,
        other_info=_jsonable(structured.get("other_info", {})),
    )


def extract_navigation_grid_state(env) -> Optional[GridState]:
    """Extract GridState from a local NavigationEnv with an active THOR controller.

    The controller's reachable-position grid is projected to a coarser 2-D
    floor plan (step = ``nav_grid_step`` from env config, default 0.25 m).
    """
    controller = getattr(env, "_controller", None)
    if controller is None:
        return None
    episode = getattr(env, "_episode_data", None)
    if episode is None:
        return None

    meta = controller.last_event.metadata
    agent = meta["agent"]
    agent_x = agent["position"]["x"]
    agent_z = agent["position"]["z"]
    rotation = agent["rotation"]["y"]
    horizon = agent.get("cameraHorizon", 0.0)

    cfg = getattr(env, "cfg", None)
    grid_step = float(getattr(cfg, "nav_grid_step", 0.25))

    reachable = getattr(env, "_reachable_cache", None)
    if reachable is None:
        ev = controller.step(action="GetReachablePositions")
        reachable = ev.metadata["actionReturn"]
        try:
            env._reachable_cache = reachable
        except AttributeError:
            pass

    if not reachable:
        return None

    xs = [p["x"] for p in reachable]
    zs = [p["z"] for p in reachable]
    x_min, x_max = min(xs), max(xs)
    z_min, z_max = min(zs), max(zs)

    cols = max(int(round((x_max - x_min) / grid_step)) + 1, 1)
    rows = max(int(round((z_max - z_min) / grid_step)) + 1, 1)
    rows, cols = min(rows, 80), min(cols, 80)

    walls = np.ones((rows, cols), dtype=bool)
    for p in reachable:
        c = int(round((p["x"] - x_min) / grid_step))
        r = int(round((z_max - p["z"]) / grid_step))
        if 0 <= r < rows and 0 <= c < cols:
            walls[r, c] = False

    def _to_cell(x: float, z: float) -> Tuple[int, int]:
        c = int(round((x - x_min) / grid_step))
        r = int(round((z_max - z) / grid_step))
        return (max(0, min(rows - 1, r)), max(0, min(cols - 1, c)))

    player_pos = _to_cell(agent_x, agent_z)
    tp = episode["target_position"]
    goal_pos = _to_cell(tp["x"], tp["z"])

    targets = np.zeros((rows, cols), dtype=bool)
    targets[goal_pos] = True

    return GridState(
        grid_size=(rows, cols),
        player_pos=player_pos,
        walls=walls,
        targets=targets,
        goal_pos=goal_pos,
        agent_rotation=float(rotation),
        agent_horizon=float(horizon),
        env_type="navigation",
        other_info={
            "distance_to_target": float(
                ((agent_x - tp["x"]) ** 2 + (agent_z - tp["z"]) ** 2) ** 0.5
            ),
        },
    )


def _grid_state_from_info(info: Dict[str, Any]) -> Optional[GridState]:
    """Reconstruct a GridState from a serialised dict embedded in step info.

    ``PrimitiveSkill`` (and thus the remote service that wraps it) stores a
    ``"grid_state"`` key in the info dict returned by ``step``/``reset``.
    """
    gsd = info.get("grid_state") if isinstance(info, dict) else None
    if gsd is None or not isinstance(gsd, dict):
        return None
    try:
        return GridState.from_dict(gsd)
    except Exception:
        return None


def _has_primitive_skill_attrs(env) -> bool:
    """Heuristic: does *env* look like a PrimitiveSkill wrapper?"""
    return (
        callable(getattr(env, "_handle_info", None))
        and getattr(env, "env", None) is not None
        and hasattr(env, "last_info")
    )


def extract_grid_state(
    env,
    env_name: str,
    *,
    step_info: Optional[Dict[str, Any]] = None,
) -> Optional[GridState]:
    """Auto-detect environment type and extract structured state.

    Detection order:
    1. Cached ``_cached_grid_state`` on the env (set by PrimitiveSkill).
    2. Serialised ``grid_state`` dict inside *step_info* (remote mode).
    3. Name-based routing (existing behaviour).
    4. Attribute-based fallback for PrimitiveSkill wrappers whose *env_name*
       does not contain ``"primitive"`` (e.g. ``RemoteEnv``).
    """
    # Fast path: cached GridState on the env object
    cached = getattr(env, "_cached_grid_state", None)
    if isinstance(cached, GridState):
        return cached

    # Data path: grid_state serialised in step/reset info (remote mode)
    if step_info is not None:
        from_info = _grid_state_from_info(step_info)
        if from_info is not None:
            return from_info

    # Fallback: check _last_info cached on RemoteEnv clients so callers
    # that don't pass step_info (e.g. gym_agent_loop) still work.
    last_info = getattr(env, "_last_info", None)
    if last_info is not None:
        from_info = _grid_state_from_info(last_info)
        if from_info is not None:
            return from_info

    try:
        name = env_name.lower()
        if "sokoban" in name:
            return extract_sokoban_grid_state(env)
        if "frozen" in name or "lake" in name:
            return extract_frozenlake_grid_state(env)
        if "primitive" in name:
            return extract_primitive_skill_grid_state(env)
        if "navigation" in name:
            return extract_navigation_grid_state(env)

        # Attribute-based fallback: covers RemoteEnv wrapping PrimitiveSkill
        if _has_primitive_skill_attrs(env):
            return extract_primitive_skill_grid_state(env)
    except Exception:
        pass
    return None
