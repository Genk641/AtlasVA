"""
Visual-aware Reward: dense per-turn reward derived from visual atlas knowledge.

For 2D grid tasks this rewards movement toward affinity cells and away from
danger cells.  For PrimitiveSkill it uses a 2.5D workspace abstraction: object
x-y positions are scored against workspace heatmaps while z/task metadata is
used to estimate manipulation progress.  For Navigation (AI2-THOR) an
additional rotation-alignment component rewards turning toward the goal.
"""

import math
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from .grid_state import GridState, primitive_dynamic_items
from .heatmap_generator import HeatmapGenerator


XYZ = Tuple[float, float, float]


def _angle_diff(a: float, b: float) -> float:
    """Signed shortest angular difference *a - b* in degrees (range -180..180)."""
    d = (a - b) % 360.0
    return d - 360.0 if d > 180.0 else d


def _bearing_to_goal(
    player_pos: Tuple[int, int],
    goal_pos: Tuple[int, int],
) -> Optional[float]:
    """Return THOR-convention bearing (degrees) from *player_pos* to *goal_pos*.

    Grid row increases as z decreases (south), col increases as x increases
    (east).  THOR rotation: 0 = +z (north), 90 = +x (east).
    """
    dr = goal_pos[0] - player_pos[0]
    dc = goal_pos[1] - player_pos[1]
    if dr == 0 and dc == 0:
        return None
    dx = float(dc)
    dz = -float(dr)
    return math.degrees(math.atan2(dx, dz)) % 360.0


def compute_visual_reward(
    prev_gs: GridState,
    curr_gs: GridState,
    heatmap_gen: HeatmapGenerator,
    danger_weight: float = 0.3,
    affinity_weight: float = 0.3,
    rotation_weight: float = 0.15,
) -> Tuple[float, Dict[str, Any]]:
    """Compute a single-turn visual-aware shaping reward."""
    if prev_gs.env_type == "primitive_skill" or curr_gs.env_type == "primitive_skill":
        return _compute_primitive_visual_reward(
            prev_gs=prev_gs,
            curr_gs=curr_gs,
            heatmap_gen=heatmap_gen,
            danger_weight=danger_weight,
            affinity_weight=affinity_weight,
        )

    reward = 0.0
    info: Dict[str, Any] = {}

    rows, cols = curr_gs.grid_size

    # ------------------------------------------------------------------
    # 1. Danger avoidance
    # ------------------------------------------------------------------
    danger_map = heatmap_gen.compute_danger_heatmap(curr_gs)

    r_danger = 0.0
    if curr_gs.player_pos is not None:
        pr, pc = curr_gs.player_pos
        if 0 <= pr < rows and 0 <= pc < cols:
            danger_at_player = float(np.clip(danger_map[pr, pc], 0.0, 1.0))
            r_danger = -danger_at_player
            info["visual_reward/danger_score"] = danger_at_player

    # For Sokoban: also penalise pushing a box into a danger cell.
    if (
        curr_gs.boxes.size > 0
        and curr_gs.boxes.shape == (rows, cols)
        and prev_gs.boxes.size > 0
        and prev_gs.boxes.shape == (rows, cols)
    ):
        new_box_mask = curr_gs.boxes & ~prev_gs.boxes
        if new_box_mask.any():
            box_danger = float(np.max(danger_map[new_box_mask]))
            r_danger -= box_danger
            info["visual_reward/box_danger"] = box_danger

    info["visual_reward/r_danger"] = r_danger

    # ------------------------------------------------------------------
    # 2. Affinity following
    # ------------------------------------------------------------------
    affinity_map = heatmap_gen.compute_affinity_heatmap(curr_gs)

    r_affinity = 0.0
    if prev_gs.player_pos is not None and curr_gs.player_pos is not None:
        pr_old, pc_old = prev_gs.player_pos
        pr_new, pc_new = curr_gs.player_pos
        if (
            0 <= pr_old < rows
            and 0 <= pc_old < cols
            and 0 <= pr_new < rows
            and 0 <= pc_new < cols
        ):
            old_aff = float(affinity_map[pr_old, pc_old])
            new_aff = float(affinity_map[pr_new, pc_new])
            r_affinity = new_aff - old_aff
            info["visual_reward/affinity_delta"] = r_affinity

    info["visual_reward/r_affinity"] = r_affinity

    # ------------------------------------------------------------------
    # 3. Navigation rotation alignment
    # ------------------------------------------------------------------
    r_rotation = 0.0
    if (
        curr_gs.env_type == "navigation"
        and curr_gs.agent_rotation is not None
        and prev_gs.agent_rotation is not None
        and curr_gs.goal_pos is not None
        and curr_gs.player_pos is not None
    ):
        bearing = _bearing_to_goal(curr_gs.player_pos, curr_gs.goal_pos)
        if bearing is not None:
            prev_err = abs(_angle_diff(prev_gs.agent_rotation, bearing))
            curr_err = abs(_angle_diff(curr_gs.agent_rotation, bearing))
            r_rotation = (prev_err - curr_err) / 180.0
            info["visual_reward/rotation_prev_err"] = prev_err
            info["visual_reward/rotation_curr_err"] = curr_err
            info["visual_reward/rotation_delta"] = r_rotation

    info["visual_reward/r_rotation"] = r_rotation

    reward = (
        danger_weight * r_danger
        + affinity_weight * r_affinity
        + rotation_weight * r_rotation
    )
    info["visual_reward/total"] = reward
    return reward, info


# ---------------------------------------------------------------------------
# PrimitiveSkill 2.5D reward helpers
# ---------------------------------------------------------------------------

def _compute_primitive_visual_reward(
    prev_gs: GridState,
    curr_gs: GridState,
    heatmap_gen: HeatmapGenerator,
    danger_weight: float,
    affinity_weight: float,
) -> Tuple[float, Dict[str, Any]]:
    info: Dict[str, Any] = {"visual_reward/mode": "primitive_skill_2_5d"}

    danger_map = heatmap_gen.compute_danger_heatmap(curr_gs)
    affinity_map = heatmap_gen.compute_affinity_heatmap(curr_gs)

    r_danger, danger_info = _primitive_danger_component(prev_gs, curr_gs, danger_map, heatmap_gen)
    r_affinity, affinity_info = _primitive_affinity_component(prev_gs, curr_gs, affinity_map, heatmap_gen)

    reward = danger_weight * r_danger + affinity_weight * r_affinity
    info.update(danger_info)
    info.update(affinity_info)
    info["visual_reward/r_danger"] = r_danger
    info["visual_reward/r_affinity"] = r_affinity
    info["visual_reward/total"] = reward
    return reward, info


def _primitive_danger_component(
    prev_gs: GridState,
    curr_gs: GridState,
    danger_map: np.ndarray,
    heatmap_gen: HeatmapGenerator,
) -> Tuple[float, Dict[str, Any]]:
    deltas: List[float] = []
    final_vals: List[float] = []
    curr_items = dict(primitive_dynamic_items(curr_gs))
    prev_items = dict(primitive_dynamic_items(prev_gs))

    for name, curr_pos in curr_items.items():
        prev_pos = prev_items.get(name)
        if prev_pos is None:
            continue
        old_val = _heatmap_value(danger_map, _primitive_xy_to_cell(heatmap_gen, curr_gs, prev_pos))
        new_val = _heatmap_value(danger_map, _primitive_xy_to_cell(heatmap_gen, curr_gs, curr_pos))
        if old_val is None or new_val is None:
            continue
        deltas.append(new_val - old_val)
        final_vals.append(new_val)

    if not deltas:
        return 0.0, {}

    positive_delta = [max(0.0, d) for d in deltas]
    r_danger = -float(np.mean(positive_delta))
    return r_danger, {
        "visual_reward/primitive_danger_delta_mean": float(np.mean(deltas)),
        "visual_reward/primitive_final_danger_mean": float(np.mean(final_vals)) if final_vals else 0.0,
    }


def _primitive_affinity_component(
    prev_gs: GridState,
    curr_gs: GridState,
    affinity_map: np.ndarray,
    heatmap_gen: HeatmapGenerator,
) -> Tuple[float, Dict[str, Any]]:
    aff_deltas: List[float] = []
    curr_items = dict(primitive_dynamic_items(curr_gs))
    prev_items = dict(primitive_dynamic_items(prev_gs))

    for name, curr_pos in curr_items.items():
        prev_pos = prev_items.get(name)
        if prev_pos is None:
            continue
        old_aff = _heatmap_value(affinity_map, _primitive_xy_to_cell(heatmap_gen, curr_gs, prev_pos))
        new_aff = _heatmap_value(affinity_map, _primitive_xy_to_cell(heatmap_gen, curr_gs, curr_pos))
        if old_aff is None or new_aff is None:
            continue
        aff_deltas.append(new_aff - old_aff)

    heatmap_progress = float(np.mean(aff_deltas)) if aff_deltas else 0.0

    prev_dist = _mean_goal_distance(prev_gs)
    curr_dist = _mean_goal_distance(curr_gs)
    goal_progress = 0.0
    if prev_dist is not None and curr_dist is not None:
        goal_progress = prev_dist - curr_dist

    stage_delta = _stage_success_count(curr_gs) - _stage_success_count(prev_gs)
    r_affinity = heatmap_progress + goal_progress + 0.5 * max(0, stage_delta)

    return r_affinity, {
        "visual_reward/primitive_affinity_delta_mean": heatmap_progress,
        "visual_reward/primitive_goal_progress": goal_progress,
        "visual_reward/primitive_stage_delta": float(stage_delta),
    }


def _primitive_xy_to_cell(
    heatmap_gen: HeatmapGenerator,
    gs: GridState,
    pos: XYZ,
) -> Optional[Tuple[int, int]]:
    return heatmap_gen._primitive_xy_to_cell(gs, pos)


def _heatmap_value(hmap: np.ndarray, cell: Optional[Tuple[int, int]]) -> Optional[float]:
    if cell is None:
        return None
    r, c = cell
    if 0 <= r < hmap.shape[0] and 0 <= c < hmap.shape[1]:
        return float(np.clip(hmap[r, c], 0.0, 1.0))
    return None


def _target_pairs(gs: GridState) -> Dict[str, XYZ]:
    task = (gs.task_id or "").lower()
    objs = gs.object_positions
    targets: Dict[str, XYZ] = {}

    if "align" in task:
        for name, pos in primitive_dynamic_items(gs):
            if "cube" in name.lower():
                targets[name] = (0.0, pos[1], pos[2])
        return targets

    if "place" in task:
        mapping = {
            "red_cube_position": "left_target_position",
            "green_cube_position": "right_target_position",
        }
        for obj_name, target_name in mapping.items():
            if obj_name in objs and target_name in objs:
                targets[obj_name] = objs[target_name]
        return targets

    if "drawer" in task:
        if "apple_position" in objs and "drawer_position" in objs:
            targets["apple_position"] = objs["drawer_position"]
        return targets

    if "stack" in task:
        cube_size = _cube_size_mm(gs)
        if "red_cube_position" in objs and "green_cube_position" in objs:
            green = objs["green_cube_position"]
            targets["red_cube_position"] = (green[0], green[1], green[2] + cube_size)
        if "purple_cube_position" in objs and "red_cube_position" in objs:
            red = objs["red_cube_position"]
            targets["purple_cube_position"] = (red[0], red[1], red[2] + cube_size)
        return targets

    # Generic fallback: pair each dynamic object with the closest target
    if gs.target_positions:
        target_list = list(gs.target_positions.values())
        if len(target_list) == 1:
            target = target_list[0]
            for name, _ in primitive_dynamic_items(gs):
                targets[name] = target
        else:
            for name, pos in primitive_dynamic_items(gs):
                best = min(
                    target_list,
                    key=lambda t: sum((a - b) ** 2 for a, b in zip(pos, t)),
                )
                targets[name] = best
    return targets


def _mean_goal_distance(gs: GridState) -> Optional[float]:
    pairs = _target_pairs(gs)
    if not pairs:
        return None
    diag = _workspace_diag_mm(gs)
    vals = []
    for obj_name, target_pos in pairs.items():
        obj_pos = gs.object_positions.get(obj_name)
        if obj_pos is None:
            continue
        vals.append(float(np.linalg.norm(np.asarray(obj_pos) - np.asarray(target_pos)) / diag))
    if not vals:
        return None
    return float(np.mean(vals))


def _workspace_diag_mm(gs: GridState) -> float:
    ranges = []
    if gs.workspace_x is not None:
        ranges.append(gs.workspace_x[1] - gs.workspace_x[0])
    if gs.workspace_y is not None:
        ranges.append(gs.workspace_y[1] - gs.workspace_y[0])
    if gs.workspace_z is not None:
        ranges.append(gs.workspace_z[1] - gs.workspace_z[0])
    if not ranges:
        return 1.0
    return max(float(np.linalg.norm(ranges)), 1.0)


def _cube_size_mm(gs: GridState) -> float:
    raw = gs.other_info.get("cube_size", 40.0) if gs.other_info else 40.0
    try:
        arr = np.asarray(raw, dtype=float).reshape(-1)
        if arr.size > 0:
            return float(max(np.max(arr), 1.0))
    except (TypeError, ValueError):
        pass
    return 40.0


def _stage_success_count(gs: GridState) -> int:
    if not gs.other_info:
        return 0
    count = 0
    for key, value in gs.other_info.items():
        lname = str(key).lower()
        if not (lname.startswith("stage") and "success" in lname):
            continue
        if _truthy(value):
            count += 1
    return count


def _truthy(value: Any) -> bool:
    if isinstance(value, str):
        return value.lower() in {"true", "1", "yes"}
    try:
        arr = np.asarray(value).reshape(-1)
        if arr.size == 0:
            return False
        return bool(np.any(arr.astype(bool)))
    except (TypeError, ValueError):
        return bool(value)
