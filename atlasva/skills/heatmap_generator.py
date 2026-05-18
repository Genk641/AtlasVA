"""
Spatial heatmap generation from trajectory statistics.

Produces danger-zone and goal-affinity heatmaps that evolve with training.
Each heatmap combines static layout analysis (corners, wall adjacency, BFS
distances) with accumulated trajectory statistics via exponential moving average.
"""

from collections import deque
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from .grid_state import GridState, primitive_dynamic_items


def _safe_font(size: int = 14):
    for name in ("arial.ttf", "Arial.ttf", "DejaVuSans.ttf", "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"):
        try:
            return ImageFont.truetype(name, size)
        except (OSError, IOError):
            continue
    return ImageFont.load_default()


def _short_label(name: str) -> str:
    label = name.replace("_position", "").replace("_cube", "")
    parts = [p for p in label.split("_") if p]
    if not parts:
        return name[:3].upper()
    if len(parts) == 1:
        return parts[0][:3].upper()
    return "".join(p[0].upper() for p in parts[:3])


def _primitive_color(name: str) -> Tuple[int, int, int]:
    lname = name.lower()
    if "red" in lname:
        return (220, 40, 40)
    if "green" in lname:
        return (40, 170, 60)
    if "purple" in lname:
        return (150, 70, 200)
    if "apple" in lname:
        return (210, 40, 40)
    if "drawer" in lname:
        return (120, 90, 60)
    return (40, 100, 220)


class HeatmapGenerator:
    """Generates evolving spatial heatmaps from grid layouts and trajectory statistics."""

    HEATMAP_TYPES = ("danger", "affinity")

    def __init__(
        self,
        default_grid_size: Tuple[int, int] = (6, 6),
        ema_alpha: float = 0.85,
        render_cell_px: int = 40,
    ):
        self.default_grid_size = default_grid_size
        self.ema_alpha = ema_alpha
        self.render_cell_px = render_cell_px

        # Learnable feature weights that evolve with training data
        self.danger_weights: Dict[str, float] = {
            "corner": 1.0,
            "wall_adjacent": 0.3,
            "box_cluster": 0.5,
        }
        self.affinity_weights: Dict[str, float] = {
            "target_proximity": 1.0,
            "open_space": 0.5,
        }

        # EMA accumulators (initialised lazily per grid-size)
        self._failure_pos: Optional[np.ndarray] = None
        self._success_path: Optional[np.ndarray] = None
        self._total_failures: int = 0
        self._total_successes: int = 0
        self._update_count: int = 0
        self._primitive_stats: Dict[str, Dict[str, Any]] = {}

    # ------------------------------------------------------------------
    # Public: per-episode heatmap computation
    # ------------------------------------------------------------------

    def compute_danger_heatmap(self, gs: GridState) -> np.ndarray:
        if gs.env_type == "sokoban":
            h = self._sokoban_danger(gs)
        elif gs.env_type == "frozenlake":
            h = self._frozenlake_danger(gs)
        elif gs.env_type == "primitive_skill":
            h = self._primitive_danger(gs)
        elif gs.env_type == "navigation":
            h = self._navigation_danger(gs)
        else:
            h = np.zeros(gs.grid_size, dtype=np.float32)
        mx = h.max()
        return h / mx if mx > 0 else h

    def compute_affinity_heatmap(self, gs: GridState) -> np.ndarray:
        if gs.env_type == "sokoban":
            h = self._sokoban_affinity(gs)
        elif gs.env_type == "frozenlake":
            h = self._frozenlake_affinity(gs)
        elif gs.env_type == "primitive_skill":
            h = self._primitive_affinity(gs)
        elif gs.env_type == "navigation":
            h = self._navigation_affinity(gs)
        else:
            h = np.zeros(gs.grid_size, dtype=np.float32)
        mx = h.max()
        return h / mx if mx > 0 else h

    def render_all(self, gs: GridState) -> Dict[str, Image.Image]:
        """Return rendered PIL heatmaps keyed by type."""
        danger = self.compute_danger_heatmap(gs)
        affinity = self.compute_affinity_heatmap(gs)
        return {
            "danger": self._render(danger, gs, "danger", "Danger Zones"),
            "affinity": self._render(affinity, gs, "affinity", "Goal Affinity"),
        }

    # ------------------------------------------------------------------
    # Trajectory statistics update (called after each validation)
    # ------------------------------------------------------------------

    def update_from_trajectories(self, trajectory_logs: List[Dict[str, Any]]):
        """Incrementally update statistics from structured trajectory logs.

        Each element should have ``steps`` (list of step dicts, each with
        optional ``grid_state`` dict) and ``success`` (bool).
        """
        for traj in trajectory_logs:
            steps = traj.get("steps", [])
            success = traj.get("success", False)
            if not steps:
                continue

            # Find any step that carries grid state to learn the grid size
            sample_gs = None
            for s in reversed(steps):
                gsd = s.get("grid_state")
                if gsd:
                    sample_gs = GridState.from_dict(gsd)
                    break
            if sample_gs is None:
                continue

            rows, cols = sample_gs.grid_size
            self._ensure_accumulators(rows, cols)

            if not success:
                self._total_failures += 1
                failure_map = np.zeros((rows, cols), dtype=np.float32)
                if sample_gs.env_type == "primitive_skill":
                    stats = self._ensure_primitive_accumulators(sample_gs)
                    stats["failures"] += 1
                    stats["updates"] += 1
                    for _, pos in self._primitive_dynamic_items(sample_gs):
                        cell = self._primitive_xy_to_cell(sample_gs, pos)
                        if cell is not None:
                            failure_map[cell] += 1.0
                    if failure_map.max() > 0:
                        failure_map /= failure_map.max()
                        stats["failure_pos"] = self.ema_alpha * stats["failure_pos"] + (1 - self.ema_alpha) * failure_map
                elif sample_gs.boxes.size > 0 and sample_gs.boxes.shape == (rows, cols):
                    failure_map = sample_gs.boxes.astype(np.float32)
                    if failure_map.max() > 0:
                        failure_map /= failure_map.max()
                        self._failure_pos = self.ema_alpha * self._failure_pos + (1 - self.ema_alpha) * failure_map
            else:
                self._total_successes += 1
                path = np.zeros((rows, cols), dtype=np.float32)
                if sample_gs.env_type == "primitive_skill":
                    stats = self._ensure_primitive_accumulators(sample_gs)
                    stats["successes"] += 1
                    stats["updates"] += 1
                else:
                    stats = None
                for s in steps:
                    gsd = s.get("grid_state")
                    if not gsd:
                        continue
                    step_gs = GridState.from_dict(gsd)
                    if step_gs.env_type == "primitive_skill":
                        for _, pos in self._primitive_dynamic_items(step_gs):
                            cell = self._primitive_xy_to_cell(step_gs, pos)
                            if cell is not None:
                                path[cell] += 1.0
                    elif step_gs.player_pos:
                        r, c = step_gs.player_pos
                        if 0 <= r < rows and 0 <= c < cols:
                            path[r, c] += 1.0
                if path.max() > 0:
                    path /= path.max()
                    if stats is not None:
                        stats["success_path"] = self.ema_alpha * stats["success_path"] + (1 - self.ema_alpha) * path
                    else:
                        self._success_path = self.ema_alpha * self._success_path + (1 - self.ema_alpha) * path

        self._update_count += 1

    # ------------------------------------------------------------------
    # Persistence
    # ------------------------------------------------------------------

    def get_state(self) -> Dict[str, Any]:
        state: Dict[str, Any] = {
            "danger_weights": self.danger_weights,
            "affinity_weights": self.affinity_weights,
            "ema_alpha": self.ema_alpha,
            "total_failures": self._total_failures,
            "total_successes": self._total_successes,
            "update_count": self._update_count,
        }
        if self._failure_pos is not None:
            state["failure_pos"] = self._failure_pos.tolist()
        if self._success_path is not None:
            state["success_path"] = self._success_path.tolist()
        if self._primitive_stats:
            state["primitive_stats"] = {
                key: {
                    "failure_pos": val["failure_pos"].tolist(),
                    "success_path": val["success_path"].tolist(),
                    "failures": val["failures"],
                    "successes": val["successes"],
                    "updates": val["updates"],
                }
                for key, val in self._primitive_stats.items()
            }
        return state

    def load_state(self, state: Dict[str, Any]):
        self.danger_weights = state.get("danger_weights", self.danger_weights)
        self.affinity_weights = state.get("affinity_weights", self.affinity_weights)
        self.ema_alpha = state.get("ema_alpha", self.ema_alpha)
        self._total_failures = state.get("total_failures", 0)
        self._total_successes = state.get("total_successes", 0)
        self._update_count = state.get("update_count", 0)
        if "failure_pos" in state:
            self._failure_pos = np.array(state["failure_pos"], dtype=np.float32)
        if "success_path" in state:
            self._success_path = np.array(state["success_path"], dtype=np.float32)
        self._primitive_stats = {}
        for key, val in state.get("primitive_stats", {}).items():
            self._primitive_stats[key] = {
                "failure_pos": np.array(val.get("failure_pos", []), dtype=np.float32),
                "success_path": np.array(val.get("success_path", []), dtype=np.float32),
                "failures": int(val.get("failures", 0)),
                "successes": int(val.get("successes", 0)),
                "updates": int(val.get("updates", 0)),
            }

    # ------------------------------------------------------------------
    # Internals – layout analysis
    # ------------------------------------------------------------------

    def _ensure_accumulators(self, rows: int, cols: int):
        shape = (rows, cols)
        if self._failure_pos is None or self._failure_pos.shape != shape:
            self._failure_pos = np.zeros(shape, dtype=np.float32)
        if self._success_path is None or self._success_path.shape != shape:
            self._success_path = np.zeros(shape, dtype=np.float32)

    def _blend_stats(self, base: np.ndarray, stat_map: Optional[np.ndarray], count: int, rows: int, cols: int) -> np.ndarray:
        """Blend static analysis with accumulated statistics."""
        if stat_map is None or stat_map.shape != (rows, cols) or count == 0:
            return base
        normed = stat_map / max(stat_map.max(), 1e-8)
        blend = min(self._update_count / 10.0, 0.7)
        return (1 - blend) * base + blend * normed


    # ------------------------------------------------------------------
    # PrimitiveSkill 2.5D workspace heatmaps
    # ------------------------------------------------------------------

    @staticmethod
    def _primitive_dynamic_items(gs: GridState) -> List[Tuple[str, Tuple[float, float, float]]]:
        return primitive_dynamic_items(gs)

    @staticmethod
    def _primitive_workspace(gs: GridState) -> Optional[Tuple[float, float, float, float]]:
        if gs.workspace_x is None or gs.workspace_y is None:
            return None
        x0, x1 = gs.workspace_x
        y0, y1 = gs.workspace_y
        if x1 <= x0 or y1 <= y0:
            return None
        return float(x0), float(x1), float(y0), float(y1)

    def _primitive_stat_key(self, gs: GridState) -> str:
        return (
            f"{gs.task_id or 'PrimitiveSkill'}|"
            f"grid={tuple(gs.grid_size)}|"
            f"x={tuple(gs.workspace_x or ())}|"
            f"y={tuple(gs.workspace_y or ())}"
        )

    def _ensure_primitive_accumulators(self, gs: GridState) -> Dict[str, Any]:
        rows, cols = gs.grid_size
        key = self._primitive_stat_key(gs)
        stats = self._primitive_stats.get(key)
        shape = (rows, cols)
        if (
            stats is None
            or stats["failure_pos"].shape != shape
            or stats["success_path"].shape != shape
        ):
            stats = {
                "failure_pos": np.zeros(shape, dtype=np.float32),
                "success_path": np.zeros(shape, dtype=np.float32),
                "failures": 0,
                "successes": 0,
                "updates": 0,
            }
            self._primitive_stats[key] = stats
        return stats

    def _primitive_blend_stats(
        self,
        gs: GridState,
        base: np.ndarray,
        stat_name: str,
        count_name: str,
    ) -> np.ndarray:
        stats = self._primitive_stats.get(self._primitive_stat_key(gs))
        rows, cols = gs.grid_size
        if not stats or stats.get(count_name, 0) == 0:
            return base
        stat_map = stats.get(stat_name)
        if stat_map is None or stat_map.shape != (rows, cols):
            return base
        normed = stat_map / max(float(stat_map.max()), 1e-8)
        blend = min(stats.get("updates", 0) / 10.0, 0.7)
        return (1 - blend) * base + blend * normed

    def _primitive_xy_to_cell(
        self,
        gs: GridState,
        pos: Tuple[float, float, float],
    ) -> Optional[Tuple[int, int]]:
        workspace = self._primitive_workspace(gs)
        if workspace is None:
            return None
        x0, x1, y0, y1 = workspace
        rows, cols = gs.grid_size
        x, y = float(pos[0]), float(pos[1])
        if x < x0 or x > x1 or y < y0 or y > y1:
            return None
        col = min(int((x - x0) / max(x1 - x0, 1e-6) * cols), cols - 1)
        row = min(int((y1 - y) / max(y1 - y0, 1e-6) * rows), rows - 1)
        return max(0, row), max(0, col)

    def _primitive_cell_center_xy(self, gs: GridState, row: int, col: int) -> Tuple[float, float]:
        """Return the workspace (x, y) at the centre of grid cell (row, col).

        Consistent with ``_primitive_xy_to_cell``: forward maps with
        ``col = floor(frac_x * cols)`` clamped, so reverse uses ``(col+0.5)/cols``.
        """
        workspace = self._primitive_workspace(gs)
        if workspace is None:
            return float(col), float(row)
        x0, x1, y0, y1 = workspace
        rows, cols = gs.grid_size
        x = x0 + (col + 0.5) / cols * (x1 - x0)
        y = y1 - (row + 0.5) / rows * (y1 - y0)
        return x, y

    def _primitive_target_points(self, gs: GridState) -> List[Tuple[float, float, float]]:
        task = (gs.task_id or "").lower()
        if gs.target_positions:
            return list(gs.target_positions.values())
        if "drawer" in task and "drawer_position" in gs.object_positions:
            return [gs.object_positions["drawer_position"]]
        if "stack" in task:
            targets: List[Tuple[float, float, float]] = []
            if "green_cube_position" in gs.object_positions:
                targets.append(gs.object_positions["green_cube_position"])
            if "red_cube_position" in gs.object_positions:
                targets.append(gs.object_positions["red_cube_position"])
            return targets
        return []

    def _primitive_danger(self, gs: GridState) -> np.ndarray:
        rows, cols = gs.grid_size
        danger = np.zeros((rows, cols), dtype=np.float32)

        edge_scale = max(min(rows, cols) / 4.0, 1.0)
        for r in range(rows):
            for c in range(cols):
                dist_to_edge = min(r, c, rows - 1 - r, cols - 1 - c)
                danger[r, c] = 0.35 * max(0.0, 1.0 - dist_to_edge / edge_scale)

        if gs.workspace_z is not None:
            z0, z1 = gs.workspace_z
            z_range = max(z1 - z0, 1e-6)
            for _, pos in self._primitive_dynamic_items(gs):
                cell = self._primitive_xy_to_cell(gs, pos)
                if cell is None:
                    continue
                z = pos[2]
                if z < z0 or z > z1:
                    danger[cell] = max(danger[cell], 1.0)
                else:
                    margin = min(z - z0, z1 - z) / z_range
                    z_risk = max(0.0, 0.4 * (1.0 - margin * 4.0))
                    danger[cell] = max(danger[cell], z_risk)

        return self._primitive_blend_stats(gs, danger, "failure_pos", "failures")

    def _primitive_affinity(self, gs: GridState) -> np.ndarray:
        rows, cols = gs.grid_size
        affinity = np.zeros((rows, cols), dtype=np.float32)
        workspace = self._primitive_workspace(gs)
        if workspace is None:
            return affinity

        x0, x1, y0, y1 = workspace
        width = max(x1 - x0, 1e-6)
        height = max(y1 - y0, 1e-6)
        task = (gs.task_id or "").lower()

        if "align" in task:
            sigma_x = max(width / 10.0, 10.0)
            for r in range(rows):
                for c in range(cols):
                    x, _ = self._primitive_cell_center_xy(gs, r, c)
                    affinity[r, c] = np.exp(-0.5 * (abs(x) / sigma_x) ** 2)
        else:
            targets = self._primitive_target_points(gs)
            if not targets:
                return self._primitive_blend_stats(gs, affinity, "success_path", "successes")
            sigma = max(min(width, height) / 5.0, 25.0)
            for r in range(rows):
                for c in range(cols):
                    x, y = self._primitive_cell_center_xy(gs, r, c)
                    val = 0.0
                    for tx, ty, _ in targets:
                        dist2 = (x - tx) ** 2 + (y - ty) ** 2
                        val += np.exp(-dist2 / (2.0 * sigma ** 2))
                    affinity[r, c] = val

        return self._primitive_blend_stats(gs, affinity, "success_path", "successes")

    # -- Sokoban --

    def _sokoban_danger(self, gs: GridState) -> np.ndarray:
        rows, cols = gs.grid_size
        danger = np.zeros((rows, cols), dtype=np.float32)
        walls = gs.walls
        w_corner = self.danger_weights["corner"]
        w_wadj = self.danger_weights["wall_adjacent"]
        w_cluster = self.danger_weights["box_cluster"]

        for r in range(rows):
            for c in range(cols):
                if walls[r, c]:
                    continue
                adj_dirs: List[str] = []
                for dr, dc, d in [(-1, 0, "N"), (1, 0, "S"), (0, -1, "W"), (0, 1, "E")]:
                    nr, nc = r + dr, c + dc
                    if nr < 0 or nr >= rows or nc < 0 or nc >= cols or walls[nr, nc]:
                        adj_dirs.append(d)

                # Corner: perpendicular wall pair on a non-target cell
                is_corner = any(
                    d1 in adj_dirs and d2 in adj_dirs
                    for d1, d2 in [("N", "W"), ("N", "E"), ("S", "W"), ("S", "E")]
                )
                if is_corner and not gs.targets[r, c]:
                    danger[r, c] += w_corner

                if adj_dirs:
                    danger[r, c] += w_wadj * len(adj_dirs) / 4.0

                # Adjacent box cluster risk
                if gs.boxes.size > 0 and gs.boxes.shape == (rows, cols) and gs.boxes[r, c]:
                    adj_boxes = sum(
                        1
                        for dr, dc in [(-1, 0), (1, 0), (0, -1), (0, 1)]
                        if 0 <= r + dr < rows and 0 <= c + dc < cols and gs.boxes[r + dr, c + dc]
                    )
                    danger[r, c] += w_cluster * adj_boxes / 4.0

        return self._blend_stats(danger, self._failure_pos, self._total_failures, rows, cols)

    def _sokoban_affinity(self, gs: GridState) -> np.ndarray:
        rows, cols = gs.grid_size
        if gs.targets.size == 0 or not gs.targets.any():
            return np.zeros((rows, cols), dtype=np.float32)

        target_cells = list(zip(*np.where(gs.targets)))
        dist = np.full((rows, cols), float("inf"))
        q: deque = deque()
        for rc in target_cells:
            dist[rc] = 0
            q.append(rc)
        while q:
            r, c = q.popleft()
            for dr, dc in [(-1, 0), (1, 0), (0, -1), (0, 1)]:
                nr, nc = r + dr, c + dc
                if 0 <= nr < rows and 0 <= nc < cols and not gs.walls[nr, nc] and dist[r, c] + 1 < dist[nr, nc]:
                    dist[nr, nc] = dist[r, c] + 1
                    q.append((nr, nc))

        reachable = dist < float("inf")
        max_d = dist[reachable].max() if reachable.any() else 1.0
        affinity = np.where(reachable & ~gs.walls, 1.0 - dist / (max_d + 1), 0).astype(np.float32)
        return self._blend_stats(affinity, self._success_path, self._total_successes, rows, cols)

    # -- FrozenLake --

    def _frozenlake_danger(self, gs: GridState) -> np.ndarray:
        rows, cols = gs.grid_size
        danger = np.zeros((rows, cols), dtype=np.float32)
        if gs.holes.size == 0:
            return danger
        danger[gs.holes] = 1.0
        for r in range(rows):
            for c in range(cols):
                if gs.holes[r, c]:
                    continue
                adj = sum(
                    1
                    for dr, dc in [(-1, 0), (1, 0), (0, -1), (0, 1)]
                    if 0 <= r + dr < rows and 0 <= c + dc < cols and gs.holes[r + dr, c + dc]
                )
                if adj:
                    danger[r, c] = 0.25 + 0.2 * adj
        return danger

    def _frozenlake_affinity(self, gs: GridState) -> np.ndarray:
        rows, cols = gs.grid_size
        if gs.goal_pos is None:
            return np.zeros((rows, cols), dtype=np.float32)

        dist = np.full((rows, cols), float("inf"))
        gr, gc = gs.goal_pos
        dist[gr, gc] = 0
        q: deque = deque([(gr, gc)])
        while q:
            r, c = q.popleft()
            for dr, dc in [(-1, 0), (1, 0), (0, -1), (0, 1)]:
                nr, nc = r + dr, c + dc
                if 0 <= nr < rows and 0 <= nc < cols and not gs.holes[nr, nc] and dist[r, c] + 1 < dist[nr, nc]:
                    dist[nr, nc] = dist[r, c] + 1
                    q.append((nr, nc))

        reachable = dist < float("inf")
        max_d = dist[reachable].max() if reachable.any() else 1.0
        return np.where(reachable, 1.0 - dist / (max_d + 1), 0).astype(np.float32)

    # ------------------------------------------------------------------
    # Navigation heatmaps (3D scene projected to 2D floor plan)
    # ------------------------------------------------------------------

    def _navigation_danger(self, gs: GridState) -> np.ndarray:
        """Danger heatmap for Navigation.

        Dead-end cells (3+ adjacent walls/boundaries) are most dangerous;
        narrow corridors (2 adjacent walls) get moderate danger.
        """
        rows, cols = gs.grid_size
        danger = np.zeros((rows, cols), dtype=np.float32)
        walls = gs.walls
        if walls.size == 0 or walls.shape != (rows, cols):
            return danger

        for r in range(rows):
            for c in range(cols):
                if walls[r, c]:
                    continue
                adj_walls = 0
                for dr, dc in [(-1, 0), (1, 0), (0, -1), (0, 1)]:
                    nr, nc = r + dr, c + dc
                    if nr < 0 or nr >= rows or nc < 0 or nc >= cols or walls[nr, nc]:
                        adj_walls += 1
                if adj_walls >= 3:
                    danger[r, c] = 0.8
                elif adj_walls >= 2:
                    danger[r, c] = 0.25

        return self._blend_stats(
            danger, self._failure_pos, self._total_failures, rows, cols,
        )

    def _navigation_affinity(self, gs: GridState) -> np.ndarray:
        """Affinity heatmap for Navigation.

        BFS distance from goal through walkable cells (walls = impassable).
        """
        rows, cols = gs.grid_size
        if gs.goal_pos is None:
            return np.zeros((rows, cols), dtype=np.float32)

        walls = gs.walls
        has_walls = walls.size > 0 and walls.shape == (rows, cols)

        dist = np.full((rows, cols), float("inf"))
        gr, gc = gs.goal_pos
        dist[gr, gc] = 0
        q: deque = deque([(gr, gc)])
        while q:
            r, c = q.popleft()
            for dr, dc in [(-1, 0), (1, 0), (0, -1), (0, 1)]:
                nr, nc = r + dr, c + dc
                if 0 <= nr < rows and 0 <= nc < cols and dist[r, c] + 1 < dist[nr, nc]:
                    if has_walls and walls[nr, nc]:
                        continue
                    dist[nr, nc] = dist[r, c] + 1
                    q.append((nr, nc))

        reachable = dist < float("inf")
        max_d = dist[reachable].max() if reachable.any() else 1.0
        affinity = np.where(
            reachable & (~walls if has_walls else True),
            1.0 - dist / (max_d + 1),
            0,
        ).astype(np.float32)
        return self._blend_stats(
            affinity, self._success_path, self._total_successes, rows, cols,
        )

    # ------------------------------------------------------------------
    # Rendering
    # ------------------------------------------------------------------

    def _render(
        self,
        heatmap: np.ndarray,
        gs: GridState,
        hmap_type: str,
        title: str,
    ) -> Image.Image:
        if gs.env_type == "primitive_skill":
            return self._render_primitive(heatmap, gs, hmap_type, title)

        rows, cols = heatmap.shape
        cs = self.render_cell_px
        title_h = 24 if title else 0
        img = Image.new("RGB", (cols * cs, rows * cs + title_h), (255, 255, 255))
        draw = ImageDraw.Draw(img)

        if title:
            draw.text((4, 2), title, fill=(0, 0, 0), font=_safe_font(14))

        for r in range(rows):
            for c in range(cols):
                x0, y0 = c * cs, r * cs + title_h
                x1, y1 = x0 + cs - 1, y0 + cs - 1

                if gs.walls.size > 0 and gs.walls.shape == (rows, cols) and gs.walls[r, c]:
                    fill = (80, 80, 80)
                else:
                    fill = self._val_to_rgb(float(np.clip(heatmap[r, c], 0, 1)), hmap_type)

                draw.rectangle([x0, y0, x1, y1], fill=fill, outline=(180, 180, 180))

                cx, cy = (x0 + x1) // 2, (y0 + y1) // 2
                mr = max(cs // 6, 3)

                # Target marker (ring)
                if gs.targets.size > 0 and gs.targets.shape == (rows, cols) and gs.targets[r, c]:
                    draw.ellipse([cx - mr, cy - mr, cx + mr, cy + mr], outline=(0, 0, 0), width=2)

                # Box marker (filled square)
                if gs.boxes.size > 0 and gs.boxes.shape == (rows, cols) and gs.boxes[r, c]:
                    br = max(cs // 4, 4)
                    draw.rectangle([cx - br, cy - br, cx + br, cy + br], fill=(139, 69, 19), outline=(0, 0, 0))

                # Player marker (blue dot)
                if gs.player_pos and (r, c) == gs.player_pos:
                    draw.ellipse([cx - mr - 1, cy - mr - 1, cx + mr + 1, cy + mr + 1], fill=(0, 80, 255))

                # Hole marker (black dot) – FrozenLake
                if gs.holes.size > 0 and gs.holes.shape == (rows, cols) and gs.holes[r, c]:
                    draw.ellipse([cx - mr, cy - mr, cx + mr, cy + mr], fill=(0, 0, 0))

                # Goal marker (gold triangle) – FrozenLake
                if gs.goal_pos and (r, c) == gs.goal_pos:
                    draw.polygon(
                        [(cx, cy - mr), (cx + mr, cy + mr), (cx - mr, cy + mr)],
                        fill=(255, 215, 0),
                    )

        return img


    def _render_primitive(
        self,
        heatmap: np.ndarray,
        gs: GridState,
        hmap_type: str,
        title: str,
    ) -> Image.Image:
        rows, cols = heatmap.shape
        cs = self.render_cell_px
        title_h = 42
        img = Image.new("RGB", (cols * cs, rows * cs + title_h), (255, 255, 255))
        draw = ImageDraw.Draw(img)
        font = _safe_font(13)
        small_font = _safe_font(10)

        draw.text((4, 2), title, fill=(0, 0, 0), font=font)
        if gs.workspace_x is not None and gs.workspace_y is not None:
            subtitle = (
                f"XY workspace mm: x[{gs.workspace_x[0]:.0f},{gs.workspace_x[1]:.0f}] "
                f"y[{gs.workspace_y[0]:.0f},{gs.workspace_y[1]:.0f}]"
            )
            draw.text((4, 20), subtitle, fill=(60, 60, 60), font=small_font)

        for r in range(rows):
            for c in range(cols):
                x0, y0 = c * cs, r * cs + title_h
                x1, y1 = x0 + cs - 1, y0 + cs - 1
                fill = self._val_to_rgb(float(np.clip(heatmap[r, c], 0, 1)), hmap_type)
                draw.rectangle([x0, y0, x1, y1], fill=fill, outline=(185, 185, 185))

        def center(cell: Tuple[int, int]) -> Tuple[int, int]:
            r, c = cell
            return c * cs + cs // 2, r * cs + title_h + cs // 2

        for name, pos in gs.target_positions.items():
            cell = self._primitive_xy_to_cell(gs, pos)
            if cell is None:
                continue
            cx, cy = center(cell)
            rr = max(cs // 4, 5)
            draw.ellipse([cx - rr, cy - rr, cx + rr, cy + rr], outline=(0, 110, 0), width=2)
            draw.text((cx - rr, cy - rr - 10), _short_label(name), fill=(0, 80, 0), font=small_font)

        for name, pos in self._primitive_dynamic_items(gs):
            cell = self._primitive_xy_to_cell(gs, pos)
            if cell is None:
                continue
            cx, cy = center(cell)
            rr = max(cs // 5, 4)
            fill = _primitive_color(name)
            draw.ellipse([cx - rr, cy - rr, cx + rr, cy + rr], fill=fill, outline=(0, 0, 0))
            draw.text((cx - rr, cy + rr + 1), _short_label(name), fill=(0, 0, 0), font=small_font)

        return img

    @staticmethod
    def _val_to_rgb(v: float, hmap_type: str) -> Tuple[int, int, int]:
        if hmap_type == "danger":
            if v < 0.5:
                t = v * 2
                return (255, 255, int(255 * (1 - t)))
            t = (v - 0.5) * 2
            return (255, int(255 * (1 - t)), 0)
        if hmap_type == "affinity":
            if v < 0.5:
                t = v * 2
                return (int(255 * (1 - t * 0.5)), 255, int(255 * (1 - t)))
            t = (v - 0.5) * 2
            return (int(128 * (1 - t)), int(255 - 100 * t), 0)
        return (int(255 * (1 - v)), int(255 * (1 - v)), 255)
