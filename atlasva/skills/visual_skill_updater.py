"""
Visual skill evolution coordinator.

Orchestrates the self-evolution cycle:
  1. Collect trajectory logs and validation images
  2. Update heatmap statistics (HeatmapGenerator)
  3. Mine new exemplars (ExemplarMiner)
  4. Optionally prune stale exemplars
  5. Persist updated state

Called by ``RayPPOTrainer._maybe_update_visual_skills()`` after each
validation round.
"""

import os
from typing import Any, Dict, List, Optional

from .visual_skill_memory import VisualSkillMemory


class VisualSkillUpdater:
    """Drives the self-evolution loop for VisualSkillMemory."""

    def __init__(
        self,
        visual_skill_memory: VisualSkillMemory,
        prune_after_n_updates: int = 10,
    ):
        self.memory = visual_skill_memory
        self.prune_after_n_updates = prune_after_n_updates
        self.update_history: List[Dict[str, Any]] = []

    # ------------------------------------------------------------------
    # Main entry point
    # ------------------------------------------------------------------

    def update(
        self,
        trajectory_logs: Optional[List[Dict[str, Any]]] = None,
        sample_images: Optional[List] = None,
        sample_scores: Optional[List[float]] = None,
        sample_outputs: Optional[List[str]] = None,
        val_metrics: Optional[Dict[str, Any]] = None,
        save_dir: Optional[str] = None,
        global_step: int = 0,
    ) -> Dict[str, Any]:
        """Run one full evolution cycle.

        Args:
            trajectory_logs: structured trajectory data with grid_state.
            sample_images:   per-episode image lists from validation.
            sample_scores:   per-episode scalar rewards.
            sample_outputs:  per-episode decoded agent text.
            val_metrics:     validation metric dict.
            save_dir:        directory to persist updated state.
            global_step:     current training step (for filenames).

        Returns:
            Dict of metrics to log (prefixed with ``visual_skill/``).
        """
        metrics: Dict[str, Any] = {}

        # --- Step 1: Update heatmap statistics ---
        heatmap_updated = False
        if trajectory_logs and self.memory.heatmap_generator:
            structured = self._structure_trajectory_logs(trajectory_logs)
            if structured:
                self.memory.heatmap_generator.update_from_trajectories(structured)
                heatmap_updated = True
                metrics["visual_skill/heatmap_updates"] = self.memory.heatmap_generator._update_count
                metrics["visual_skill/heatmap_failures"] = self.memory.heatmap_generator._total_failures
                metrics["visual_skill/heatmap_successes"] = self.memory.heatmap_generator._total_successes

        # --- Step 2: Mine new exemplars ---
        exemplar_mined = 0
        if sample_images and sample_scores and self.memory.exemplar_miner:
            prev_count = self.memory.exemplar_miner.total_count
            self.memory.exemplar_miner.mine_from_validation(
                sample_images=sample_images,
                sample_scores=sample_scores,
                sample_outputs=sample_outputs,
            )
            exemplar_mined = self.memory.exemplar_miner.total_count - prev_count
            metrics["visual_skill/exemplar_positive"] = len(self.memory.exemplar_miner.positive_exemplars)
            metrics["visual_skill/exemplar_negative"] = len(self.memory.exemplar_miner.negative_exemplars)

        # --- Step 3: Pruning ---
        n_updates = len(self.update_history) + 1
        if n_updates % self.prune_after_n_updates == 0:
            self._prune_stale_exemplars()

        # --- Step 4: Persist ---
        if save_dir:
            step_dir = os.path.join(save_dir, f"visual_skills_step{global_step}")
            self.memory.save(step_dir)

        record = {
            "global_step": global_step,
            "heatmap_updated": heatmap_updated,
            "exemplar_mined": exemplar_mined,
        }
        self.update_history.append(record)

        print(
            f"[VisualSkillUpdater] step={global_step} "
            f"heatmap={'Y' if heatmap_updated else 'N'} "
            f"exemplars_new={exemplar_mined}"
        )
        return metrics

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _structure_trajectory_logs(
        raw_logs: List[Dict[str, Any]],
    ) -> List[Dict[str, Any]]:
        """Convert raw per-episode trajectory_log lists into the format
        expected by ``HeatmapGenerator.update_from_trajectories``.

        Each raw log is a list of step dicts (as recorded in AgentData).
        We wrap them with ``steps`` and ``success`` keys.
        """
        structured = []
        for log in raw_logs:
            if isinstance(log, list):
                steps = log
            elif isinstance(log, dict) and "steps" in log:
                steps = log["steps"]
            else:
                continue
            if not steps:
                continue
            success = any(s.get("success", False) for s in steps)
            structured.append({"steps": steps, "success": success})
        return structured

    def _prune_stale_exemplars(self):
        """Remove oldest exemplars beyond the configured limit."""
        miner = self.memory.exemplar_miner
        if miner is None:
            return
        while len(miner.positive_exemplars) > miner.max_positive:
            miner.positive_exemplars.pop(0)
        while len(miner.negative_exemplars) > miner.max_negative:
            miner.negative_exemplars.pop(0)

    def get_summary(self) -> Dict[str, Any]:
        return {
            "total_updates": len(self.update_history),
            "skill_counts": self.memory.get_skill_count(),
        }
