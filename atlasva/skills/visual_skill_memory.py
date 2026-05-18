"""
Three-layer Visual Skill Memory for multi-modal VLM agents.

Layer 1 – Spatial Heatmap Skills   (danger zones, goal affinity)
Layer 2 – Visual Exemplar Skills   (annotated success / failure screenshots)
Layer 3 – Symbolic Text Skills     (compact text from existing SkillMemory)

Retrieval returns multi-modal content blocks (image + text) ready for
injection into the VLM system prompt.
"""

import json
import os
import pickle
from typing import Any, Dict, List, Optional, Tuple

from PIL import Image

from .grid_state import GridState
from .heatmap_generator import HeatmapGenerator
from .exemplar_miner import ExemplarMiner


class VisualSkillMemory:
    """Manages three-layer visual skill bank with multimodal retrieval."""

    def __init__(
        self,
        # Heatmap config
        heatmap_enable: bool = True,
        heatmap_ema_alpha: float = 0.85,
        heatmap_render_cell_px: int = 40,
        heatmap_types: Optional[List[str]] = None,
        # Exemplar config
        exemplar_enable: bool = True,
        exemplar_max_positive: int = 3,
        exemplar_max_negative: int = 3,
        exemplar_max_inject: int = 4,
        # Text skill config (Layer 3, optional)
        text_skills_json_path: Optional[str] = None,
        text_skills_top_k: int = 3,
        text_retrieval_mode: str = "template",
    ):
        # Layer 1: Heatmaps
        self.heatmap_enable = heatmap_enable
        self.heatmap_types = heatmap_types or ["danger", "affinity"]
        self.heatmap_generator = HeatmapGenerator(
            ema_alpha=heatmap_ema_alpha,
            render_cell_px=heatmap_render_cell_px,
        ) if heatmap_enable else None

        # Layer 2: Exemplars
        self.exemplar_enable = exemplar_enable
        self.exemplar_miner = ExemplarMiner(
            max_positive=exemplar_max_positive,
            max_negative=exemplar_max_negative,
            max_inject=exemplar_max_inject,
        ) if exemplar_enable else None

        # Layer 3: Text skills
        self.text_skill_memory = None
        self.text_skills_top_k = text_skills_top_k
        if text_skills_json_path and os.path.exists(text_skills_json_path):
            from .skill_memory import SkillMemory
            self.text_skill_memory = SkillMemory(
                skills_json_path=text_skills_json_path,
                retrieval_mode=text_retrieval_mode,
            )

        print(
            f"[VisualSkillMemory] heatmap={heatmap_enable} "
            f"exemplar={exemplar_enable} "
            f"text={self.text_skill_memory is not None}"
        )

    # ------------------------------------------------------------------
    # Retrieval
    # ------------------------------------------------------------------

    def retrieve_visual(
        self,
        grid_state: Optional[GridState],
        task_description: str = "",
    ) -> Dict[str, Any]:
        """Retrieve all layers of visual skills.

        Returns a dict with ``heatmap_images``, ``exemplar_images``,
        ``exemplar_labels``, and ``text_block``.
        """
        result: Dict[str, Any] = {
            "heatmap_images": {},
            "exemplar_images": [],
            "exemplar_labels": [],
            "text_block": "",
        }

        # Layer 1
        if self.heatmap_generator and grid_state is not None:
            all_maps = self.heatmap_generator.render_all(grid_state)
            result["heatmap_images"] = {
                k: v for k, v in all_maps.items() if k in self.heatmap_types
            }

        # Layer 2
        if self.exemplar_miner and self.exemplar_miner.total_count > 0:
            result["exemplar_images"] = self.exemplar_miner.get_exemplars()
            result["exemplar_labels"] = self.exemplar_miner.get_exemplar_labels()

        # Layer 3
        if self.text_skill_memory:
            retrieved = self.text_skill_memory.retrieve(
                task_description, top_k=self.text_skills_top_k
            )
            result["text_block"] = self.text_skill_memory.format_for_prompt(retrieved)

        return result

    # ------------------------------------------------------------------
    # Formatting for prompt injection
    # ------------------------------------------------------------------

    def format_for_multimodal_prompt(
        self,
        retrieved: Dict[str, Any],
    ) -> Tuple[List[Dict[str, Any]], List[Image.Image]]:
        """Convert retrieved skills to content blocks and a parallel image list.

        Returns:
            (content_blocks, images) where each ``{"type": "image"}`` block
            corresponds positionally to one entry in ``images``.
        """
        content: List[Dict[str, Any]] = []
        images: List[Image.Image] = []

        # -- Heatmaps --
        heatmap_imgs = retrieved.get("heatmap_images", {})
        if heatmap_imgs:
            content.append({
                "type": "text",
                "text": (
                    "\n\n## Spatial Skill Maps\n"
                    "These heatmaps encode learned spatial knowledge for the current layout.\n"
                ),
            })
            _LABELS = {
                "danger": "Danger zones (red = high risk / failure-prone workspace cells):",
                "affinity": "Goal affinity (green = closer to target / preferred workspace cells):",
            }
            for name, img in heatmap_imgs.items():
                label = _LABELS.get(name, f"{name.title()} map:")
                content.append({"type": "text", "text": f"{label}\n"})
                content.append({"type": "image"})
                images.append(img)

        # -- Exemplars --
        exemplar_imgs = retrieved.get("exemplar_images", [])
        exemplar_labels = retrieved.get("exemplar_labels", [])
        if exemplar_imgs:
            content.append({
                "type": "text",
                "text": (
                    "\n## Reference Examples\n"
                    "Study these past episodes to learn from successes and failures.\n"
                ),
            })
            for idx, img in enumerate(exemplar_imgs):
                label = exemplar_labels[idx] if idx < len(exemplar_labels) else ""
                if label:
                    content.append({"type": "text", "text": f"{label}\n"})
                content.append({"type": "image"})
                images.append(img)

        # -- Text skills --
        text_block = retrieved.get("text_block", "")
        if text_block:
            content.append({
                "type": "text",
                "text": f"\n## Learned Principles\n{text_block}",
            })

        return content, images

    # ------------------------------------------------------------------
    # Persistence
    # ------------------------------------------------------------------

    def save(self, directory: str):
        """Save full visual skill memory state to *directory*."""
        os.makedirs(directory, exist_ok=True)

        state: Dict[str, Any] = {}
        if self.heatmap_generator:
            state["heatmap"] = self.heatmap_generator.get_state()
        if self.exemplar_miner:
            state["exemplar"] = self.exemplar_miner.get_state()

        with open(os.path.join(directory, "visual_skills.pkl"), "wb") as f:
            pickle.dump(state, f)

        if self.text_skill_memory:
            self.text_skill_memory.save_skills(
                os.path.join(directory, "text_skills.json")
            )

        print(f"[VisualSkillMemory] Saved to {directory}")

    def load(self, directory: str):
        """Load visual skill memory state from *directory*."""
        pkl_path = os.path.join(directory, "visual_skills.pkl")
        if os.path.exists(pkl_path):
            with open(pkl_path, "rb") as f:
                state = pickle.load(f)
            if self.heatmap_generator and "heatmap" in state:
                self.heatmap_generator.load_state(state["heatmap"])
            if self.exemplar_miner and "exemplar" in state:
                self.exemplar_miner.load_state(state["exemplar"])
            print(f"[VisualSkillMemory] Loaded from {directory}")

    # ------------------------------------------------------------------
    # Stats
    # ------------------------------------------------------------------

    def get_skill_count(self) -> Dict[str, int]:
        counts: Dict[str, int] = {}
        if self.heatmap_generator:
            counts["heatmap_updates"] = self.heatmap_generator._update_count
            counts["heatmap_failures_seen"] = self.heatmap_generator._total_failures
            counts["heatmap_successes_seen"] = self.heatmap_generator._total_successes
        if self.exemplar_miner:
            counts["exemplar_positive"] = len(self.exemplar_miner.positive_exemplars)
            counts["exemplar_negative"] = len(self.exemplar_miner.negative_exemplars)
        if self.text_skill_memory:
            counts.update(self.text_skill_memory.get_skill_count())
        return counts
