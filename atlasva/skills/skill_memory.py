"""
Hierarchical skill memory for AtlasVA multi-modal environments.

Maintains a two-level skill bank (General Skills + Task-specific Skills)
plus a common-mistakes catalogue.  Supports two retrieval modes:

  - "template" : keyword-based task type detection, zero latency, no GPU.
  - "embedding": semantic ranking via SentenceTransformer (top-k cosine).
"""

import json
import os
import re
from typing import Any, Dict, List, Optional


class SkillMemory:
    """Hierarchical skill bank with template / embedding retrieval."""

    # ------------------------------------------------------------------
    # Construction
    # ------------------------------------------------------------------

    def __init__(
        self,
        skills_json_path: str,
        retrieval_mode: str = "template",
        embedding_model_path: Optional[str] = None,
        task_specific_top_k: Optional[int] = None,
    ):
        if retrieval_mode not in ("template", "embedding"):
            raise ValueError(f"retrieval_mode must be 'template' or 'embedding', got '{retrieval_mode}'")

        if not os.path.exists(skills_json_path):
            raise FileNotFoundError(f"Skills file not found: {skills_json_path}")

        with open(skills_json_path, "r", encoding="utf-8") as f:
            self.skills: Dict[str, Any] = json.load(f)

        self.skills_json_path = skills_json_path
        self.retrieval_mode = retrieval_mode
        self.embedding_model_path = embedding_model_path or "Qwen/Qwen3-Embedding-0.6B"
        self.task_specific_top_k = task_specific_top_k

        self._embedding_model = None
        self._skill_embeddings_cache: Optional[Dict] = None

        n_general = len(self.skills.get("general_skills", []))
        n_task = sum(len(v) for v in self.skills.get("task_specific_skills", {}).values())
        n_mistakes = len(self.skills.get("common_mistakes", []))
        print(
            f"[SkillMemory] Loaded: {n_general} general, {n_task} task-specific, "
            f"{n_mistakes} mistakes | mode={retrieval_mode}"
        )

        if retrieval_mode == "embedding":
            self._compute_skill_embeddings()

    # ------------------------------------------------------------------
    # Task-type detection (template mode)
    # ------------------------------------------------------------------

    def _detect_task_type(self, task_description: str) -> str:
        """Infer task category by checking which task_specific_skills keys
        appear as substrings (or via keyword heuristics) in the description."""
        task_specific = self.skills.get("task_specific_skills", {})
        goal = task_description.lower()

        # Sokoban-style heuristics
        if "sokoban" in goal or "push" in goal or "box" in goal:
            for key in ("push_strategy", "deadlock_avoidance", "path_planning"):
                if key in task_specific:
                    return key
            return next(iter(task_specific), "general")

        # FrozenLake-style heuristics
        if "frozen" in goal or "lake" in goal or "slippery" in goal or "hole" in goal:
            for key in ("safe_navigation", "risk_assessment", "goal_approach"):
                if key in task_specific:
                    return key
            return next(iter(task_specific), "general")

        # Generic fallback: try exact key match in description
        for key in task_specific:
            if key.replace("_", " ") in goal or key in goal:
                return key

        return next(iter(task_specific), "unknown")

    # ------------------------------------------------------------------
    # Embedding helpers
    # ------------------------------------------------------------------

    def _get_embedding_model(self):
        if self._embedding_model is None:
            from sentence_transformers import SentenceTransformer
            print(f"[SkillMemory] Loading embedding model: {self.embedding_model_path}")
            self._embedding_model = SentenceTransformer(self.embedding_model_path)
        return self._embedding_model

    @staticmethod
    def _skill_to_text(skill: Dict[str, Any]) -> str:
        parts = []
        for field in ("title", "principle", "when_to_apply"):
            val = skill.get(field, "").strip()
            if val:
                parts.append(val)
        return ". ".join(parts)

    def _compute_skill_embeddings(self) -> Dict:
        if self._skill_embeddings_cache is not None:
            return self._skill_embeddings_cache

        import numpy as np

        general_items = [("general", None, s) for s in self.skills.get("general_skills", [])]
        task_items = [
            ("task_specific", task_type, s)
            for task_type, skills in self.skills.get("task_specific_skills", {}).items()
            for s in skills
        ]
        all_items = general_items + task_items
        texts = [self._skill_to_text(item[2]) for item in all_items]

        model = self._get_embedding_model()
        embeddings = model.encode(texts, normalize_embeddings=True, show_progress_bar=False, convert_to_numpy=True)

        self._skill_embeddings_cache = {
            "items": all_items,
            "embeddings": embeddings,
            "n_general": len(general_items),
        }
        return self._skill_embeddings_cache

    def _embedding_retrieve(self, task_description: str, top_k_general: int, top_k_task_specific: int):
        import numpy as np

        cache = self._compute_skill_embeddings()
        model = self._get_embedding_model()
        query_emb = model.encode(
            [task_description], normalize_embeddings=True, show_progress_bar=False, convert_to_numpy=True
        )[0]
        sims = cache["embeddings"] @ query_emb
        n_general = cache["n_general"]

        general_idx = np.argsort(sims[:n_general])[::-1][:top_k_general]
        general_skills = [cache["items"][int(i)][2] for i in general_idx]

        task_sims = sims[n_general:]
        task_idx = np.argsort(task_sims)[::-1][:top_k_task_specific]
        task_skills = [cache["items"][n_general + int(i)][2] for i in task_idx]

        return general_skills, task_skills

    # ------------------------------------------------------------------
    # Public interface
    # ------------------------------------------------------------------

    def retrieve(self, task_description: str, top_k: int = 6, **kwargs) -> Dict[str, Any]:
        common_mistakes = self.skills.get("common_mistakes", [])[:5]

        if self.retrieval_mode == "embedding":
            ts_top_k = self.task_specific_top_k if self.task_specific_top_k is not None else top_k
            general_skills, task_skills = self._embedding_retrieve(task_description, top_k, ts_top_k)
            task_type = self._detect_task_type(task_description)
            return {
                "general_skills": general_skills,
                "task_specific_skills": task_skills,
                "mistakes_to_avoid": common_mistakes,
                "task_type": task_type,
                "retrieval_mode": "embedding",
            }

        # Template mode
        task_type = self._detect_task_type(task_description)

        all_general = self.skills.get("general_skills", [])
        dynamic_skills = [s for s in all_general if s.get("skill_id", "").startswith("dyn_")]
        static_skills = [s for s in all_general if not s.get("skill_id", "").startswith("dyn_")]
        n_static = max(0, top_k - len(dynamic_skills))
        general_skills = dynamic_skills + static_skills[:n_static]

        all_task_skills = self.skills.get("task_specific_skills", {}).get(task_type, [])
        if self.task_specific_top_k is not None:
            task_skills = all_task_skills[: self.task_specific_top_k]
        else:
            task_skills = all_task_skills

        return {
            "general_skills": general_skills,
            "task_specific_skills": task_skills,
            "mistakes_to_avoid": common_mistakes,
            "task_type": task_type,
            "retrieval_mode": "template",
        }

    def format_for_prompt(self, retrieved: Dict[str, Any]) -> str:
        """Format retrieved skills into a text block for system-prompt injection."""
        sections: List[str] = []
        mode = retrieved.get("retrieval_mode", "template")
        task_type = retrieved.get("task_type", "unknown")

        general_skills = retrieved.get("general_skills", [])
        if general_skills:
            lines = ["### General Principles"]
            for s in general_skills:
                lines.append(f"- **{s.get('title', '')}**: {s.get('principle', '')}")
            sections.append("\n".join(lines))

        task_skills = retrieved.get("task_specific_skills", [])
        if task_skills:
            if mode == "embedding":
                header = "### Task-Relevant Skills"
            else:
                header = f"### {task_type.replace('_', ' ').title()} Skills"
            lines = [header]
            for s in task_skills:
                lines.append(f"- **{s.get('title', '')}**: {s.get('principle', '')}")
                when = s.get("when_to_apply", "")
                if when:
                    lines.append(f"  _Apply when: {when}_")
            sections.append("\n".join(lines))

        mistakes = retrieved.get("mistakes_to_avoid", [])
        if mistakes:
            lines = ["### Mistakes to Avoid"]
            for m in mistakes:
                desc = m.get("description", "")
                fix = m.get("how_to_avoid", "")
                if desc:
                    lines.append(f"- **Don't**: {desc}")
                    if fix:
                        lines.append(f"  **Instead**: {fix}")
            sections.append("\n".join(lines))

        return "\n\n".join(sections) if sections else ""

    # ------------------------------------------------------------------
    # Dynamic update
    # ------------------------------------------------------------------

    def add_skills(self, new_skills: List[Dict], category: str = "general") -> int:
        added = 0
        existing_ids = self._get_all_skill_ids()
        for skill in new_skills:
            skill_id = skill.get("skill_id")
            if skill_id in existing_ids:
                continue
            if category == "general":
                self.skills.setdefault("general_skills", []).append(skill)
            else:
                self.skills.setdefault("task_specific_skills", {}).setdefault(category, []).append(skill)
            added += 1
            print(f"[SkillMemory] Added skill: {skill_id} - {skill.get('title', 'N/A')}")

        if added > 0:
            self._skill_embeddings_cache = None
        return added

    def remove_skill(self, skill_id: str) -> bool:
        removed = False
        orig = len(self.skills.get("general_skills", []))
        self.skills["general_skills"] = [
            s for s in self.skills.get("general_skills", []) if s.get("skill_id") != skill_id
        ]
        if len(self.skills.get("general_skills", [])) < orig:
            removed = True

        for task_type in self.skills.get("task_specific_skills", {}):
            orig = len(self.skills["task_specific_skills"][task_type])
            self.skills["task_specific_skills"][task_type] = [
                s for s in self.skills["task_specific_skills"][task_type] if s.get("skill_id") != skill_id
            ]
            if len(self.skills["task_specific_skills"][task_type]) < orig:
                removed = True

        if removed:
            self._skill_embeddings_cache = None
        return removed

    def save_skills(self, path: str):
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
        with open(path, "w", encoding="utf-8") as f:
            json.dump(self.skills, f, indent=2, ensure_ascii=False)
        print(f"[SkillMemory] Saved {self.total_count()} skills to {path}")

    def total_count(self) -> int:
        return (
            len(self.skills.get("general_skills", []))
            + sum(len(v) for v in self.skills.get("task_specific_skills", {}).values())
            + len(self.skills.get("common_mistakes", []))
        )

    def get_skill_count(self) -> Dict[str, int]:
        return {
            "general": len(self.skills.get("general_skills", [])),
            "task_specific": sum(len(v) for v in self.skills.get("task_specific_skills", {}).values()),
            "common_mistakes": len(self.skills.get("common_mistakes", [])),
            "total": self.total_count(),
        }

    def _get_all_skill_ids(self) -> set:
        ids = set()
        for s in self.skills.get("general_skills", []):
            if s.get("skill_id"):
                ids.add(s["skill_id"])
        for task_skills in self.skills.get("task_specific_skills", {}).values():
            for s in task_skills:
                if s.get("skill_id"):
                    ids.add(s["skill_id"])
        return ids
