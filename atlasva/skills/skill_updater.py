"""
LLM-based skill updater that generates new skills from failed trajectories.

Analyses failure patterns and proposes actionable skills to fill gaps in the
current skill bank.  Works with any OpenAI-compatible API (Azure / vanilla).

Required environment variables (Azure mode, the default):
    AZURE_OPENAI_API_KEY
    AZURE_OPENAI_ENDPOINT
    AZURE_OPENAI_API_VERSION   (default: 2025-01-01-preview)

Set SKILL_UPDATER_USE_OPENAI=1 to use vanilla OpenAI instead.
"""

import json
import os
import re
from typing import Any, Dict, List, Optional


class SkillUpdater:
    def __init__(
        self,
        max_new_skills_per_update: int = 3,
        max_completion_tokens: int = 2048,
        model: str = "o3",
    ):
        self.model = model
        self.max_completion_tokens = max_completion_tokens
        self.max_new_skills_per_update = max_new_skills_per_update
        self.update_history: List[Dict] = []

        if os.environ.get("SKILL_UPDATER_USE_OPENAI"):
            from openai import OpenAI
            self.client = OpenAI()
        else:
            from openai import AzureOpenAI
            api_key = os.environ.get("AZURE_OPENAI_API_KEY")
            endpoint = os.environ.get("AZURE_OPENAI_ENDPOINT")
            api_version = os.environ.get("AZURE_OPENAI_API_VERSION", "2025-01-01-preview")
            if not api_key or not endpoint:
                raise EnvironmentError(
                    "SkillUpdater requires AZURE_OPENAI_API_KEY and AZURE_OPENAI_ENDPOINT "
                    "environment variables (or set SKILL_UPDATER_USE_OPENAI=1)."
                )
            self.client = AzureOpenAI(api_key=api_key, azure_endpoint=endpoint, api_version=api_version)

    # ------------------------------------------------------------------
    # Public
    # ------------------------------------------------------------------

    def analyze_failures(
        self,
        failed_trajectories: List[Dict],
        current_skills: Dict,
    ) -> List[Dict]:
        """Generate new skills from failed trajectories.

        Args:
            failed_trajectories: list of dicts with keys
                ``task``, ``trajectory`` (list of step dicts), ``task_type``.
            current_skills: the full skill bank dict.

        Returns:
            List of new skill dicts ready for ``SkillMemory.add_skills()``.
        """
        if not failed_trajectories:
            return []

        next_idx = self._next_dyn_index(current_skills)
        prompt = self._build_analysis_prompt(failed_trajectories, current_skills, next_idx)

        try:
            response = self.client.chat.completions.create(
                model=self.model,
                messages=[{"role": "user", "content": prompt}],
                max_completion_tokens=self.max_completion_tokens,
            )
            raw_skills = self._parse_skills_response(response.choices[0].message.content)
            reassigned = self._reassign_dyn_ids(raw_skills, next_idx)

            self.update_history.append({
                "num_failures_analyzed": len(failed_trajectories),
                "num_skills_generated": len(reassigned),
                "skill_ids": [s.get("skill_id") for s in reassigned],
            })
            return reassigned[: self.max_new_skills_per_update]

        except Exception as e:
            print(f"[SkillUpdater] Error: {e}")
            return []

    def get_update_summary(self) -> Dict:
        if not self.update_history:
            return {"total_updates": 0, "total_skills_generated": 0}
        return {
            "total_updates": len(self.update_history),
            "total_skills_generated": sum(h["num_skills_generated"] for h in self.update_history),
            "all_skill_ids": [sid for h in self.update_history for sid in h["skill_ids"]],
        }

    # ------------------------------------------------------------------
    # Internals
    # ------------------------------------------------------------------

    @staticmethod
    def _next_dyn_index(current_skills: Dict) -> int:
        max_idx = 0
        pattern = re.compile(r"^dyn_(\d+)$")
        for skill in current_skills.get("general_skills", []):
            m = pattern.match(skill.get("skill_id", ""))
            if m:
                max_idx = max(max_idx, int(m.group(1)))
        for skills in current_skills.get("task_specific_skills", {}).values():
            for skill in skills:
                m = pattern.match(skill.get("skill_id", ""))
                if m:
                    max_idx = max(max_idx, int(m.group(1)))
        return max_idx + 1

    @staticmethod
    def _reassign_dyn_ids(skills: List[Dict], start_idx: int) -> List[Dict]:
        out = []
        for i, skill in enumerate(skills):
            updated = dict(skill)
            updated["skill_id"] = f"dyn_{start_idx + i:03d}"
            out.append(updated)
        return out

    def _build_analysis_prompt(
        self,
        failed_trajectories: List[Dict],
        current_skills: Dict,
        next_dyn_idx: int,
    ) -> str:
        failure_examples = []
        for i, traj in enumerate(failed_trajectories[:5]):
            failure_examples.append(
                f"\nExample {i + 1}:\n"
                f"Task: {traj['task']}\n"
                f"Task Type: {traj['task_type']}\n"
                f"Trajectory (last 5 steps):\n"
                f"{self._format_trajectory(traj['trajectory'][-5:])}\n"
            )

        existing_titles = [s["title"] for s in current_skills.get("general_skills", [])]
        for task_type, skills in current_skills.get("task_specific_skills", {}).items():
            for s in skills:
                existing_titles.append(f"[{task_type}] {s.get('title', '')}")

        example_ids = ", ".join(f'"dyn_{next_dyn_idx + j:03d}"' for j in range(self.max_new_skills_per_update))

        return (
            "Analyze these failed agent trajectories and suggest NEW skills to add to the skill bank.\n\n"
            f"FAILED TRAJECTORIES:\n{''.join(failure_examples)}\n\n"
            f"EXISTING SKILL TITLES (avoid duplicating these):\n{existing_titles}\n\n"
            f"Generate 1-{self.max_new_skills_per_update} NEW actionable skills that would help avoid these failures.\n"
            "Each skill must have: skill_id, title (3-5 words), principle (1-2 sentences), when_to_apply.\n\n"
            f"Use skill_ids: {example_ids}\n\n"
            "Return ONLY a JSON array of skills, no other text.\n"
            f'Example: [{{"skill_id": "dyn_{next_dyn_idx:03d}", "title": "Verify State Before Acting", '
            '"principle": "Always verify the current state before committing to an action sequence.", '
            '"when_to_apply": "Before executing any multi-step plan"}}]'
        )

    @staticmethod
    def _format_trajectory(steps: List[Dict]) -> str:
        lines = []
        for step in steps:
            action = step.get("action", "unknown")
            obs = str(step.get("observation", ""))[:200]
            lines.append(f"  Action: {action}\n  Observation: {obs}")
        return "\n".join(lines)

    @staticmethod
    def _parse_skills_response(response: str) -> List[Dict]:
        try:
            json_start = response.find("[")
            json_end = response.rfind("]") + 1
            if json_start != -1 and json_end > json_start:
                skills = json.loads(response[json_start:json_end])
                return [s for s in skills if all(k in s for k in ("skill_id", "title", "principle"))]
        except json.JSONDecodeError as e:
            print(f"[SkillUpdater] JSON parse error: {e}")
        return []
