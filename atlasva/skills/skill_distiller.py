"""
Offline skill distillation pipeline.

Takes collected trajectory logs (from training rollouts) and distils them
into a hierarchical skill bank JSON via a teacher LLM.

Usage (standalone)::

    python -m atlasva.skills.skill_distiller \
        --trajectories  outputs/traj_logs.jsonl \
        --output        atlasva/skills/data/distilled_skills.json \
        --env_name      Sokoban

Or programmatically::

    distiller = SkillDistiller()
    skills = distiller.distill(trajectories, env_name="Sokoban")
    distiller.save(skills, "atlasva/skills/data/distilled_skills.json")
"""

import json
import os
from typing import Any, Dict, List, Optional


class SkillDistiller:
    """Distil trajectory logs into a skill bank via a teacher LLM."""

    def __init__(
        self,
        model: str = "o3",
        max_completion_tokens: int = 4096,
    ):
        self.model = model
        self.max_completion_tokens = max_completion_tokens
        self._client = None

    @property
    def client(self):
        if self._client is None:
            if os.environ.get("SKILL_UPDATER_USE_OPENAI"):
                from openai import OpenAI
                self._client = OpenAI()
            else:
                from openai import AzureOpenAI
                self._client = AzureOpenAI(
                    api_key=os.environ["AZURE_OPENAI_API_KEY"],
                    azure_endpoint=os.environ["AZURE_OPENAI_ENDPOINT"],
                    api_version=os.environ.get("AZURE_OPENAI_API_VERSION", "2025-01-01-preview"),
                )
        return self._client

    # ------------------------------------------------------------------
    # Public
    # ------------------------------------------------------------------

    def distill(
        self,
        trajectories: List[Dict],
        env_name: str = "general",
        existing_skills: Optional[Dict] = None,
    ) -> Dict[str, Any]:
        """Distil trajectories into a full skill bank.

        Args:
            trajectories: list of trajectory dicts, each having at minimum
                ``task``, ``trajectory`` (list of steps), ``success`` (bool).
            env_name: environment identifier for task-type grouping.
            existing_skills: if provided, dedup against these.

        Returns:
            A skill bank dict with ``general_skills``,
            ``task_specific_skills``, and ``common_mistakes``.
        """
        successes = [t for t in trajectories if t.get("success")]
        failures = [t for t in trajectories if not t.get("success")]

        general_skills = self._generate_general_skills(successes, failures, env_name, existing_skills)
        task_skills = self._generate_task_specific_skills(successes, env_name, existing_skills)
        common_mistakes = self._generate_common_mistakes(failures, env_name, existing_skills)

        return {
            "general_skills": general_skills,
            "task_specific_skills": task_skills,
            "common_mistakes": common_mistakes,
        }

    @staticmethod
    def save(skills: Dict, path: str):
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
        with open(path, "w", encoding="utf-8") as f:
            json.dump(skills, f, indent=2, ensure_ascii=False)
        n = (
            len(skills.get("general_skills", []))
            + sum(len(v) for v in skills.get("task_specific_skills", {}).values())
            + len(skills.get("common_mistakes", []))
        )
        print(f"[SkillDistiller] Saved {n} skills to {path}")

    # ------------------------------------------------------------------
    # Generation helpers
    # ------------------------------------------------------------------

    def _call_llm(self, prompt: str) -> str:
        response = self.client.chat.completions.create(
            model=self.model,
            messages=[{"role": "user", "content": prompt}],
            max_completion_tokens=self.max_completion_tokens,
        )
        return response.choices[0].message.content

    def _generate_general_skills(
        self, successes: List[Dict], failures: List[Dict], env_name: str, existing: Optional[Dict]
    ) -> List[Dict]:
        success_summaries = self._summarize_trajectories(successes[:10], "successful")
        failure_summaries = self._summarize_trajectories(failures[:10], "failed")

        existing_titles = []
        if existing:
            existing_titles = [s.get("title", "") for s in existing.get("general_skills", [])]

        prompt = (
            f"You are analysing agent trajectories from the '{env_name}' environment.\n\n"
            f"SUCCESSFUL TRAJECTORIES:\n{success_summaries}\n\n"
            f"FAILED TRAJECTORIES:\n{failure_summaries}\n\n"
            f"EXISTING SKILL TITLES (do NOT duplicate):\n{existing_titles}\n\n"
            "Extract 5-10 GENERAL skills that apply broadly across tasks.\n"
            "Each skill: {skill_id, title (3-5 words), principle (1-2 sentences), when_to_apply}.\n"
            'Use skill_ids like "gen_001", "gen_002", etc.\n'
            "Return ONLY a JSON array."
        )
        return self._parse_json_array(self._call_llm(prompt))

    def _generate_task_specific_skills(
        self, successes: List[Dict], env_name: str, existing: Optional[Dict]
    ) -> Dict[str, List[Dict]]:
        grouped: Dict[str, List[Dict]] = {}
        for t in successes:
            tt = t.get("task_type", "default")
            grouped.setdefault(tt, []).append(t)

        result: Dict[str, List[Dict]] = {}
        for task_type, trajs in grouped.items():
            summaries = self._summarize_trajectories(trajs[:8], "successful")
            existing_titles = []
            if existing:
                existing_titles = [
                    s.get("title", "")
                    for s in existing.get("task_specific_skills", {}).get(task_type, [])
                ]
            prompt = (
                f"Environment: {env_name}, Task type: {task_type}\n\n"
                f"SUCCESSFUL TRAJECTORIES:\n{summaries}\n\n"
                f"EXISTING SKILL TITLES for {task_type} (do NOT duplicate):\n{existing_titles}\n\n"
                f"Extract 3-6 task-specific skills for '{task_type}' tasks.\n"
                "Each skill: {skill_id, title, principle, when_to_apply}.\n"
                f'Use skill_ids like "ts_{task_type}_001", etc.\n'
                "Return ONLY a JSON array."
            )
            result[task_type] = self._parse_json_array(self._call_llm(prompt))
        return result

    def _generate_common_mistakes(
        self, failures: List[Dict], env_name: str, existing: Optional[Dict]
    ) -> List[Dict]:
        summaries = self._summarize_trajectories(failures[:10], "failed")
        existing_descs = []
        if existing:
            existing_descs = [m.get("description", "") for m in existing.get("common_mistakes", [])]

        prompt = (
            f"Environment: {env_name}\n\n"
            f"FAILED TRAJECTORIES:\n{summaries}\n\n"
            f"EXISTING MISTAKES (do NOT duplicate):\n{existing_descs}\n\n"
            "Extract 3-8 common mistakes from these failures.\n"
            "Each: {mistake_id, description, why_it_happens, how_to_avoid}.\n"
            'Use mistake_ids like "cm_001", etc.\n'
            "Return ONLY a JSON array."
        )
        return self._parse_json_array(self._call_llm(prompt))

    # ------------------------------------------------------------------
    # Utilities
    # ------------------------------------------------------------------

    @staticmethod
    def _summarize_trajectories(trajs: List[Dict], label: str) -> str:
        parts = []
        for i, t in enumerate(trajs):
            task = t.get("task", "N/A")
            steps = t.get("trajectory", [])
            step_text = ""
            for s in steps[-6:]:
                action = s.get("action", "?")
                obs = str(s.get("observation", ""))[:150]
                step_text += f"    Action: {action}\n    Obs: {obs}\n"
            parts.append(f"  [{label} #{i+1}] Task: {task}\n{step_text}")
        return "\n".join(parts) if parts else f"  (no {label} trajectories)"

    @staticmethod
    def _parse_json_array(text: str) -> List[Dict]:
        try:
            start = text.find("[")
            end = text.rfind("]") + 1
            if start != -1 and end > start:
                return json.loads(text[start:end])
        except json.JSONDecodeError as e:
            print(f"[SkillDistiller] JSON parse error: {e}")
        return []


# ------------------------------------------------------------------
# CLI entry-point
# ------------------------------------------------------------------

def main():
    import argparse

    parser = argparse.ArgumentParser(description="Offline skill distillation")
    parser.add_argument("--trajectories", required=True, help="Path to trajectory JSONL file")
    parser.add_argument("--output", required=True, help="Output skill bank JSON path")
    parser.add_argument("--env_name", default="general", help="Environment name")
    parser.add_argument("--existing_skills", default=None, help="Existing skill bank JSON (for dedup)")
    parser.add_argument("--model", default="o3", help="Teacher LLM model name")
    args = parser.parse_args()

    trajs = []
    with open(args.trajectories, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                trajs.append(json.loads(line))

    existing = None
    if args.existing_skills and os.path.exists(args.existing_skills):
        with open(args.existing_skills, "r", encoding="utf-8") as f:
            existing = json.load(f)

    distiller = SkillDistiller(model=args.model)
    skills = distiller.distill(trajs, env_name=args.env_name, existing_skills=existing)
    distiller.save(skills, args.output)


if __name__ == "__main__":
    main()
