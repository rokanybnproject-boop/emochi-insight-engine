"""Asset Library: File-based persistent store for user tags and task insights.

Storage layout:
  assets/
    users/{user_id}.json    — per-user tag store
    tasks/{task_id}/        — per-task results
      plan.json
      results.json
      deliverable.md
    index.json              — keyword search index
"""

import json
import os
from dataclasses import asdict
from datetime import datetime
from typing import Optional

from models_v2 import (
    AnalysisPlan,
    TaskInsight,
    TaskResult,
    UserTag,
    UserTagStore,
)


class AssetLibrary:
    """File-based asset library for user tags and task insights."""

    def __init__(self, base_dir: str = "assets"):
        self.base_dir = base_dir
        self.users_dir = os.path.join(base_dir, "users")
        self.tasks_dir = os.path.join(base_dir, "tasks")
        self.index_path = os.path.join(base_dir, "index.json")
        os.makedirs(self.users_dir, exist_ok=True)
        os.makedirs(self.tasks_dir, exist_ok=True)

    # ============================
    # User Tags
    # ============================

    def _user_path(self, user_id: str) -> str:
        safe = user_id.replace("/", "_").replace("\\", "_")
        return os.path.join(self.users_dir, f"{safe}.json")

    def get_user_tags(self, user_id: str) -> Optional[UserTagStore]:
        """Load all tags for a user. Returns None if user not in library."""
        path = self._user_path(user_id)
        if not os.path.exists(path):
            return None
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
        tags = [UserTag(**t) for t in data.get("tags", [])]
        return UserTagStore(
            user_id=data["user_id"],
            tags=tags,
            last_analyzed=data.get("last_analyzed", ""),
            analysis_count=data.get("analysis_count", 0),
        )

    def save_user_tags(self, user_id: str, new_tags: list[UserTag], merge: bool = True):
        """Save tags for a user. If merge=True, merges with existing tags:
        - Same tag+category from same task: update
        - Same tag+category from different task: increase confidence
        - New tag: add
        """
        existing = self.get_user_tags(user_id)
        if existing and merge:
            merged = self._merge_tags(existing.tags, new_tags)
            count = existing.analysis_count + 1
        else:
            merged = new_tags
            count = 1

        store = UserTagStore(
            user_id=user_id,
            tags=merged,
            last_analyzed=datetime.now().isoformat(),
            analysis_count=count,
        )

        path = self._user_path(user_id)
        with open(path, "w", encoding="utf-8") as f:
            json.dump({
                "user_id": store.user_id,
                "tags": [asdict(t) for t in store.tags],
                "last_analyzed": store.last_analyzed,
                "analysis_count": store.analysis_count,
            }, f, indent=2, ensure_ascii=False)

    def _merge_tags(self, existing: list[UserTag], new: list[UserTag]) -> list[UserTag]:
        """Merge new tags into existing tag list."""
        # Index existing by (tag, category)
        tag_map: dict[tuple[str, str], UserTag] = {}
        for t in existing:
            key = (t.tag, t.category)
            tag_map[key] = t

        for t in new:
            key = (t.tag, t.category)
            if key in tag_map:
                old = tag_map[key]
                if old.source_task_id == t.source_task_id:
                    # Same task: update
                    tag_map[key] = t
                else:
                    # Different task: boost confidence, merge evidence
                    boosted = min(1.0, old.confidence * 0.5 + t.confidence * 0.5 + 0.1)
                    merged_evidence = list(set(old.source_evidence + t.source_evidence))[:10]
                    tag_map[key] = UserTag(
                        tag=t.tag,
                        category=t.category,
                        value=t.value or old.value,
                        confidence=round(boosted, 2),
                        source_task_id=t.source_task_id,  # latest task
                        source_evidence=merged_evidence,
                        timestamp=t.timestamp,
                        depth=t.depth if t.depth == "deep" else old.depth,
                    )
            else:
                tag_map[key] = t

        return list(tag_map.values())

    def search_users_by_tag(self, tag: str, category: str = "") -> list[str]:
        """Find all user_ids with a given tag (optionally filtered by category)."""
        results = []
        for fname in os.listdir(self.users_dir):
            if not fname.endswith(".json"):
                continue
            path = os.path.join(self.users_dir, fname)
            with open(path, "r", encoding="utf-8") as f:
                data = json.load(f)
            for t in data.get("tags", []):
                if t["tag"] == tag:
                    if not category or t.get("category") == category:
                        results.append(data["user_id"])
                        break
        return results

    def get_all_user_tags(self) -> dict[str, UserTagStore]:
        """Load all user tag stores. Returns {user_id: UserTagStore}."""
        stores = {}
        for fname in os.listdir(self.users_dir):
            if not fname.endswith(".json"):
                continue
            uid = fname[:-5]  # strip .json
            store = self.get_user_tags(uid)
            if store:
                stores[store.user_id] = store
        return stores

    # ============================
    # Task Results
    # ============================

    def _task_dir(self, task_id: str) -> str:
        safe = task_id.replace("/", "_").replace("\\", "_").replace(" ", "_")
        return os.path.join(self.tasks_dir, safe)

    def save_task_plan(self, plan: AnalysisPlan):
        """Save analysis plan (before execution)."""
        task_dir = self._task_dir(plan.task_id)
        os.makedirs(task_dir, exist_ok=True)
        path = os.path.join(task_dir, "plan.json")
        with open(path, "w", encoding="utf-8") as f:
            json.dump(self._plan_to_dict(plan), f, indent=2, ensure_ascii=False)

    def save_task_result(self, result: TaskResult):
        """Save complete task result after execution."""
        task_dir = self._task_dir(result.task_id)
        os.makedirs(task_dir, exist_ok=True)

        # Save results
        path = os.path.join(task_dir, "results.json")
        with open(path, "w", encoding="utf-8") as f:
            json.dump({
                "task_id": result.task_id,
                "plan": self._plan_to_dict(result.plan) if result.plan else None,
                "insights": [asdict(i) for i in result.insights],
                "deliverable_path": result.deliverable_path,
                "per_user_summaries": result.per_user_summaries,
                "user_tags_generated": {
                    uid: [asdict(t) for t in tags] if isinstance(tags[0], UserTag) else tags
                    for uid, tags in result.user_tags_generated.items()
                } if result.user_tags_generated else {},
                "execution_stats": result.execution_stats,
                "created_at": result.created_at,
            }, f, indent=2, ensure_ascii=False)

        # Update search index
        self._update_index(result)

    def get_task_result(self, task_id: str) -> Optional[dict]:
        """Load a previous task result as dict."""
        task_dir = self._task_dir(task_id)
        path = os.path.join(task_dir, "results.json")
        if not os.path.exists(path):
            return None
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f)

    def list_tasks(self) -> list[dict]:
        """List all tasks with summary info."""
        tasks = []
        for dname in os.listdir(self.tasks_dir):
            task_dir = os.path.join(self.tasks_dir, dname)
            if not os.path.isdir(task_dir):
                continue
            # Try plan first, then results
            plan_path = os.path.join(task_dir, "plan.json")
            results_path = os.path.join(task_dir, "results.json")
            info = {"task_id": dname}
            if os.path.exists(plan_path):
                with open(plan_path, "r", encoding="utf-8") as f:
                    plan = json.load(f)
                info["description"] = plan.get("task_description", "")
                info["status"] = plan.get("status", "unknown")
                info["created_at"] = plan.get("created_at", "")
            if os.path.exists(results_path):
                with open(results_path, "r", encoding="utf-8") as f:
                    result = json.load(f)
                info["status"] = "completed"
                info["insights_count"] = len(result.get("insights", []))
                info["users_analyzed"] = len(result.get("per_user_summaries", {}))
            tasks.append(info)
        return sorted(tasks, key=lambda t: t.get("created_at", ""), reverse=True)

    def save_deliverable(self, task_id: str, content: str) -> str:
        """Save deliverable markdown. Returns path."""
        task_dir = self._task_dir(task_id)
        os.makedirs(task_dir, exist_ok=True)
        path = os.path.join(task_dir, "deliverable.md")
        with open(path, "w", encoding="utf-8") as f:
            f.write(content)
        return path

    # ============================
    # Search Index
    # ============================

    def _load_index(self) -> dict:
        if os.path.exists(self.index_path):
            with open(self.index_path, "r", encoding="utf-8") as f:
                return json.load(f)
        return {"keywords": {}, "tags": {}}

    def _save_index(self, index: dict):
        with open(self.index_path, "w", encoding="utf-8") as f:
            json.dump(index, f, indent=2, ensure_ascii=False)

    def _update_index(self, result: TaskResult):
        """Update search index with new task result."""
        index = self._load_index()

        # Extract keywords from task description and insights
        task_id = result.task_id
        words = set()
        if result.plan:
            for w in result.plan.task_description.split():
                if len(w) >= 2:
                    words.add(w.lower())
        for insight in result.insights:
            for w in insight.insight.split():
                if len(w) >= 2:
                    words.add(w.lower())

        for word in words:
            if word not in index["keywords"]:
                index["keywords"][word] = []
            if task_id not in index["keywords"][word]:
                index["keywords"][word].append(task_id)

        # Index user tags
        for uid, tags in result.user_tags_generated.items():
            for t in tags:
                tag_name = t.tag if isinstance(t, UserTag) else t.get("tag", "")
                if tag_name:
                    if tag_name not in index["tags"]:
                        index["tags"][tag_name] = []
                    if uid not in index["tags"][tag_name]:
                        index["tags"][tag_name].append(uid)

        self._save_index(index)

    def search(self, keywords: list[str] = None, tag_filter: list[str] = None) -> dict:
        """Search across tasks and users.

        Returns {"tasks": [...], "users": [...]}
        """
        index = self._load_index()
        result_tasks = set()
        result_users = set()

        if keywords:
            for kw in keywords:
                kw_lower = kw.lower()
                for word, task_ids in index.get("keywords", {}).items():
                    if kw_lower in word:
                        result_tasks.update(task_ids)

        if tag_filter:
            for tag in tag_filter:
                user_ids = index.get("tags", {}).get(tag, [])
                result_users.update(user_ids)

        # Load summaries for matched items
        tasks = []
        for tid in result_tasks:
            r = self.get_task_result(tid)
            if r:
                tasks.append({
                    "task_id": tid,
                    "description": r.get("plan", {}).get("task_description", "") if r.get("plan") else "",
                    "insights_count": len(r.get("insights", [])),
                })

        users = []
        for uid in result_users:
            store = self.get_user_tags(uid)
            if store:
                users.append({
                    "user_id": uid,
                    "tags": [t.tag for t in store.tags],
                    "last_analyzed": store.last_analyzed,
                })
            else:
                # User in index but not in tag store (tags only in task results)
                matched_tags = [tag for tag in (tag_filter or []) if uid in index.get("tags", {}).get(tag, [])]
                users.append({
                    "user_id": uid,
                    "tags": matched_tags,
                    "last_analyzed": "",
                })

        return {"tasks": tasks, "users": users}

    # ============================
    # Incremental Analysis Support
    # ============================

    def get_users_needing_reanalysis(
        self,
        dimension: str,
        min_depth: str = "medium",
    ) -> list[str]:
        """Find users who haven't been analyzed at sufficient depth for a dimension."""
        depth_order = {"deep": 3, "medium": 2, "light": 1, "skip": 0}
        min_level = depth_order.get(min_depth, 2)

        needs_reanalysis = []
        for fname in os.listdir(self.users_dir):
            if not fname.endswith(".json"):
                continue
            uid = fname[:-5]
            store = self.get_user_tags(uid)
            if not store:
                needs_reanalysis.append(uid)
                continue

            # Check if any tag was generated with sufficient depth for this dimension
            has_sufficient = False
            for t in store.tags:
                if depth_order.get(t.depth, 0) >= min_level:
                    has_sufficient = True
                    break

            if not has_sufficient:
                needs_reanalysis.append(uid)

        return needs_reanalysis

    # ============================
    # Helpers
    # ============================

    def _plan_to_dict(self, plan: AnalysisPlan) -> dict:
        """Serialize AnalysisPlan to dict (handles nested dataclasses)."""
        return {
            "task_id": plan.task_id,
            "task_description": plan.task_description,
            "task_context": plan.task_context,
            "sampling": {
                "total_users": plan.sampling.total_users,
                "groups": [
                    {"name": g.name, "description": g.description,
                     "criteria": g.criteria, "count": g.count,
                     "user_ids": g.user_ids}
                    for g in plan.sampling.groups
                ],
                "rationale": plan.sampling.rationale,
            },
            "dimensions": {
                name: {"name": d.name, "depth": d.depth.value,
                       "description": d.description, "prompt_focus": d.prompt_focus}
                for name, d in plan.dimensions.items()
            },
            "deliverable": {
                "format": plan.deliverable.format,
                "title": plan.deliverable.title,
                "sections": plan.deliverable.sections,
                "traceability": plan.deliverable.traceability,
                "signal_strength": plan.deliverable.signal_strength,
                "language": plan.deliverable.language,
            },
            "estimated_api_calls": plan.estimated_api_calls,
            "estimated_cost_usd": plan.estimated_cost_usd,
            "created_at": plan.created_at,
            "status": plan.status,
        }
