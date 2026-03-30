"""Tests for the Asset Library."""

import json
import os
import shutil
import sys
import tempfile

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from asset_library import AssetLibrary
from models_v2 import (
    AnalysisDimension,
    AnalysisPlan,
    ComparisonGroup,
    DeliverableSpec,
    DepthLevel,
    SamplingStrategy,
    TaskInsight,
    TaskResult,
    UserTag,
)


def make_tag(tag="test_tag", category="behavior", task_id="task1", confidence=0.8, depth="medium"):
    return UserTag(
        tag=tag, category=category, confidence=confidence,
        source_task_id=task_id, source_evidence=["evidence1"],
        timestamp="2026-03-19T10:00:00", depth=depth,
    )


def make_plan(task_id="test-task"):
    return AnalysisPlan(
        task_id=task_id,
        task_description="Test task description about replays",
        task_context="Testing context",
        sampling=SamplingStrategy(
            total_users=10,
            groups=[ComparisonGroup(name="all", description="all users", criteria="none", count=10)],
            rationale="Test sampling",
        ),
        dimensions={"emotional_arc": AnalysisDimension(
            name="emotional_arc", depth=DepthLevel.DEEP,
            description="test", prompt_focus="test",
        )},
        deliverable=DeliverableSpec(format="insight_list", title="Test", sections=["Overview"]),
        created_at="2026-03-19T10:00:00",
    )


class TestAssetLibrary:
    def setup_method(self):
        self.tmpdir = tempfile.mkdtemp()
        self.lib = AssetLibrary(base_dir=self.tmpdir)

    def teardown_method(self):
        shutil.rmtree(self.tmpdir)

    # --- User Tags ---

    def test_save_and_get_user_tags(self):
        tags = [make_tag("deep_investor", "engagement"), make_tag("military_fan", "content")]
        self.lib.save_user_tags("user1", tags)

        store = self.lib.get_user_tags("user1")
        assert store is not None
        assert store.user_id == "user1"
        assert len(store.tags) == 2
        assert store.tags[0].tag == "deep_investor"
        assert store.analysis_count == 1

    def test_get_nonexistent_user(self):
        assert self.lib.get_user_tags("nonexistent") is None

    def test_merge_tags_same_task(self):
        """Same tag from same task: update."""
        self.lib.save_user_tags("user1", [make_tag("tag1", "cat1", "task1", 0.7)])
        self.lib.save_user_tags("user1", [make_tag("tag1", "cat1", "task1", 0.9)])

        store = self.lib.get_user_tags("user1")
        assert len(store.tags) == 1
        assert store.tags[0].confidence == 0.9  # updated
        assert store.analysis_count == 2

    def test_merge_tags_different_task(self):
        """Same tag from different task: boost confidence."""
        self.lib.save_user_tags("user1", [make_tag("tag1", "cat1", "task1", 0.7)])
        self.lib.save_user_tags("user1", [make_tag("tag1", "cat1", "task2", 0.7)])

        store = self.lib.get_user_tags("user1")
        assert len(store.tags) == 1
        assert store.tags[0].confidence > 0.7  # boosted

    def test_merge_tags_new_tag(self):
        """New tag: added alongside existing."""
        self.lib.save_user_tags("user1", [make_tag("tag1", "cat1")])
        self.lib.save_user_tags("user1", [make_tag("tag2", "cat2")])

        store = self.lib.get_user_tags("user1")
        assert len(store.tags) == 2

    def test_search_users_by_tag(self):
        self.lib.save_user_tags("user1", [make_tag("replay_seeker")])
        self.lib.save_user_tags("user2", [make_tag("deep_investor")])
        self.lib.save_user_tags("user3", [make_tag("replay_seeker")])

        found = self.lib.search_users_by_tag("replay_seeker")
        assert set(found) == {"user1", "user3"}

    def test_get_all_user_tags(self):
        self.lib.save_user_tags("user1", [make_tag("t1")])
        self.lib.save_user_tags("user2", [make_tag("t2")])

        all_tags = self.lib.get_all_user_tags()
        assert len(all_tags) == 2
        assert "user1" in all_tags
        assert "user2" in all_tags

    # --- Task Results ---

    def test_save_and_get_task_plan(self):
        plan = make_plan("my-task")
        self.lib.save_task_plan(plan)

        task_dir = os.path.join(self.tmpdir, "tasks", "my-task")
        assert os.path.exists(os.path.join(task_dir, "plan.json"))

    def test_save_and_get_task_result(self):
        result = TaskResult(
            task_id="my-task",
            plan=make_plan("my-task"),
            insights=[TaskInsight(insight="Users replay when frustrated", signal_strength="strong",
                                  supporting_users=["u1", "u2"])],
            deliverable_path="assets/tasks/my-task/deliverable.md",
            per_user_summaries={"u1": "summary1"},
            user_tags_generated={"u1": [make_tag("tag1")]},
            created_at="2026-03-19T10:00:00",
        )
        self.lib.save_task_result(result)

        loaded = self.lib.get_task_result("my-task")
        assert loaded is not None
        assert loaded["task_id"] == "my-task"
        assert len(loaded["insights"]) == 1

    def test_list_tasks(self):
        self.lib.save_task_plan(make_plan("task-a"))
        self.lib.save_task_plan(make_plan("task-b"))

        tasks = self.lib.list_tasks()
        assert len(tasks) == 2

    def test_save_deliverable(self):
        path = self.lib.save_deliverable("my-task", "# Deliverable\nContent here")
        assert os.path.exists(path)
        with open(path) as f:
            assert "Content here" in f.read()

    # --- Search ---

    def test_search_by_keyword(self):
        result = TaskResult(
            task_id="replay-study",
            plan=make_plan("replay-study"),
            insights=[TaskInsight(insight="replay behavior is common")],
            per_user_summaries={},
            user_tags_generated={},
            created_at="2026-03-19",
        )
        self.lib.save_task_result(result)

        found = self.lib.search(keywords=["replay"])
        assert len(found["tasks"]) >= 1

    def test_search_by_tag(self):
        result = TaskResult(
            task_id="t1",
            plan=make_plan("t1"),
            insights=[],
            per_user_summaries={},
            user_tags_generated={"u1": [make_tag("deep_investor")]},
            created_at="2026-03-19",
        )
        self.lib.save_task_result(result)

        found = self.lib.search(tag_filter=["deep_investor"])
        assert "u1" in [u["user_id"] for u in found["users"]] or len(found["tasks"]) > 0


def run_tests():
    """Simple test runner without pytest dependency."""
    test = TestAssetLibrary()
    tests = [m for m in dir(test) if m.startswith("test_")]
    passed = 0
    failed = 0
    for name in tests:
        test.setup_method()
        try:
            getattr(test, name)()
            print(f"  ✅ {name}")
            passed += 1
        except Exception as e:
            print(f"  ❌ {name}: {e}")
            failed += 1
        finally:
            test.teardown_method()

    print(f"\n{passed}/{passed + failed} tests passed")
    return failed == 0


if __name__ == "__main__":
    print("Running Asset Library tests...\n")
    success = run_tests()
    sys.exit(0 if success else 1)
