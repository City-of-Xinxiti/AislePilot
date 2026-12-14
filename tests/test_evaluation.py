"""Paired regression reporting and reviewer labels."""

import json

import pytest

from aislepilot.evaluation.compare import compare
from aislepilot.evaluation.runner import report


def fixture(folder, runs):
    folder.mkdir()
    task = {
        "id": "example",
        "group": "clarify",
        "split": "dev",
        "turns": [{"text": "帮我挑把吉他", "actions": ["clarify"], "question": True}],
    }
    metadata = {
        "code": "xyz",
        "commit": "abc",
        "model": "example",
        "tasks": [task],
        "repeat": len(runs),
    }
    (folder / "run.json").write_text(json.dumps(metadata), encoding="utf8")
    with (folder / "traces.jsonl").open("w", encoding="utf8") as f:
        for i, ok in enumerate(runs):
            result = {
                "events": [{"name": "structured", "result": {"action": "clarify"}}],
                "steps": [{"name": "usage", "prompt": 100, "completion": 25}],
                "ms": 500,
                "goal": {},
                "reply": {"products": [], "reply": "平时会用来弹唱吗？" if ok else "好的。"},
            }
            f.write(json.dumps({**task, "run": i, "results": [result]}) + "\n")


def test_task_metrics_and_pairing(tmp_path):
    a, b = tmp_path / "before", tmp_path / "after"
    fixture(a, [False, True])
    fixture(b, [True, True, False])
    metrics = report(a)
    assert metrics["inconsistent_tasks"] == 1
    assert metrics["per_success"]["input_tokens"] == 200
    assert metrics["pending_reviews"] == 2
    assert compare(a, b)["groups"]["all"] == dict(n=2, before=1, after=2, gained=1, lost=0)
    assert compare(a, b)["only_candidate"] == 1
    (a / "reviews.jsonl").write_text(
        json.dumps(dict(id="example", run=1, turn=1, factual=True, useful=False, repeated=False)),
        encoding="utf8",
    )
    reviewed = report(a)
    assert reviewed["pending_reviews"] == 1
    assert reviewed["per_success"]["model_calls"] is None
    assert reviewed["tasks"]["all"]["passed"] == 0
    assert compare(a, b)["groups"]["all"]["before"] == 1
    path = b / "traces.jsonl"
    path.write_text(path.read_text(encoding="utf8").replace("clarify", "search"), encoding="utf8")
    with pytest.raises(ValueError, match="Task content changed"):
        compare(a, b)
