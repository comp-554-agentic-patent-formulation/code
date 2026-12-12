"""Exercise failure reporting and resume without a model server."""
from types import SimpleNamespace

import pytest

from apo import run
from apo.config import load_config
from apo.evaluators.run_eval import _parallel, read_jsonl


def test_runner_surfaces_failed_patent(monkeypatch, tmp_path):
    world = SimpleNamespace(cfg=load_config(profile="nots"), max_workers=1, sample=[{"id": "1"}])
    monkeypatch.setattr(run, "initial_claims", lambda *args: {"1": {}})

    def fail(*args):
        raise RuntimeError("server unavailable")

    monkeypatch.setattr(run, "run_one", fail)
    with pytest.raises(RuntimeError, match="1 jobs failed"):
        run.cmd_optimize(world, ["full"], 1, 1, tmp_path, {})


def test_evaluation_retries_only_missing_scores(tmp_path):
    world = SimpleNamespace(max_workers=1)
    items = [{"id": "a"}, {"id": "b"}]
    out = tmp_path / "judge.jsonl"

    def partial(item):
        if item["id"] == "a":
            raise RuntimeError("server unavailable")
        return item

    with pytest.raises(RuntimeError, match="judge: 1 failed"):
        _parallel(world, partial, items, out, "judge")
    assert read_jsonl(out) == [items[1]]
    _parallel(world, lambda item: item, items, out, "judge")
    assert read_jsonl(out) == [items[1], items[0]]
