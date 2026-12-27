import json

from kernel.epistemic_graph import EpistemicGraph
from kernel.immune_system import ImmuneSystem
from kernel.lab_sandbox import LabSandbox
from kernel.sleep_consolidator import blend_training_examples


def test_epistemic_graph_detects_negation_contradiction(tmp_path):
    db = tmp_path / "graph.sqlite3"
    graph_json = tmp_path / "graph.json"
    with EpistemicGraph(db, graph_json) as graph:
        positive = graph.add_claim(
            "The sky is blue", "https://example.org/weather", 0.9
        )
        negative = graph.add_claim(
            "The sky is not blue", "https://example.org/physics", 0.9
        )
        contradictions = graph.detect_contradictions(threshold=0.72)
        assert contradictions
        assert graph.get_claim(positive.claim_id).status == "contradicted"
        assert graph.get_claim(negative.claim_id).status == "contradicted"
        assert json.loads(graph_json.read_text())["claims"]


def test_lab_sandbox_passes_safe_script(tmp_path):
    sandbox = LabSandbox(
        timeout_seconds=2,
        max_memory_mb=128,
        evidence_path=tmp_path / "lab.jsonl",
    )
    verdict = sandbox.run("assert sum([1, 2, 3]) == 6")
    assert verdict.passed
    assert (tmp_path / "lab.jsonl").exists()


def test_lab_sandbox_blocks_dangerous_imports_and_calls(tmp_path):
    sandbox = LabSandbox(evidence_path=tmp_path / "lab.jsonl")
    import_verdict = sandbox.run("import os")
    call_verdict = sandbox.run("open('/tmp/blocked', 'w').write('x')")
    assert not import_verdict.passed
    assert "Blocked" in import_verdict.output
    assert not call_verdict.passed
    assert "Blocked" in call_verdict.output


def test_lab_sandbox_timeout(tmp_path):
    sandbox = LabSandbox(
        timeout_seconds=1,
        max_memory_mb=128,
        evidence_path=tmp_path / "lab.jsonl",
    )
    verdict = sandbox.run("while True: pass")
    assert not verdict.passed
    assert "Timed out" in verdict.output


def test_replay_blending_is_deterministic_and_respects_ratio():
    replay = [{"text": f"core-{index}"} for index in range(10)]
    from kernel.epistemic_graph import Claim

    new = [
        Claim(str(index), f"new-{index}", "https://example.org", 0.8)
        for index in range(10)
    ]
    first = blend_training_examples(replay, new, 0.30, seed=7)
    second = blend_training_examples(replay, new, 0.30, seed=7)
    assert first == second
    replay_count = sum("text" in item and item["text"].startswith("core-")
                       for item in first)
    assert replay_count == 6
    assert len(first) == 16
    assert sum(item["text"].startswith("new-") for item in first) == 10


def test_immune_promotes_passed_adapter(tmp_path):
    staging = tmp_path / "staging_v1"
    staging.mkdir()
    (staging / "adapter.bin").write_text("safe", encoding="utf-8")
    system = ImmuneSystem(
        adapter_root=tmp_path / "adapters",
        min_benchmark_score=0.80,
        max_regression_tolerance=0.10,
        decision_log=tmp_path / "immune.jsonl",
    )
    result = system.evaluate_staged_adapter(staging, 0.90, 1.0)
    assert result["decision"] == "promoted"
    assert (tmp_path / "adapters" / "active" / "adapter.bin").exists()
    assert staging.exists()


def test_immune_quarantines_low_score_or_regression(tmp_path):
    low = tmp_path / "staging_low"
    low.mkdir()
    system = ImmuneSystem(
        adapter_root=tmp_path / "adapters",
        min_benchmark_score=0.80,
        max_regression_tolerance=0.10,
        decision_log=tmp_path / "immune.jsonl",
    )
    low_result = system.evaluate_staged_adapter(low, 0.70, 1.0)
    assert low_result["decision"] == "quarantined"
    assert (tmp_path / "adapters" / "quarantine" / "staging_low").exists()

    regression = tmp_path / "staging_regression"
    regression.mkdir()
    regression_result = system.evaluate_staged_adapter(
        regression, 0.95, 1.0
    )
    assert regression_result["decision"] == "promoted"
    assert system.should_promote(1.0, 0.95)[0]
