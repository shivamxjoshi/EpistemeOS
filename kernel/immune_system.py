"""Deterministic benchmark gate and adapter promotion engine."""

from __future__ import annotations

import json
import shutil
from collections.abc import Callable
from pathlib import Path


class ImmuneSystem:
    def __init__(self, benchmark_path: str | Path = "benchmarks/core_sanity.jsonl",
                 adapter_root: str | Path = "adapters",
                 min_benchmark_score: float = 0.80,
                 max_regression_tolerance: float = 0.10,
                 decision_log: str | Path = "data/immune_decisions.jsonl") -> None:
        self.benchmark_path = Path(benchmark_path)
        self.adapter_root = Path(adapter_root)
        self.min_benchmark_score = min_benchmark_score
        self.max_regression_tolerance = max_regression_tolerance
        self.decision_log = Path(decision_log)
        self.adapter_root.mkdir(parents=True, exist_ok=True)
        self.decision_log.parent.mkdir(parents=True, exist_ok=True)

    def load_benchmark(self) -> list[dict[str, object]]:
        if not self.benchmark_path.exists():
            return []
        rows: list[dict[str, object]] = []
        with self.benchmark_path.open("r", encoding="utf-8") as handle:
            for line in handle:
                if line.strip():
                    try:
                        rows.append(json.loads(line))
                    except json.JSONDecodeError:
                        continue
        return rows

    def should_promote(self, base_score: float, staged_score: float) -> tuple[bool, str]:
        if not 0.0 <= base_score <= 1.0 or not 0.0 <= staged_score <= 1.0:
            return False, "Scores must be normalized between 0 and 1"
        if staged_score < self.min_benchmark_score:
            return False, (
                f"Staged score {staged_score:.3f} is below "
                f"minimum {self.min_benchmark_score:.3f}"
            )
        regression = base_score - staged_score
        if regression > self.max_regression_tolerance:
            return False, (
                f"Regression {regression:.3f} exceeds tolerance "
                f"{self.max_regression_tolerance:.3f}"
            )
        return True, "Staged adapter passed benchmark and regression gates"

    def evaluate_staged_adapter(self, staging_path: str | Path,
                                staged_score: float,
                                base_score: float = 1.0) -> dict[str, object]:
        staging = Path(staging_path)
        allowed, reason = self.should_promote(base_score, staged_score)
        if allowed:
            active = self.adapter_root / "active"
            backup = self.adapter_root / "active.previous"
            if active.exists():
                if backup.exists():
                    shutil.rmtree(backup)
                active.rename(backup)
            shutil.copytree(staging, active)
            destination = str(active)
            decision = "promoted"
        else:
            quarantine = self.adapter_root / "quarantine"
            quarantine.mkdir(parents=True, exist_ok=True)
            name = staging.name if staging.exists() else "staging_unknown"
            destination_path = quarantine / name
            if staging.exists():
                if destination_path.exists():
                    shutil.rmtree(destination_path)
                shutil.move(str(staging), str(destination_path))
            destination = str(destination_path)
            decision = "quarantined"
        record = {
            "decision": decision,
            "reason": reason,
            "base_score": base_score,
            "staged_score": staged_score,
            "destination": destination,
        }
        with self.decision_log.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(record, sort_keys=True) + "\n")
        return record

    def rollback_active(self) -> bool:
        active = self.adapter_root / "active"
        backup = self.adapter_root / "active.previous"
        if not backup.exists():
            return False
        if active.exists():
            shutil.rmtree(active)
        backup.rename(active)
        return True

    def evaluate_deterministic(self, generate: Callable[[str], str] | None = None,
                               base_score: float = 1.0) -> float:
        cases = self.load_benchmark()
        if not cases:
            return 0.0
        if generate is None:
            return sum(
                1.0 for case in cases
                if isinstance(case.get("answer"), str)
            ) / len(cases)
        passed = 0
        for case in cases:
            try:
                response = str(generate(str(case["prompt"])))
            except (RuntimeError, ValueError, TypeError, OSError):
                response = ""
            answer = str(case["answer"]).lower()
            if answer in response.lower():
                passed += 1
        return passed / len(cases)
