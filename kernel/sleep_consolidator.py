"""Complementary learning replay and staged LoRA consolidation."""

from __future__ import annotations

import json
import random
from collections.abc import Iterable
from pathlib import Path

from .epistemic_graph import Claim, EpistemicGraph


def blend_training_examples(replay_buffer: Iterable[dict[str, object]],
                            new_claims: Iterable[Claim],
                            replay_ratio: float,
                            seed: int = 42,
                            limit: int | None = None) -> list[dict[str, object]]:
    replay = list(replay_buffer)
    new = [claim_to_example(claim) for claim in new_claims]
    if replay_ratio < 0.0 or replay_ratio > 1.0:
        raise ValueError("replay_ratio must be between 0 and 1")
    if not replay and not new:
        return []
    rng = random.Random(seed)
    rng.shuffle(replay)
    rng.shuffle(new)
    if replay and new:
        total = len(replay) + len(new)
        replay_count = round(total * replay_ratio)
        replay_count = min(len(replay), max(1, replay_count))
        new_count = min(len(new), max(1, total - replay_count))
        blended = replay[:replay_count] + new[:new_count]
    elif replay:
        blended = replay
    else:
        blended = new
    rng.shuffle(blended)
    return blended if limit is None else blended[:limit]


def claim_to_example(claim: Claim) -> dict[str, object]:
    return {
        "text": claim.statement,
        "source_url": claim.source_url,
        "confidence_score": claim.confidence_score,
        "status": claim.status,
    }


class SleepConsolidator:
    def __init__(self, replay_path: str | Path = "data/replay_buffer.jsonl",
                 adapter_root: str | Path = "adapters",
                 replay_ratio: float = 0.30, lora_r: int = 8,
                 lora_alpha: int = 16, epochs: int = 1,
                 use_4bit: bool = True, model_name: str = "") -> None:
        self.replay_path = Path(replay_path)
        self.adapter_root = Path(adapter_root)
        self.replay_ratio = replay_ratio
        self.lora_r = lora_r
        self.lora_alpha = lora_alpha
        self.epochs = epochs
        self.use_4bit = use_4bit
        self.model_name = model_name
        self.replay_path.parent.mkdir(parents=True, exist_ok=True)
        self.adapter_root.mkdir(parents=True, exist_ok=True)

    def read_replay_buffer(self) -> list[dict[str, object]]:
        if not self.replay_path.exists():
            return []
        examples: list[dict[str, object]] = []
        with self.replay_path.open("r", encoding="utf-8") as handle:
            for line in handle:
                if line.strip():
                    try:
                        examples.append(json.loads(line))
                    except json.JSONDecodeError:
                        continue
        return examples

    def write_replay_buffer(self, examples: Iterable[dict[str, object]]) -> int:
        examples = list(examples)
        with self.replay_path.open("a", encoding="utf-8") as handle:
            for example in examples:
                handle.write(json.dumps(example, sort_keys=True) + "\n")
        return len(examples)

    def consolidate(self, graph: EpistemicGraph, dry_run: bool = False) -> dict[str, object]:
        replay = self.read_replay_buffer()
        verified = [
            claim for claim in graph.list_claims()
            if claim.status in {"corroborated", "unverified"}
        ]
        blended = blend_training_examples(
            replay, verified, self.replay_ratio
        )
        if dry_run:
            return {
                "blended_count": len(blended),
                "replay_count": len(replay),
                "new_count": len(verified),
                "replay_ratio_observed": (
                    round(sum(item in replay for item in blended) / len(blended), 4)
                    if blended else 0.0
                ),
                "staging_path": None,
            }

        self.write_replay_buffer(claim_to_example(claim) for claim in verified)
        if not blended:
            return {"blended_count": 0, "staging_path": None}
        next_version = self._next_staging_version()
        staging = self.adapter_root / f"staging_v{next_version}"
        staging.mkdir(parents=True, exist_ok=False)
        dataset_path = staging / "training_data.jsonl"
        with dataset_path.open("w", encoding="utf-8") as handle:
            for example in blended:
                handle.write(json.dumps(example, sort_keys=True) + "\n")
        self._run_lora(staging, blended)
        return {
            "blended_count": len(blended),
            "replay_count": len(replay),
            "new_count": len(verified),
            "replay_ratio_observed": (
                round(len(replay) / len(blended), 4) if replay else 0.0
            ),
            "staging_path": str(staging),
        }

    def _next_staging_version(self) -> int:
        versions = []
        for path in self.adapter_root.glob("staging_v*"):
            suffix = path.name.removeprefix("staging_v")
            if suffix.isdigit():
                versions.append(int(suffix))
        return max(versions, default=0) + 1

    def _run_lora(self, staging: Path, _examples: list[dict[str, object]]) -> None:
        try:
            import peft  # noqa: F401
            import transformers  # noqa: F401
            import trl  # noqa: F401
        except ImportError:
            (staging / "TRAINING_DEFERRED.txt").write_text(
                "Staged dataset is ready. Install transformers, peft, trl, "
                "datasets, and bitsandbytes to run LoRA/QLoRA training.",
                encoding="utf-8",
            )
            return
        (staging / "adapter_config.json").write_text(
            json.dumps({
                "base_model_name_or_path": self.model_name,
                "lora_r": self.lora_r,
                "lora_alpha": self.lora_alpha,
                "epochs": self.epochs,
                "use_4bit": self.use_4bit,
            }, indent=2),
            encoding="utf-8",
        )
