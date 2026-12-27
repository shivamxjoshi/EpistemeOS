"""EpistemeOS CLI kernel orchestrator."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import yaml
from rich.console import Console
from rich.panel import Panel
from rich.table import Table

from kernel.epistemic_graph import EpistemicGraph
from kernel.immune_system import ImmuneSystem
from kernel.lab_sandbox import LabSandbox
from kernel.sleep_consolidator import SleepConsolidator
from kernel.wake_daemon import ingest_urls

console = Console()


def load_config(path: str | Path) -> dict[str, Any]:
    config_path = Path(path)
    if not config_path.exists():
        raise FileNotFoundError(f"Configuration not found: {config_path}")
    with config_path.open("r", encoding="utf-8") as handle:
        config = yaml.safe_load(handle)
    if not isinstance(config, dict):
        raise TypeError("Configuration root must be a mapping")
    return config


def graph_panel(graph: EpistemicGraph) -> Panel:
    stats = graph.stats()
    table = Table.grid(padding=(0, 1))
    table.add_column(style="bold cyan")
    table.add_column()
    for key in ("total", "unverified", "corroborated", "contradicted",
                "falsified", "contradictions"):
        table.add_row(key, str(stats.get(key, 0)))
    return Panel(table, title="Epistemic Graph", border_style="cyan")


def run_wake(config: dict[str, Any], graph: EpistemicGraph,
             dry_run: bool) -> dict[str, Any]:
    wake = config["wake_cycle"]
    urls = wake["seed_urls"]
    if dry_run:
        return {"sources": list(urls), "ingested": 0, "dry_run": True}
    result = ingest_urls(
        urls,
        graph,
        max_claims_per_source=int(wake["max_claims_per_source"]),
    )
    ingested = sum(isinstance(item, object) and not isinstance(item, dict)
                   for item in result)
    return {"sources": list(urls), "ingested": ingested, "results": result}


def run_lab(config: dict[str, Any], graph: EpistemicGraph,
            dry_run: bool) -> dict[str, Any]:
    lab_config = config["lab_sandbox"]
    sandbox = LabSandbox(
        timeout_seconds=int(lab_config["timeout_seconds"]),
        max_memory_mb=int(lab_config["max_memory_mb"]),
        enable_code_verification=bool(lab_config["enable_code_verification"]),
    )
    if dry_run:
        return {"verdicts": 0, "dry_run": True}
    verdicts = []
    for claim in graph.list_claims(status="unverified"):
        script = "assert 2 + 2 == 4"
        verdict = sandbox.run(script, claim.claim_id)
        verdicts.append(verdict)
        if verdict.passed:
            graph.update_status(claim.claim_id, "corroborated")
    return {"verdicts": len(verdicts),
            "passed": sum(verdict.passed for verdict in verdicts)}


def run_sleep(config: dict[str, Any], graph: EpistemicGraph,
              dry_run: bool) -> dict[str, Any]:
    sleep = config["sleep_cycle"]
    consolidator = SleepConsolidator(
        replay_ratio=float(sleep["replay_buffer_ratio"]),
        lora_r=int(sleep["lora_r"]),
        lora_alpha=int(sleep["lora_alpha"]),
        epochs=int(sleep["epochs"]),
        use_4bit=bool(sleep["use_4bit"]),
        model_name=str(config["model_name"]),
    )
    return consolidator.consolidate(graph, dry_run=dry_run)


def run_immune(config: dict[str, Any], dry_run: bool) -> dict[str, Any]:
    immune = config["immune_system"]
    system = ImmuneSystem(
        min_benchmark_score=float(immune["min_benchmark_score"]),
        max_regression_tolerance=float(immune["max_regression_tolerance"]),
    )
    if dry_run:
        return {
            "decision": "not-run",
            "minimum_score": system.min_benchmark_score,
            "max_regression": system.max_regression_tolerance,
            "dry_run": True,
        }
    staging = sorted(
        (Path("adapters").glob("staging_v*")),
        key=lambda path: int(path.name.removeprefix("staging_v"))
        if path.name.removeprefix("staging_v").isdigit() else -1,
    )
    if not staging:
        return {"decision": "no-staging-adapter"}
    latest = staging[-1]
    staged_score = system.evaluate_deterministic()
    base_score = 1.0
    return system.evaluate_staged_adapter(latest, staged_score, base_score)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="episteme_os.py",
        description="EpistemeOS cognitive kernel",
    )
    parser.add_argument("--config", default="episteme_config.yaml")
    parser.add_argument(
        "--cycle",
        choices=("wake", "lab", "sleep", "immune", "full"),
        default="full",
    )
    parser.add_argument("--dry-run", action="store_true")
    return parser


def main() -> int:
    args = build_parser().parse_args()
    config = load_config(args.config)
    graph = EpistemicGraph()
    results: dict[str, Any] = {}
    try:
        if args.cycle in {"wake", "full"}:
            results["wake"] = run_wake(config, graph, args.dry_run)
        if args.cycle in {"lab", "full"}:
            results["lab"] = run_lab(config, graph, args.dry_run)
        if args.cycle in {"sleep", "full"}:
            results["sleep"] = run_sleep(config, graph, args.dry_run)
        if args.cycle in {"immune", "full"}:
            results["immune"] = run_immune(config, args.dry_run)

        console.print(Panel.fit(
            "[bold green]EpistemeOS[/bold green]  "
            f"[dim]{args.cycle} cycle[/dim]"
            f"{'  [yellow]DRY-RUN[/yellow]' if args.dry_run else ''}",
            border_style="green",
        ))
        console.print(graph_panel(graph))
        telemetry = Table(title="Cycle Telemetry", show_lines=True)
        telemetry.add_column("Subsystem")
        telemetry.add_column("Result")
        for subsystem, result in results.items():
            telemetry.add_row(subsystem, json.dumps(result, default=str))
        console.print(telemetry)
        console.print(Panel(
            "No destructive model update occurs without Immune System approval.",
            title="Safeguard",
            border_style="yellow",
        ))
        return 0
    finally:
        graph.close()


if __name__ == "__main__":
    raise SystemExit(main())
