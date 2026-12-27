# EpistemeOS

[![CI](https://github.com/shivamxjoshi/EpistemeOS/actions/workflows/ci.yml/badge.svg)](https://github.com/shivamxjoshi/EpistemeOS/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

**EpistemeOS** is a lightweight, open-source cognitive operating system for open-weight Hugging Face language models. It converts ordinary model weights into a self-falsifying learning loop: ingest evidence while awake, verify testable claims in a restricted lab, consolidate verified knowledge under replay, and promote only safe adapters.

The system is designed around two central scientific ideas:

- **Complementary Learning Systems:** new evidence is consolidated alongside a persistent replay of core knowledge, preserving earlier competencies while adding new claims.
- **Epistemic immunity:** every adapter is staged and benchmarked before it can become active, preventing silent regressions and retaining rollback isolation.

## Architecture

```text
                         EpistemeOS
                              |
          +-------------------+-------------------+
          |                   |                   |
       WAKE                 LAB                 SLEEP
   Fetch + Extract       Restricted Tests     Replay + LoRA
          |                   |                   |
          +------------------Epistemic Graph------+ 
                              |
                         IMMUNE SYSTEM
                    Benchmark -> Promote / Quarantine
                              |
                         Active Adapter
```

```text
  Seed URLs
     |
     v
  Clean Text -> Atomic Claims -> SQLite Knowledge Graph
                                  |        |
                                  |        +-> Contradiction Analysis
                                  v
                         Lab Evidence (PASS/FAIL)
                                  |
                                  v
           Replay Buffer + Verified Claims -> QLoRA Staging
                                  |
                                  v
               Base Model Benchmark vs. Staged Adapter
                          /               \
                    PROMOTE             QUARANTINE
                         |                    |
                  adapters/active      adapters/quarantine
```

## Repository layout

| Path | Purpose |
|---|---|
| `episteme_config.yaml` | Master model, cycle, sandbox, replay, and immune settings |
| `kernel/epistemic_graph.py` | SQLite and JSON knowledge graph |
| `kernel/wake_daemon.py` | URL retrieval and claim extraction |
| `kernel/lab_sandbox.py` | Timeout-limited restricted Python verification |
| `kernel/sleep_consolidator.py` | Replay blending and staged LoRA/QLoRA consolidation |
| `kernel/immune_system.py` | Benchmark gate, promotion, quarantine, and rollback |
| `episteme_os.py` | Rich terminal CLI orchestrator |
| `benchmarks/core_sanity.jsonl` | Deterministic safety and competency benchmark |
| `tests/test_kernel_smoke.py` | Offline graph, sandbox, replay, and immune tests |

## Quickstart

Requires Python 3.10+.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -U pip
pip install -r requirements.txt

# Offline, no-network telemetry and graph initialization
python episteme_os.py --config episteme_config.yaml --cycle full --dry-run

# Run only a cycle
python episteme_os.py --cycle wake
python episteme_os.py --cycle lab
python episteme_os.py --cycle sleep
python episteme_os.py --cycle immune
```

For training, configure a model and run an actual sleep cycle. EpistemeOS stages
LoRA/QLoRA artifacts under `adapters/staging_vN/`; an actual Hugging Face training
loop should receive the blended JSONL dataset and the settings from this
configuration. Until the optional model dependencies are present, the
consolidator preserves a complete staged dataset and emits
`TRAINING_DEFERRED.txt`.

## Scientific safeguards

- Claims are represented with provenance and confidence rather than silently
  converted into facts.
- Overlapping statements with opposing negation polarity are marked
  `contradicted`.
- Verification subprocesses run with timeouts, memory limits, isolated working
  directories, AST import/call blocking, and process restrictions.
- Replay data is append-only and independently blended with newly verified
  evidence.
- Staging adapters are never activated directly: benchmark score and relative
  regression gates decide promotion or quarantine.
- `adapters/active.previous/` records the previous active adapter for rollback.

This is a kernel and reference architecture, not a guarantee that any model or
extracted statement is correct. Production deployments should add stronger
content isolation, signed evidence, external fact-checking, and hardware-level
container sandboxing.

## Development

```bash
ruff check .
pytest -q
```

The unit suite requires no network access and no GPU.

## License

MIT. See [LICENSE](LICENSE).
