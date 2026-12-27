"""Lightweight SQLite-backed epistemic knowledge graph."""

from __future__ import annotations

import json
import re
import sqlite3
import uuid
from collections.abc import Iterable
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Self

VALID_STATUSES = {"unverified", "corroborated", "contradicted", "falsified"}
NEGATIONS = (" not ", " never ", " no ", " cannot ", " isn't ", " aren't ", " won't ")


@dataclass(frozen=True)
class Claim:
    claim_id: str
    statement: str
    source_url: str
    confidence_score: float
    status: str = "unverified"


def _tokens(statement: str) -> set[str]:
    words = re.findall(r"[a-z0-9]+", statement.lower())
    return {word for word in words if len(word) > 2}


class EpistemicGraph:
    """Stores claims in SQLite and mirrors them to a human-readable JSON graph."""

    def __init__(self, db_path: str | Path = "data/epistemic_graph.sqlite3",
                 json_path: str | Path = "data/knowledge_graph.json") -> None:
        self.db_path = Path(db_path)
        self.json_path = Path(json_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self.json_path.parent.mkdir(parents=True, exist_ok=True)
        self._connect()
        self._initialize()

    def _connect(self) -> sqlite3.Connection:
        connection = sqlite3.connect(self.db_path)
        connection.row_factory = sqlite3.Row
        self.connection = connection
        return connection

    def _initialize(self) -> None:
        self.connection.execute(
            """
            CREATE TABLE IF NOT EXISTS claims (
                claim_id TEXT PRIMARY KEY,
                statement TEXT NOT NULL,
                source_url TEXT NOT NULL,
                confidence_score REAL NOT NULL,
                status TEXT NOT NULL CHECK(status IN ('unverified','corroborated','contradicted','falsified'))
            )
            """
        )
        self.connection.execute(
            """
            CREATE TABLE IF NOT EXISTS contradictions (
                id TEXT PRIMARY KEY,
                claim_a TEXT NOT NULL,
                claim_b TEXT NOT NULL,
                overlap REAL NOT NULL,
                reason TEXT NOT NULL,
                FOREIGN KEY(claim_a) REFERENCES claims(claim_id),
                FOREIGN KEY(claim_b) REFERENCES claims(claim_id)
            )
            """
        )
        self.connection.commit()
        self.export_json()

    def close(self) -> None:
        self.connection.close()

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *_: object) -> None:
        self.close()

    def add_claim(self, statement: str, source_url: str,
                  confidence_score: float = 0.5, status: str = "unverified") -> Claim:
        if status not in VALID_STATUSES:
            raise ValueError(f"Invalid claim status: {status}")
        if not 0.0 <= confidence_score <= 1.0:
            raise ValueError("confidence_score must be between 0 and 1")
        claim = Claim(
            claim_id=str(uuid.uuid4()),
            statement=statement.strip(),
            source_url=source_url,
            confidence_score=float(confidence_score),
            status=status,
        )
        if not claim.statement:
            raise ValueError("Claim statement cannot be empty")
        self.connection.execute(
            "INSERT INTO claims VALUES (?, ?, ?, ?, ?)",
            (claim.claim_id, claim.statement, claim.source_url,
             claim.confidence_score, claim.status),
        )
        self.connection.commit()
        self._detect_contradiction(claim)
        self.export_json()
        return claim

    def add_claims(self, claims: Iterable[tuple[str, str, float]]) -> list[Claim]:
        return [self.add_claim(statement, url, score) for statement, url, score in claims]

    def get_claim(self, claim_id: str) -> Claim | None:
        row = self.connection.execute(
            "SELECT * FROM claims WHERE claim_id = ?", (claim_id,)
        ).fetchone()
        return self._row_to_claim(row) if row else None

    def list_claims(self, status: str | None = None) -> list[Claim]:
        if status:
            rows = self.connection.execute(
                "SELECT * FROM claims WHERE status = ? ORDER BY rowid", (status,)
            ).fetchall()
        else:
            rows = self.connection.execute(
                "SELECT * FROM claims ORDER BY rowid"
            ).fetchall()
        return [self._row_to_claim(row) for row in rows]

    def update_status(self, claim_id: str, status: str) -> Claim:
        if status not in VALID_STATUSES:
            raise ValueError(f"Invalid claim status: {status}")
        cursor = self.connection.execute(
            "UPDATE claims SET status = ? WHERE claim_id = ?", (status, claim_id)
        )
        if cursor.rowcount == 0:
            raise KeyError(f"Unknown claim_id: {claim_id}")
        self.connection.commit()
        self.export_json()
        claim = self.get_claim(claim_id)
        if claim is None:
            raise RuntimeError("Claim disappeared after update")
        return claim

    def _detect_contradiction(self, claim: Claim) -> list[dict[str, object]]:
        found: list[dict[str, object]] = []
        existing = self.connection.execute(
            "SELECT * FROM claims WHERE claim_id != ?", (claim.claim_id,)
        ).fetchall()
        claim_tokens = _tokens(claim.statement)
        claim_negated = any(marker in f" {claim.statement.lower()} " for marker in NEGATIONS)
        for row in existing:
            other = self._row_to_claim(row)
            other_tokens = _tokens(other.statement)
            overlap = (
                len(claim_tokens & other_tokens) / max(min(len(claim_tokens), len(other_tokens)), 1)
            )
            other_negated = any(marker in f" {other.statement.lower()} " for marker in NEGATIONS)
            if overlap >= 0.72 and claim_negated != other_negated:
                record = {
                    "id": str(uuid.uuid4()),
                    "claim_a": claim.claim_id,
                    "claim_b": other.claim_id,
                    "overlap": round(overlap, 4),
                    "reason": "negation polarity differs across highly overlapping claims",
                }
                self.connection.execute(
                    "INSERT OR IGNORE INTO contradictions VALUES (?, ?, ?, ?, ?)",
                    (record["id"], record["claim_a"], record["claim_b"],
                     record["overlap"], record["reason"]),
                )
                found.append(record)
                self.connection.execute(
                    "UPDATE claims SET status = 'contradicted' WHERE claim_id IN (?, ?)",
                    (claim.claim_id, other.claim_id),
                )
        self.connection.commit()
        if found:
            self.export_json()
        return found

    def detect_contradictions(self, threshold: float = 0.72) -> list[dict[str, object]]:
        """Scan every pair, useful after graph imports or threshold changes."""
        rows = self.connection.execute("SELECT * FROM claims").fetchall()
        found: list[dict[str, object]] = []
        for index, first_row in enumerate(rows):
            first = self._row_to_claim(first_row)
            first_tokens = _tokens(first.statement)
            first_negated = any(marker in f" {first.statement.lower()} " for marker in NEGATIONS)
            for second_row in rows[index + 1:]:
                second = self._row_to_claim(second_row)
                second_tokens = _tokens(second.statement)
                overlap = len(first_tokens & second_tokens) / max(
                    min(len(first_tokens), len(second_tokens)), 1
                )
                second_negated = any(marker in f" {second.statement.lower()} " for marker in NEGATIONS)
                if overlap >= threshold and first_negated != second_negated:
                    found.append({
                        "claim_a": first.claim_id,
                        "claim_b": second.claim_id,
                        "overlap": round(overlap, 4),
                        "reason": "negation polarity differs across highly overlapping claims",
                    })
        return found

    def export_json(self) -> dict[str, object]:
        claim_rows = self.connection.execute("SELECT * FROM claims ORDER BY rowid").fetchall()
        contradiction_rows = self.connection.execute(
            "SELECT * FROM contradictions"
        ).fetchall()
        graph = {
            "claims": [asdict(self._row_to_claim(row)) for row in claim_rows],
            "contradictions": [dict(row) for row in contradiction_rows],
        }
        self.json_path.write_text(json.dumps(graph, indent=2), encoding="utf-8")
        return graph

    def stats(self) -> dict[str, int]:
        counts = {status: 0 for status in sorted(VALID_STATUSES)}
        for row in self.connection.execute(
            "SELECT status, COUNT(*) AS count FROM claims GROUP BY status"
        ):
            counts[row["status"]] = row["count"]
        counts["total"] = sum(counts.values())
        counts["contradictions"] = self.connection.execute(
            "SELECT COUNT(*) FROM contradictions"
        ).fetchone()[0]
        return counts

    @staticmethod
    def _row_to_claim(row: sqlite3.Row) -> Claim:
        return Claim(
            claim_id=row["claim_id"],
            statement=row["statement"],
            source_url=row["source_url"],
            confidence_score=float(row["confidence_score"]),
            status=row["status"],
        )
