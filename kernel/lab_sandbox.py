"""Restricted local execution of verification scripts."""

from __future__ import annotations

import ast
import json
import os
import resource
import subprocess
import sys
import tempfile
import uuid
from dataclasses import asdict, dataclass
from pathlib import Path

BLOCKED_IMPORTS = {
    "os", "shutil", "socket", "subprocess", "requests", "urllib",
    "pathlib", "ctypes", "multiprocessing", "signal",
}
BLOCKED_CALLS = {
    "eval", "exec", "compile", "open", "__import__", "input",
    "system", "popen", "remove", "rmtree", "unlink",
}


@dataclass(frozen=True)
class LabVerdict:
    verdict_id: str
    claim_id: str | None
    script: str
    passed: bool
    output: str
    evidence: str


class LabSandbox:
    def __init__(self, timeout_seconds: int = 5, max_memory_mb: int = 256,
                 evidence_path: str | Path = "data/lab_evidence.jsonl",
                 enable_code_verification: bool = True) -> None:
        self.timeout_seconds = max(1, timeout_seconds)
        self.max_memory_mb = max(32, max_memory_mb)
        self.enable_code_verification = enable_code_verification
        self.evidence_path = Path(evidence_path)
        self.evidence_path.parent.mkdir(parents=True, exist_ok=True)

    def validate_script(self, script: str) -> str | None:
        try:
            tree = ast.parse(script)
        except SyntaxError as exc:
            return f"Syntax error: {exc.msg}"
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for name in node.names:
                    if name.name.split(".")[0] in BLOCKED_IMPORTS:
                        return f"Blocked import: {name.name}"
            elif isinstance(node, ast.ImportFrom):
                if node.module and node.module.split(".")[0] in BLOCKED_IMPORTS:
                    return f"Blocked import: {node.module}"
            elif isinstance(node, ast.Call):
                name = self._call_name(node.func)
                if name and name.split(".")[-1] in BLOCKED_CALLS:
                    return f"Blocked call: {name}"
            elif isinstance(node, (ast.Delete, ast.Global, ast.Nonlocal)):
                return f"Blocked AST operation: {type(node).__name__}"
        return None

    @staticmethod
    def _call_name(node: ast.AST) -> str | None:
        if isinstance(node, ast.Name):
            return node.id
        if isinstance(node, ast.Attribute):
            prefix = LabSandbox._call_name(node.value)
            return f"{prefix}.{node.attr}" if prefix else node.attr
        return None

    def run(self, script: str, claim_id: str | None = None) -> LabVerdict:
        if not self.enable_code_verification:
            return self._record(script, claim_id, False,
                                "Code verification is disabled", "")
        security_error = self.validate_script(script)
        if security_error:
            return self._record(script, claim_id, False, security_error, security_error)

        def limits() -> None:
            memory = self.max_memory_mb * 1024 * 1024
            resource.setrlimit(resource.RLIMIT_AS, (memory, memory))
            resource.setrlimit(resource.RLIMIT_NPROC, (32, 32))
            resource.setrlimit(resource.RLIMIT_FSIZE, (1024 * 1024, 1024 * 1024))

        try:
            with tempfile.TemporaryDirectory(prefix="episteme-lab-") as workdir:
                env = {"PATH": os.environ.get("PATH", "/usr/bin:/bin"),
                       "PYTHONHASHSEED": "0", "HOME": workdir}
                result = subprocess.run(
                    [sys.executable, "-I", "-c", script],
                    cwd=workdir,
                    env=env,
                    capture_output=True,
                    text=True,
                    timeout=self.timeout_seconds,
                    preexec_fn=limits,
                    check=False,
                )
            passed = result.returncode == 0
            output = (result.stdout + result.stderr).strip()
            evidence = json.dumps({
                "claim_id": claim_id,
                "returncode": result.returncode,
                "output": output,
            })
        except subprocess.TimeoutExpired:
            passed = False
            output = f"Timed out after {self.timeout_seconds}s"
            evidence = json.dumps({"claim_id": claim_id, "error": "timeout"})
        except (OSError, subprocess.SubprocessError) as exc:
            passed = False
            output = f"Execution error: {exc}"
            evidence = json.dumps({"claim_id": claim_id, "error": str(exc)})
        return self._record(script, claim_id, passed, output, evidence)

    def _record(self, script: str, claim_id: str | None,
                passed: bool, output: str, evidence: str) -> LabVerdict:
        verdict = LabVerdict(
            verdict_id=str(uuid.uuid4()),
            claim_id=claim_id,
            script=script,
            passed=passed,
            output=output,
            evidence=evidence,
        )
        with self.evidence_path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(asdict(verdict), sort_keys=True) + "\n")
        return verdict
