from __future__ import annotations

import importlib.util
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
EVALS = ROOT / "evals"


def _load_probe():
    sys.path.insert(0, str(EVALS))
    try:
        spec = importlib.util.spec_from_file_location(
            "intent_fidelity_motor_parse_boundary_probe",
            EVALS / "intent_fidelity_motor_parse_boundary_probe.py",
        )
        assert spec is not None and spec.loader is not None
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        return module
    finally:
        sys.path.pop(0)


def test_motor_parse_boundary_detects_module_qualified_relative_import() -> None:
    probe = _load_probe()
    source = """
from . import llm_compiler

llm_compiler.parse_motor_command("move forward")
"""

    violations = probe._violations_in_source(source, Path("jeenom/example.py"))

    assert any("calls llm_compiler.parse_motor_command" in item for item in violations)
