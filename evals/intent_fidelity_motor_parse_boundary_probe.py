"""13B.5n static boundary: motor meaning is parsed only in llm_compiler."""
from __future__ import annotations

import ast
from pathlib import Path
from typing import Any

from harness import emit_result


ROOT = Path(__file__).resolve().parents[1]
FORBIDDEN = frozenset({"parse_motor_command", "parse_motor_clause", "normalize_motor_step"})


def _qualified_name(node: ast.expr) -> str | None:
    parts: list[str] = []
    while isinstance(node, ast.Attribute):
        parts.append(node.attr)
        node = node.value
    if not isinstance(node, ast.Name):
        return None
    parts.append(node.id)
    return ".".join(reversed(parts))


def _violations_in_source(source: str, path: Path) -> list[str]:
    violations: list[str] = []
    tree = ast.parse(source, filename=str(path))
    aliases: set[str] = set()
    module_aliases: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                if alias.name in {"llm_compiler", "jeenom.llm_compiler"}:
                    module_aliases.add(alias.asname or alias.name)
        if isinstance(node, ast.ImportFrom):
            if node.module in {None, "jeenom"}:
                for alias in node.names:
                    if alias.name == "llm_compiler":
                        module_aliases.add(alias.asname or alias.name)
            if node.module in {"llm_compiler", "jeenom.llm_compiler"}:
                for alias in node.names:
                    if alias.name in FORBIDDEN:
                        aliases.add(alias.asname or alias.name)
                        violations.append(f"{path}:{node.lineno}: imports {alias.name}")
        if isinstance(node, ast.Call):
            if isinstance(node.func, ast.Name):
                if node.func.id in FORBIDDEN or node.func.id in aliases:
                    violations.append(f"{path}:{node.lineno}: calls {node.func.id}")
            elif isinstance(node.func, ast.Attribute):
                qualified = _qualified_name(node.func)
                if qualified is None:
                    continue
                module_name, _, function_name = qualified.rpartition(".")
                if function_name in FORBIDDEN and module_name in module_aliases:
                    violations.append(f"{path}:{node.lineno}: calls {qualified}")
    return sorted(set(violations))


def _violations() -> list[str]:
    violations: list[str] = []
    for path in sorted((ROOT / "jeenom").glob("*.py")):
        if path.name == "llm_compiler.py":
            continue
        violations.extend(
            _violations_in_source(path.read_text(), path.relative_to(ROOT))
        )
    return sorted(set(violations))


def main() -> int:
    violations = _violations()
    metrics = {"motor_parsing_confined_to_compiler": not violations}
    details: dict[str, Any] = {"violations": violations}
    return emit_result(
        metrics,
        details,
        pass_metric="motor_parsing_confined_to_compiler",
    )


if __name__ == "__main__":
    raise SystemExit(main())
