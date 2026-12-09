"""The distribution ships `pymdp_mcp`, never the official SDK's `mcp` name.

Through 1.0.3 the wheel installed `src/mcp` as a top-level `mcp` package, the
same import name as the Model Context Protocol Python SDK. Installing both put
one of them in front of the other. 2.0.0 renames the import package to
`pymdp_mcp` with no compatibility shim; these checks keep that layout honest.
"""
import ast
import importlib.util
import json
import os
import subprocess
import sys
import tomllib
from pathlib import Path

import pytest

import pymdp_mcp

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
PACKAGE = SRC / "pymdp_mcp"

IMPORT_CHECK = """
import importlib.util
import json

import pymdp_mcp

spec = importlib.util.find_spec("mcp")
print(json.dumps({
    "pymdp_mcp": str(pymdp_mcp.__file__),
    "mcp": None if spec is None else spec.origin,
}))
"""


def resolve_in_subprocess() -> dict:
    """Import the project package in a clean process with `src` first on the path."""
    env = os.environ.copy()
    env["PYTHONPATH"] = os.pathsep.join(
        part for part in (str(SRC), env.get("PYTHONPATH")) if part
    )
    completed = subprocess.run(
        [sys.executable, "-c", IMPORT_CHECK],
        cwd=ROOT,
        env=env,
        capture_output=True,
        text=True,
        check=True,
    )
    return json.loads(completed.stdout)


@pytest.fixture(scope="module")
def import_paths():
    """Resolve both modules once; importing pymdp_mcp dominates the check."""
    return resolve_in_subprocess()


def top_level_imports(path: Path):
    """Yield `(line, module)` for absolute imports in one Python file."""
    tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                yield node.lineno, alias.name
        elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
            yield node.lineno, node.module


def test_wheel_target_ships_only_pymdp_mcp():
    project = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    wheel = project["tool"]["hatch"]["build"]["targets"]["wheel"]
    assert project["project"]["name"] == "pymdp-mcp"
    assert wheel["packages"] == ["src/pymdp_mcp"]
    assert (PACKAGE / "__init__.py").is_file()
    assert not (SRC / "mcp").exists(), "a top-level `mcp` package would shadow the SDK"


def test_shipped_sources_never_import_the_mcp_name():
    offenders = []
    for path in sorted(PACKAGE.rglob("*.py")):
        for line, module in top_level_imports(path):
            if module == "mcp" or module.startswith("mcp."):
                offenders.append(f"{path.relative_to(ROOT)}:{line}: {module}")
    assert not offenders, "shipped code must import pymdp_mcp, not mcp: " + ", ".join(offenders)


def test_the_project_package_does_not_claim_the_mcp_name(import_paths):
    assert Path(import_paths["pymdp_mcp"]).resolve() == (PACKAGE / "__init__.py").resolve()
    sdk = import_paths["mcp"]
    if sdk is not None:
        assert not Path(sdk).resolve().is_relative_to(SRC.resolve()), sdk


@pytest.mark.skipif(
    importlib.util.find_spec("mcp") is None,
    reason="official `mcp` SDK is not installed in the locked project environment",
)
def test_pymdp_mcp_and_official_sdk_import_side_by_side(import_paths):
    project_module = Path(import_paths["pymdp_mcp"]).resolve()
    sdk_module = Path(import_paths["mcp"]).resolve()
    assert project_module == (PACKAGE / "__init__.py").resolve()
    assert project_module != sdk_module
    assert not sdk_module.is_relative_to(SRC.resolve())
