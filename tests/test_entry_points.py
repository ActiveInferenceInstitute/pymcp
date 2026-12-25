"""The retired legacy REST launcher stays gone and retained entry points stay wired."""

from __future__ import annotations

import inspect
import os
import subprocess
import sys
import tomllib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def _run_help(script: str) -> subprocess.CompletedProcess[str]:
    env = {**os.environ, "PYTHONPATH": str(ROOT / "src")}
    return subprocess.run(
        [sys.executable, "-B", str(ROOT / script), "--help"],
        cwd=ROOT,
        env=env,
        capture_output=True,
        text=True,
        timeout=60,
        check=False,
    )


def test_legacy_standalone_rest_server_is_retired():
    assert not (ROOT / "scripts/start_mcp_server.py").exists()
    assert not (ROOT / "scripts/pymcp_examples.py").exists()
    launcher = (ROOT / "scripts/start_fastapi_server.py").read_text(encoding="utf-8")
    assert "pymdp_mcp.server.app" in launcher
    assert "create_app" in launcher
    assert "workers=1" in launcher and "reload=False" in launcher
    runner = (ROOT / "scripts/run_all_examples.py").read_text(encoding="utf-8")
    assert "start_fastapi_server.py" in runner
    assert "start_mcp_server.py" not in runner


def test_rest_entry_point_factory_is_importable_and_lazy():
    from fastapi import FastAPI

    from pymdp_mcp.server import app as rest_module

    assert not hasattr(rest_module, "app")
    assert callable(rest_module.create_app)
    assert "interface" in inspect.signature(rest_module.create_app).parameters
    assert rest_module.create_app.__module__ == "pymdp_mcp.server.app"
    assert FastAPI is not None


def test_mcp_entry_point_and_rest_launcher_help():
    from pymdp_mcp.server.fastmcp import DEFAULT_HOST, DEFAULT_PORT, DEFAULT_TRANSPORT

    assert (DEFAULT_HOST, DEFAULT_PORT, DEFAULT_TRANSPORT) == ("127.0.0.1", 8050, "sse")
    mcp_help = _run_help("src/main.py")
    assert mcp_help.returncode == 0, mcp_help.stderr
    assert (
        "--transport" in mcp_help.stdout
        and "stdio" in mcp_help.stdout
        and "sse" in mcp_help.stdout
    )
    rest_help = _run_help("scripts/start_fastapi_server.py")
    assert rest_help.returncode == 0, rest_help.stderr
    assert "--host" in rest_help.stdout and "--port" in rest_help.stdout


def test_packaging_metadata_contains_only_the_current_package():
    project = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    assert project["tool"]["hatch"]["build"]["targets"]["wheel"]["packages"] == [
        "src/pymdp_mcp"
    ]
    assert not (ROOT / "src/mcp").exists()
    setup_docs = (ROOT / "docs/guides/setup.md").read_text(encoding="utf-8")
    assert "### Migration from retired entry points" in setup_docs
    assert "scripts/start_fastapi_server.py" in setup_docs
    assert "scripts/start_mcp_server.py" in setup_docs
    assert "pymdp_mcp.server.app:create_app --factory" in setup_docs
