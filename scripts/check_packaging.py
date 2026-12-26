#!/usr/bin/env python3
"""Release, package-name and license metadata contract check.

The manifest version must match the release state recorded in `CHANGELOG.md`
(an unreleased entry requires a pre-release version), the package version
literal, and the README. The wheel may ship only `pymdp_mcp` with no `mcp`
imports, the README must retain both documented import histories (`v1.0.3`
uses `mcp.utils`, `main` uses `pymdp_mcp.utils`), and the SPDX MIT license
metadata must match `LICENSE`.

Run through the gate: `./run.sh docs`.
"""

from __future__ import annotations

import ast
import re
import sys
import tomllib
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
PYPROJECT = REPO_ROOT / "pyproject.toml"
README = REPO_ROOT / "README.md"
CHANGELOG = REPO_ROOT / "CHANGELOG.md"
LICENSE = REPO_ROOT / "LICENSE"
DOCKERFILE = REPO_ROOT / "Dockerfile"
RUN_SH = REPO_ROOT / "run.sh"
CI_WORKFLOW = REPO_ROOT / ".github" / "workflows" / "ci.yml"
SRC = REPO_ROOT / "src"
PACKAGE = SRC / "pymdp_mcp"
INIT = PACKAGE / "__init__.py"

HEADING = re.compile(r"^## \[([^\]\n]+)\] - (.+?)[ \t]*$", re.MULTILINE)
DEV_VERSION = re.compile(r"(?:dev|a|b|rc)\d+$")
HATCHLING = re.compile(r"^hatchling(?:>=([0-9]+(?:\.[0-9]+)*))?$")
UV_GATE = re.compile(r'^UV_GATE_VERSION="([^"]+)"', re.MULTILINE)
CI_UV = re.compile(r'^\s*uv-version:\s*"([^"]+)"', re.MULTILINE)
DOCKER_UV = re.compile(r"\buv==([^\s]+)")
DOCKER_LICENSE = re.compile(r"^COPY\s+.*\bLICENSE\b", re.MULTILINE)


def version_tuple(value: str) -> tuple[int, ...]:
    match = re.match(r"([0-9]+(?:\.[0-9]+)*)", value)
    if not match:
        return ()
    return tuple(int(part) for part in match.group(1).split("."))


def module_version() -> str | None:
    tree = ast.parse(INIT.read_text(encoding="utf-8"), filename=str(INIT))
    for node in tree.body:
        if not isinstance(node, ast.Assign):
            continue
        if not any(isinstance(t, ast.Name) and t.id == "__version__" for t in node.targets):
            continue
        if isinstance(node.value, ast.Constant) and isinstance(node.value.value, str):
            return node.value.value
    return None


def satisfies(version: str, spec: str) -> bool:
    spec = spec.strip()
    if spec.startswith(">="):
        return version_tuple(version) >= version_tuple(spec[2:])
    if spec.startswith("=="):
        return version_tuple(version) == version_tuple(spec[2:])
    return version_tuple(version) == version_tuple(spec)


def mcp_imports() -> list[str]:
    offenders = []
    for path in sorted(PACKAGE.rglob("*.py")):
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        for node in ast.walk(tree):
            modules = []
            if isinstance(node, ast.Import):
                modules = [alias.name for alias in node.names]
            elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
                modules = [node.module]
            for module in modules:
                if module == "mcp" or module.startswith("mcp."):
                    offenders.append(f"{path.relative_to(REPO_ROOT)}:{node.lineno}")
    return offenders


def main() -> int:
    problems: list[str] = []
    data = tomllib.loads(PYPROJECT.read_text(encoding="utf-8"))
    project = data["project"]
    version = project.get("version", "")

    if project.get("name") != "pymdp-mcp":
        problems.append("pyproject.toml: project.name must be pymdp-mcp")

    # License metadata (PEP 639) matches the shipped LICENSE file.
    if isinstance(project.get("license"), dict):
        license_text = project["license"].get("text")
    else:
        license_text = project.get("license")
    if license_text != "MIT":
        problems.append("pyproject.toml: project.license must be the SPDX string MIT")
    if "LICENSE" not in project.get("license-files", []):
        problems.append("pyproject.toml: project.license-files must include LICENSE")
    if "License :: OSI Approved :: MIT License" not in project.get("classifiers", []):
        problems.append("pyproject.toml: MIT classifier is missing")
    if not LICENSE.is_file() or "MIT License" not in LICENSE.read_text(encoding="utf-8"):
        problems.append("LICENSE: MIT license text is missing")
    dockerfile = DOCKERFILE.read_text(encoding="utf-8") if DOCKERFILE.is_file() else ""
    if not DOCKER_LICENSE.search(dockerfile):
        problems.append("Dockerfile: must copy LICENSE for PEP 639 license metadata")

    # One uv release is enforced by the gate, CI and the image; the manifest
    # declares the wider compatibility floor.
    gate_match = UV_GATE.search(RUN_SH.read_text(encoding="utf-8"))
    if not gate_match:
        problems.append("run.sh: UV_GATE_VERSION pin is missing")
    else:
        gate_version = gate_match.group(1)
        ci_versions = CI_UV.findall(CI_WORKFLOW.read_text(encoding="utf-8"))
        if not ci_versions:
            problems.append("ci.yml: setup-python-uv must pass an explicit uv-version")
        for ci_version in ci_versions:
            if ci_version != gate_version:
                problems.append(
                    f"ci.yml: uv-version {ci_version!r} does not match run.sh {gate_version!r}"
                )
        docker_versions = DOCKER_UV.findall(dockerfile)
        if not docker_versions:
            problems.append("Dockerfile: uv version pin is missing")
        for docker_version in docker_versions:
            if docker_version != gate_version:
                problems.append(
                    f"Dockerfile: uv {docker_version!r} does not match run.sh {gate_version!r}"
                )
        required = data.get("tool", {}).get("uv", {}).get("required-version")
        if not isinstance(required, str) or not required.strip():
            problems.append("pyproject.toml: [tool.uv] required-version floor is missing")
        elif not satisfies(gate_version, required):
            problems.append(
                f"pyproject.toml: gate uv {gate_version!r} does not satisfy required-version {required!r}"
            )

    requires = data.get("build-system", {}).get("requires", [])
    hatchling = next((item for item in requires if item.startswith("hatchling")), None)
    match = HATCHLING.match(hatchling) if hatchling else None
    if not match:
        problems.append("pyproject.toml: build-system requires hatchling")
    elif not match.group(1) or version_tuple(match.group(1)) < (1, 27):
        problems.append("pyproject.toml: hatchling>=1.27 is required for PEP 639 license metadata")

    # Version matches the package literal, README and changelog release state.
    declared = module_version()
    if declared != version:
        problems.append(
            f"src/pymdp_mcp/__init__.py: __version__={declared!r} does not match {version!r}"
        )
    is_dev = bool(DEV_VERSION.search(version))
    changelog = CHANGELOG.read_text(encoding="utf-8")
    headings = {
        name: status
        for name, status in HEADING.findall(changelog)
    }
    base = re.sub(r"(?:\.dev\d+|a\d+|b\d+|rc\d+)$", "", version)
    status = headings.get(base)
    if status is None:
        problems.append(f"CHANGELOG.md: no heading for [{base}]")
    elif status.lower() == "unreleased":
        if not is_dev:
            problems.append(
                f"pyproject.toml: unreleased {base} must use a pre-release version, got {version!r}"
            )
    elif is_dev:
        problems.append(
            f"pyproject.toml: released {base} must not use a pre-release version, got {version!r}"
        )

    readme = README.read_text(encoding="utf-8")
    if version not in readme:
        problems.append(f"README.md: does not document version {version}")
    if is_dev and "unreleased" not in readme.lower():
        problems.append("README.md: development version must be marked unreleased")
    for required, description in [
        (
            "from mcp.utils import PyMDPInterface",
            "v1.0.3 tagged-release import history",
        ),
        (
            "from pymdp_mcp.utils import PyMDPInterface",
            "main development import history",
        ),
        ("v1.0.3", "latest release tag reference"),
    ]:
        if required not in readme:
            problems.append(f"README.md: missing {description} ({required})")

    # Renamed package gate: the wheel ships only pymdp_mcp and imports no mcp.
    wheel = data.get("tool", {}).get("hatch", {}).get("build", {}).get("targets", {}).get("wheel", {})
    if wheel.get("packages") != ["src/pymdp_mcp"]:
        problems.append("pyproject.toml: wheel target must ship only src/pymdp_mcp")
    if (SRC / "mcp").exists():
        problems.append("src/mcp: top-level mcp package would shadow the official SDK")
    if not INIT.is_file():
        problems.append("src/pymdp_mcp/__init__.py: package is missing")
    else:
        for offender in mcp_imports():
            problems.append(f"{offender}: shipped code must import pymdp_mcp, not mcp")

    if problems:
        print(f"packaging check failed ({len(problems)} problem(s)):", file=sys.stderr)
        for problem in problems:
            print(f"  {problem}", file=sys.stderr)
        return 1
    print(
        f"packaging check passed: version {version}, MIT license metadata, "
        "pymdp_mcp-only wheel, synchronized uv pin and both documented import histories"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
