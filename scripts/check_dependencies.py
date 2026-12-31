#!/usr/bin/env python3
"""Dependency policy and pytest warning-filter check.

Policy:
- Every runtime dependency declares a lower bound.
- `uv.lock` agrees with `pyproject.toml`'s runtime and dev dependency
  declarations and resolves every runtime dependency at or above its floor; a
  `~=` declaration also bounds the locked version to its release series.
- Pytest warning filters never ignore warnings globally; ignored deprecations
  are scoped to named third-party modules and first-party warnings fail.

Run through the gate: `./run.sh docs`.
"""

from __future__ import annotations

import re
import sys
import tomllib
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
PYPROJECT = REPO_ROOT / "pyproject.toml"
LOCK = REPO_ROOT / "uv.lock"
REQUIREMENT = re.compile(
    r"^([A-Za-z0-9_.-]+)\s*(?:(>=|==|~=)\s*([0-9][A-Za-z0-9.*-]*))?$"
)
VERSION = re.compile(r"^([0-9]+(?:\.[0-9]+)*)")


def normalize(name: str) -> str:
    return re.sub(r"[-_.]+", "-", name).lower()


def version_tuple(value: str) -> tuple[int, ...]:
    match = VERSION.match(value)
    if not match:
        return ()
    return tuple(int(part) for part in match.group(1).split("."))


def compare(left: tuple[int, ...], right: tuple[int, ...]) -> int:
    width = max(len(left), len(right))
    padded_left = left + (0,) * (width - len(left))
    padded_right = right + (0,) * (width - len(right))
    return (padded_left > padded_right) - (padded_left < padded_right)


def compatible_release(locked: tuple[int, ...], floor: tuple[int, ...]) -> bool:
    """Whether ``locked`` stays in the release series that ``~=floor`` allows.

    ``~=X.Y`` means ``>=X.Y, ==X.*`` and ``~=X.Y.Z`` means ``>=X.Y.Z, ==X.Y.*``:
    every segment but the last is pinned.
    """
    prefix = floor[:-1]
    padded = locked + (0,) * (len(prefix) - len(locked))
    return padded[: len(prefix)] == prefix


def parse_requirements(
    items: list[str], *, require_floor: bool = True
) -> tuple[dict[str, str], list[str]]:
    parsed: dict[str, str] = {}
    problems: list[str] = []
    for item in items:
        match = REQUIREMENT.match(item.strip())
        if not match or (require_floor and not match.group(2)):
            problems.append(
                f"pyproject.toml: dependency {item!r} must declare a lower bound (>=, ~= or ==)"
            )
            continue
        name, operator, floor = match.groups()
        parsed[normalize(name)] = f"{operator}{floor}" if operator else ""
    return parsed, problems


def filter_module(entry: str) -> str:
    parts = entry.split(":")
    return parts[3] if len(parts) > 3 else ""


def main() -> int:
    problems: list[str] = []
    data = tomllib.loads(PYPROJECT.read_text(encoding="utf-8"))
    project = data["project"]
    declared, parse_problems = parse_requirements(project.get("dependencies", []))
    problems.extend(parse_problems)

    dev_group = data.get("dependency-groups", {}).get("dev", [])
    dev_declared, dev_problems = parse_requirements(dev_group, require_floor=False)
    problems.extend(dev_problems)
    for expected in ("pytest", "ruff"):
        if expected not in dev_declared:
            problems.append(f"pyproject.toml: dev dependency {expected} is missing")

    lock = tomllib.loads(LOCK.read_text(encoding="utf-8"))
    packages = {normalize(p["name"]): p for p in lock.get("package", [])}
    project_lock = packages.get(normalize(project["name"]))
    if project_lock is None:
        problems.append(f"uv.lock: missing project package {project['name']}")
    else:
        metadata = project_lock.get("metadata", {})
        locked_runtime = {
            normalize(row["name"]): row.get("specifier", "")
            for row in metadata.get("requires-dist", [])
        }
        if locked_runtime != declared:
            problems.append(
                "uv.lock: runtime dependencies disagree with pyproject.toml; re-resolve the lock"
            )
        locked_dev = {
            normalize(row["name"]): row.get("specifier", "")
            for row in metadata.get("requires-dev", {}).get("dev", [])
        }
        expected_dev = {name: "" for name in dev_declared}
        if locked_dev != expected_dev:
            problems.append(
                "uv.lock: dev dependencies disagree with pyproject.toml; re-resolve the lock"
            )

    for name, specifier in sorted(declared.items()):
        package = packages.get(name)
        if package is None:
            problems.append(f"uv.lock: runtime dependency {name} is not resolved")
            continue
        if specifier.startswith(">="):
            if compare(version_tuple(package["version"]), version_tuple(specifier[2:])) < 0:
                problems.append(
                    f"uv.lock: {name} {package['version']} is below the declared floor {specifier}"
                )
        elif specifier.startswith("=="):
            if package["version"] != specifier[2:]:
                problems.append(
                    f"uv.lock: {name} {package['version']} does not match {specifier}"
                )
        elif specifier.startswith("~="):
            floor = version_tuple(specifier[2:])
            locked = version_tuple(package["version"])
            if len(floor) < 2:
                problems.append(
                    f"pyproject.toml: {name}{specifier} needs at least two release "
                    "segments for a compatible-release bound"
                )
            elif compare(locked, floor) < 0:
                problems.append(
                    f"uv.lock: {name} {package['version']} is below the declared floor {specifier}"
                )
            elif not compatible_release(locked, floor):
                problems.append(
                    f"uv.lock: {name} {package['version']} is outside the compatible "
                    f"release series of {specifier}"
                )

    filters = data.get("tool", {}).get("pytest", {}).get("ini_options", {}).get("filterwarnings", [])
    first_party_errors = 0
    for entry in filters:
        fields = entry.split(":")
        action = fields[0].strip()
        if action == "ignore" and not filter_module(entry).strip():
            problems.append(
                f"pyproject.toml: global warning ignore {entry!r} must name a module scope"
            )
        if action == "error" and "pymdp_mcp" in filter_module(entry):
            first_party_errors += 1
    if first_party_errors == 0:
        problems.append(
            "pyproject.toml: filterwarnings must make first-party pymdp_mcp warnings errors"
        )

    if problems:
        print(f"dependency policy check failed ({len(problems)} problem(s)):", file=sys.stderr)
        for problem in problems:
            print(f"  {problem}", file=sys.stderr)
        return 1
    print(
        f"dependency policy check passed: {len(declared)} runtime dependencies floored and "
        f"locked, warning filters scoped, {first_party_errors} first-party error rule(s)"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
