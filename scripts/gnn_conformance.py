#!/usr/bin/env python3
"""Pinned GNN conformance check — the shared reader, run in the pinned parser.

This script is the launch shim for the `gnn conformance (pinned)` CI job:
`.github/workflows/ci.yml` runs `./run.sh gnn`, which runs this file. Nothing
about the check lives in YAML.

What it does, in order:

1. Read the revision `.github/gnn-pin.json` records, because the pinned parser
   has to be materialized before the reader that validates the pin can run.
   Only that one key is read here: every other pin question (schema, declared
   repository, tag, commit shape, specification list, pointer) belongs to
   `gnn.importers`, which is what step 3 runs.
2. Install that revision into an isolated `.gnn-venv/` (never the project
   environment, so `uv run --frozen` cannot prune it) and reuse it only when the
   installed distribution's recorded git commit equals the revision from step 1,
   so a same-version pin change cannot silently reuse older code.
3. Verify the published standalone bootstrap and full source manifest against
   the reviewed GNN release digests. Run the shared reader and the model type
   checker inside one guarded installed-parser process. The reader owns the
   pin, pointer and syntax checks, including the pinned package's Git origin
   and inventory.
4. Type-check the same specifications. The verdict accepts only the boolean
   `True` and requires at least one specification.

Exit status: 0 when the reader and the type check both agree; 1 otherwise, with
the reason on stderr and a JSON verdict on stdout.
"""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path
from types import ModuleType
from urllib.request import urlopen

REPO_ROOT = Path(__file__).resolve().parent.parent
PIN_PATH = Path(".github/gnn-pin.json")
PARSER_ENV = ".gnn-venv"
PARSER_DEPS = ("defusedxml", "psutil", "pyyaml")

#: The conformance job this repository's pointer must name, from
#: `.github/workflows/ci.yml` and the estate registry.
WORKFLOW = ".github/workflows/ci.yml"
JOB_KEY = "gnn-conformance"

READER_OPTIONS = {
    "require_pointer": True,
    "pointer_workflow": WORKFLOW,
    "pointer_job": JOB_KEY,
}
RELEASE_TAG = "v6.0.0"
RELEASE_REVISION = "fe5f9cc0d717e71e3855e0029843da4cc98ef3d4"
_RAW = "https://raw.githubusercontent.com/ActiveInferenceInstitute/Generalized_Notation_Notation"
BOOTSTRAP_URL = f"{_RAW}/e9fc507386259a6d04f45ae0e1e5991d0b0cec28/gnn_bootstrap.py"
# GNN's history was rewritten on 24 December 2026. This manifest lists the
# released file digests and names the commit that the tag has now.
MANIFEST_URL = (
    f"{_RAW}/56024aa2ba7a07864eb9c985df2d23dc1914392d"
    "/interop/v6.0.0-fe5f9cc0-source-manifest.json"
)
BOOTSTRAP_SHA256 = "e04e9114c860a622f26ee8d323ac44b77c6484f5a29bdc7654fb298a9b58c3b2"
MANIFEST_SHA256 = "1b11d90e06f1580e8a99b276fd5861ddb5b3c73d80bdd4352d2f3543ec5335b7"


def log(message: str) -> None:
    print(message, file=sys.stderr)


class ConformanceError(SystemExit):
    """A conformance failure: message on stderr, exit status 1."""

    def __init__(self, message: str) -> None:
        log(f"gnn-conformance: {message}")
        super().__init__(1)


def run(args: list[str], *, cwd: Path) -> None:
    subprocess.run(
        args,
        check=True,
        text=True,
        cwd=cwd,
        stdout=subprocess.DEVNULL,
    )


def pinned_revision(repo_root: Path) -> str:
    """The upstream revision recorded in `.github/gnn-pin.json`.

    This is the environment's input, not a second reader: the installed parser
    cannot validate a pin before it exists, so one key is taken from the file
    and the reader judges everything else about it afterwards.
    """
    pin_file = repo_root / PIN_PATH
    try:
        payload = json.loads(pin_file.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError) as exc:
        raise ConformanceError(f"cannot read {PIN_PATH}: {exc}") from exc
    except json.JSONDecodeError as exc:
        raise ConformanceError(f"{PIN_PATH} is not valid JSON: {exc}") from exc
    if not isinstance(payload, dict):
        raise ConformanceError(f"{PIN_PATH} must be a JSON object")

    revision = payload.get("commit") or payload.get("revision")
    if not isinstance(revision, str) or not revision.strip():
        raise ConformanceError(f"{PIN_PATH} records no commit/revision")
    return revision.strip()


def parser_spec(revision: str) -> str:
    return (
        "generalized-notation-notation @ "
        "git+https://github.com/ActiveInferenceInstitute/"
        f"Generalized_Notation_Notation.git@{revision}"
    )


def venv_python(repo_root: Path) -> Path:
    return repo_root / PARSER_ENV / "bin" / "python"


# Reads the installed parser's version and the git commit recorded by the
# installer, so reuse can be bound to the pin revision and not just the version.
PARSER_PROBE = """
import json
from importlib import metadata

try:
    dist = metadata.distribution("generalized-notation-notation")
except metadata.PackageNotFoundError:
    raise SystemExit(1)
raw = dist.read_text("direct_url.json")
info = json.loads(raw) if raw else {}
print(
    json.dumps(
        {
            "version": dist.version,
            "commit": (info.get("vcs_info") or {}).get("commit_id"),
        }
    )
)
"""


def installed_record(python: Path) -> dict | None:
    """The installed parser's `{version, commit}`, or `None` if absent."""
    probe = subprocess.run(
        [str(python), "-I", "-c", PARSER_PROBE],
        capture_output=True,
        text=True,
        check=False,
    )
    if probe.returncode != 0:
        return None
    try:
        return json.loads(probe.stdout)
    except json.JSONDecodeError:
        return None


def reuse_ok(record: dict | None, revision: str) -> bool:
    """Reuse the parser env only for this exact revision."""
    if not record:
        return False
    return record.get("commit") == revision


def ensure_parser(repo_root: Path, revision: str) -> Path:
    """Create/reuse the isolated parser environment and pin its parser."""
    python = venv_python(repo_root)

    if not python.exists():
        log(f"creating {PARSER_ENV} (python 3.12)")
        try:
            run(
                ["uv", "venv", "--python", "3.12", str(repo_root / PARSER_ENV)],
                cwd=repo_root,
            )
        except FileNotFoundError:
            raise ConformanceError("uv is not on PATH; install uv first") from None
        except subprocess.CalledProcessError as exc:
            raise ConformanceError(
                f"creating {PARSER_ENV} failed (exit {exc.returncode})"
            ) from exc

    record = installed_record(python)
    if reuse_ok(record, revision):
        log(
            f"reusing {PARSER_ENV}: gnn {record['version']} "
            f"at {record['commit']} matches the pin"
        )
        return python

    if record:
        log(
            f"reinstalling: {PARSER_ENV} holds gnn {record.get('version')} at "
            f"{record.get('commit')} but the pin is {revision}"
        )

    log(f"installing the pinned parser at {revision}")
    try:
        run(
            [
                "uv",
                "pip",
                "install",
                "--python",
                str(python),
                *PARSER_DEPS,
            ],
            cwd=repo_root,
        )
        run(
            [
                "uv",
                "pip",
                "install",
                "--python",
                str(python),
                "--no-deps",
                parser_spec(revision),
            ],
            cwd=repo_root,
        )
    except FileNotFoundError:
        raise ConformanceError("uv is not on PATH; install uv first") from None
    except subprocess.CalledProcessError as exc:
        raise ConformanceError(
            f"installing the pinned parser at {revision} failed "
            f"(exit {exc.returncode}); the check needs network access to that "
            "GitHub revision"
        ) from exc

    installed = installed_record(python)
    if not reuse_ok(installed, revision):
        raise ConformanceError(
            f"installed parser does not match the pin: got {installed!r}, "
            f"expected {revision}"
        )
    return python


def release_asset(directory: Path, url: str, override: str) -> Path:
    """Use the published asset or an operator-supplied file with the same bytes."""
    if supplied := os.environ.get(override):
        return Path(supplied).resolve()

    name = url.rsplit("/", 1)[-1]
    path = directory / name
    try:
        with urlopen(url, timeout=30) as response:
            path.write_bytes(response.read(1024 * 1024))
    except OSError as exc:
        raise ConformanceError(f"cannot obtain the released {name}: {exc}") from exc
    return path


def checked_bytes(path: Path, expected: str) -> bytes:
    try:
        payload = path.read_bytes()
    except OSError as exc:
        raise ConformanceError(f"cannot read {path}: {exc}") from exc
    if hashlib.sha256(payload).hexdigest() != expected:
        raise ConformanceError(f"{path.name} SHA-256 does not match the reviewed release")
    return payload

def typecheck_verdict(result: object) -> None:
    """Raise unless the checker returned its documented clean success.

    The clean contract is the boolean `True`. Equality-based checks are wrong
    here: `False == 0` and `1 == True`, so a membership test such as
    `result in (True, 0)` accepts a failure and a warning sentinel. `False`,
    `2` (warning sentinel), `1`, `0` and any non-boolean are failures.
    """
    if result is True:
        return
    raise ConformanceError(
        "GNN type checker did not return a clean result "
        f"(validate_gnn_files returned {result!r}, type "
        f"{type(result).__name__}); clean success is the boolean True"
    )


def require_specs(specs: list[Path]) -> None:
    """Raise unless there is at least one specification to type-check.

    `validate_gnn_files` reports an empty directory as its `2` warning sentinel
    ("nothing to do"), so skipping the call on an empty corpus would print
    `"result": "verified"` without validating anything. A conformance pass has
    to name the models it checked, so zero specifications is a failure here.
    """
    if specs:
        return
    raise ConformanceError(
        "no GNN specifications were discovered (*.gnn.md), so nothing was "
        "type-checked; the checker reports an empty corpus as its 2 sentinel, "
        "not as clean success"
    )


def qualify(repo_root: Path, bootstrap_path: Path, manifest_path: Path) -> dict:
    """Guard the shared reader and type checker with the exact installed source."""
    bootstrap_bytes = checked_bytes(bootstrap_path, BOOTSTRAP_SHA256)
    manifest_bytes = checked_bytes(manifest_path, MANIFEST_SHA256)
    bootstrap = ModuleType("_pymcp_gnn_bootstrap")
    bootstrap.__file__ = str(bootstrap_path)
    sys.modules[bootstrap.__name__] = bootstrap
    exec(compile(bootstrap_bytes, str(bootstrap_path), "exec"), bootstrap.__dict__)
    try:
        pin = bootstrap.read_pin(repo_root / PIN_PATH)
        with bootstrap.qualified_source(
            pin, manifest=manifest_bytes, manifest_sha256=MANIFEST_SHA256
        ) as custody:
            report = bootstrap.check_importer(
                repo_root,
                pin_path=PIN_PATH,
                expected_tag=RELEASE_TAG,
                expected_commit=RELEASE_REVISION,
                **READER_OPTIONS,
            )
            if not report["ok"]:
                for finding in report["findings"]:
                    log(finding["message"])
                raise ConformanceError("the shared reader rejected this checkout")

            from gnn import __version__
            from gnn.type_checker import GNNTypeChecker

            files = report["specs"]["files"]
            specs = [repo_root / filename for filename in files]
            require_specs(specs)
            with tempfile.TemporaryDirectory(prefix="gnn-conformance-") as output:
                output_dir = Path(output)
                model_dir = output_dir / "models"
                model_dir.mkdir()
                for index, spec in enumerate(specs):
                    shutil.copy2(spec, model_dir / f"{index:03d}_{spec.name}")
                typecheck_verdict(
                    GNNTypeChecker().validate_gnn_files(
                        model_dir, output_dir, file_workers=1
                    )
                )
        if not custody["imports_verified"]:
            raise ConformanceError("the loaded GNN source did not pass verification")
        log(f"qualified {custody['file_count']} GNN release files before parser execution")
        return {
            "gnn-version": __version__,
            "models": len(specs),
            "files": files,
            "pin-revision": pin.commit,
            "result": "verified",
        }
    except (bootstrap.SourceQualificationError, bootstrap.PinError) as exc:
        raise ConformanceError(f"the pinned GNN source was rejected: {exc}") from exc
    finally:
        del sys.modules[bootstrap.__name__]


def main(argv: list[str]) -> int:
    if argv[:1] == ["--verify-installed"]:
        report = qualify(REPO_ROOT, Path(argv[1]), Path(argv[2]))
        print(json.dumps(report, sort_keys=True))
        return 0

    revision = pinned_revision(REPO_ROOT)
    if revision != RELEASE_REVISION:
        raise ConformanceError(f"the reviewed {RELEASE_TAG} release requires {RELEASE_REVISION}")
    python = ensure_parser(REPO_ROOT, revision)
    with tempfile.TemporaryDirectory(prefix="pymcp-gnn-release-") as temporary:
        directory = Path(temporary)
        bootstrap = release_asset(directory, BOOTSTRAP_URL, "PYMCP_GNN_BOOTSTRAP")
        manifest = release_asset(directory, MANIFEST_URL, "PYMCP_GNN_MANIFEST")
        return subprocess.run(
            [
                str(python),
                "-I",
                "-B",
                str(Path(__file__).resolve()),
                "--verify-installed",
                str(bootstrap),
                str(manifest),
            ],
            cwd=REPO_ROOT,
            check=False,
        ).returncode


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
