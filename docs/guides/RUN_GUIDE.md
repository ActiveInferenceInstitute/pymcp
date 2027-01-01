# Run guide — the gate

One entry point, one command per arm: `./run.sh <arm>`. Every arm is a single
command, and that exact command is what `.github/workflows/ci.yml` runs. No gate
command is spelled out a second time in YAML, in this page, or in a script.
The import rename on `main` (`mcp` → `pymdp_mcp`) leaves the arms unchanged.
The gate scripts and tests import `pymdp_mcp`.

## Arms

| Arm | Command | What it runs |
| --- | --- | --- |
| `setup` | `./run.sh setup` | `uv sync --frozen --python 3.12` — install the committed lock into `.venv` |
| `lint` | `./run.sh lint` | `uv run --frozen ruff check --no-fix` |
| `test` *(default)* | `./run.sh test` | `uv run --frozen python -m pytest tests/ -q -m "not slow"` |
| `test-full` | `./run.sh test-full` | `uv run --frozen python -m pytest tests/ -q` |
| `links` | `./run.sh links` | `scripts/check_docs.py` — Markdown relative links + `docs/` index coverage |
| `docs` | `./run.sh docs` | `links`, `scripts/check_packaging.py` + `scripts/check_dependencies.py` (release/package, license, dependency and warning-filter policy), then `scripts/gate_facts.py --check` (generated facts are current) |
| `gnn` | `./run.sh gnn` | `scripts/gnn_conformance.py` — the shared `gnn.importers` reader in the pinned parser environment, then a type check |
| `all` | `./run.sh all` | `lint`, `test-full`, `docs`, `gnn` |

Run `./run.sh --help` for the same list from the script itself.

There is **no `types` arm**: the repository declares no type checker (no mypy,
pyright or pytype dependency, and no configuration or CI step for one). Adding
one is a code change, not a gate wiring change.

## Packaging, dependency and release policy

The `docs` arm runs `scripts/check_packaging.py` and
`scripts/check_dependencies.py` before `scripts/gate_facts.py --check`:

- While `CHANGELOG.md` marks `2.0.0` as unreleased, the manifest, lockfile and
  package literal must stay on a PEP 440 pre-release (`2.0.0.dev0`), the wheel
  target must ship only `src/pymdp_mcp` with no `mcp` imports, and the README
  must keep both documented import histories (`v1.0.3` uses `mcp.utils`,
  `main` uses `pymdp_mcp.utils`).
- Every runtime dependency declares a lower bound and matches the frozen
  `uv.lock`; dev dependencies match too. Pytest warning filters must not be
  global ignores, and first-party `pymdp_mcp` warnings must be errors.
- The manifest declares the SPDX `MIT` license and `LICENSE` (PEP 639, hatchling
  `>=1.27`), and the Dockerfile copies `LICENSE` into the build context.
- One uv release (`0.13.6`) is enforced by `run.sh`, passed explicitly as
  `uv-version` to both CI setup steps, pinned in the Dockerfile, and must
  satisfy `[tool.uv] required-version` (the wider install compatibility floor).
  With dependency provisioning authorized, build a wheel
  (`uv build --wheel`) and confirm its `.dist-info/METADATA` carries
  `License-Expression: MIT` / `License-File: LICENSE` and that only
  `pymdp_mcp/` is shipped (`python -m zipfile -l dist/*.whl`). The offline
  check gates the manifest fields; the wheel build/runtime import verification
  remains a separate authorized artifact check.

`ruff` is configured with `[tool.ruff] fix = true`, so plain `ruff check`
rewrites the tree. The `lint` arm passes `--no-fix`; a gate must not edit the
files it is judging.

## The fast arm

`test` is the loop arm, not a different suite: `pyproject.toml` declares one
marker, `slow`, which no test currently carries, so `test` and `test-full`
select the same suite. The collected and slow-marked counts are generated into
[`_generated/gate-facts.md`](../_generated/gate-facts.md). CI runs `test-full`.

Generated counts and per-arm wall times live in
[`_generated/gate-facts.md`](../_generated/gate-facts.md), produced by
`scripts/gate_facts.py --record` — see
[`_generated/README.md`](../_generated/README.md).

## What CI runs

`.github/workflows/ci.yml` has two jobs and no inline gate commands:

| Job key | Display name | Steps |
| --- | --- | --- |
| `tests` | `test suite (python 3.12, frozen lock)` | `setup-python-uv` → `./run.sh setup` → `./run.sh lint` → `./run.sh docs` → `./run.sh test-full` |
| `gnn-conformance` | `gnn conformance (pinned)` | `setup-python-uv` → `./run.sh gnn` |

Both jobs install the toolchain with the shared org composite action
`ActiveInferenceInstitute/.github/.github/actions/setup-python-uv@7159e67315330aac8e414aebae0ad1e999a41448`
(`python-version: "3.12"`, `uv-version: "0.13.6"`; it installs a pinned uv plus
the interpreter and leaves the job name untouched). The `tests` job syncs the frozen lock exactly
once and runs lint, docs and the full suite in that one environment. The
`gnn-conformance` job installs no project dependency: `./run.sh gnn` builds its
own `.gnn-venv/` (gitignored) for the parser.

When enabled, the workflow is an advisory, non-required hosted check. It
appears on pull requests and `workflow_dispatch`, and complements the local
gate receipt rather than replacing it.

### Local gate receipts while hosted CI is unavailable

While this repository's CI workflow is disabled, follow these steps.

1. Run `./run.sh all` locally on the exact commit proposed for merge.
2. Fill in the **Local gate receipt** section of
   [`.github/pull_request_template.md`](../../.github/pull_request_template.md)
   in the PR body: commit SHA, host/date, and the pass/fail result for `lint`,
   `test-full`, `docs` and `gnn`, with the output excerpt.
3. A PR without a complete passing receipt is not merge-ready, even when the
   workflow file itself is valid.
4. When the workflow is re-enabled, keep it advisory: do not add `tests` or
   `gnn-conformance` to branch protection or required status checks. The owner
   action is `gh workflow enable ci.yml --repo ActiveInferenceInstitute/pymcp`;
   record the enablement and the first hosted runs in the PR or release note.
   The local receipt remains documented evidence in the PR body.

## The GNN arm

`./run.sh gnn` runs `scripts/gnn_conformance.py`. The canonical pin file
`.github/gnn-pin.json` — schema `gnn-importer-pin/v1`, repository
`ActiveInferenceInstitute/Generalized_Notation_Notation`, tag `v6.0.0`,
revision `fe5f9cc0d717e71e3855e0029843da4cc98ef3d4` (recorded 2026-12-03) —
supplies the commit the script installs into `.gnn-venv/`. That single key is
the environment bootstrap: every other question about the pin belongs to the
shared reader, which cannot run until the pinned revision exists.

Reuse of `.gnn-venv/` is bound to the **revision**, not just the version: the
installed parser's `direct_url.json` commit must equal the pin revision, so a
same-version pin change reinstalls instead of silently testing older code.

The producer's standalone bootstrap verifies the installed package's Git
origin and complete source inventory before it imports GNN. Both released
files must match the digests in the conformance script. The process then
runs the shared reader and type checker under that source verification
scope.

The reader owns pin discovery and shape, the repository, tag and revision
checks, the [`.github/GNN.md`](../../.github/GNN.md) pointer and syntax
validation of the declared specifications. The
[GNN–FEP shared-reader contract](https://github.com/ActiveInferenceInstitute/Generalized_Notation_Notation/blob/main/docs/workflows/gnn-fep.md)
describes the shared interface.

The reader validates syntax, not model semantics, so the arm then type-checks
the specifications named in the reader report with
the pinned `GNNTypeChecker` — currently `models/gridworld_3x3.gnn.md`. The type
check accepts one value, the boolean `True`. Equality tests are unsound here —
`not 2` is `False` and `False == 0` — so the verdict is an identity check, and
the warning sentinel `2`, `False`, `1` and `0` all fail the arm. An empty
corpus fails too: `validate_gnn_files` reports "no GNN files found" as that
same `2` sentinel, so the arm refuses to verify a checkout with no
specification to check. Regression tests for those cases live in
`tests/test_gnn_conformance.py`.

The first run installs the pinned revision over the network. To prepare for
offline checks, download the [bootstrap](https://raw.githubusercontent.com/ActiveInferenceInstitute/Generalized_Notation_Notation/e9fc507386259a6d04f45ae0e1e5991d0b0cec28/gnn_bootstrap.py)
and [v6.0.0 source manifest](https://raw.githubusercontent.com/ActiveInferenceInstitute/Generalized_Notation_Notation/56024aa2ba7a07864eb9c985df2d23dc1914392d/interop/v6.0.0-fe5f9cc0-source-manifest.json)
from the immutable producer resource commit used by the conformance script.
Save them under their original filenames and verify both files from the
download directory.

```bash
sha256sum --check <<'SHA256SUMS'
e04e9114c860a622f26ee8d323ac44b77c6484f5a29bdc7654fb298a9b58c3b2  gnn_bootstrap.py
1b11d90e06f1580e8a99b276fd5861ddb5b3c73d80bdd4352d2f3543ec5335b7  v6.0.0-source-manifest.json
SHA256SUMS
```

From the repository root, point `PYMCP_GNN_BOOTSTRAP` and
`PYMCP_GNN_MANIFEST` at those two verified local files and run `./run.sh gnn`
with the prepared `.gnn-venv/`. Both files are checked on every run.

## Refreshing the generated facts

```bash
./run.sh setup
uv run --frozen python scripts/gate_facts.py --record   # re-measures every arm
uv run --frozen python scripts/gate_facts.py --check    # what `./run.sh docs` runs
```

`--record` runs each arm through `./run.sh`, so the recorded wall time describes
the real entry point. It writes `docs/_generated/arms.json` and re-renders
`docs/_generated/gate-facts.md`; `--check` (part of the `docs` arm) fails when
the committed Markdown and the receipt disagree. Do not hand-edit either file.
