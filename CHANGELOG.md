# Changelog

All notable changes to `pymcp` (package `pymdp-mcp`) are documented here.
The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/).

## [2.0.0] - Unreleased

### Release state and packaging
- `pyproject.toml`, `uv.lock` and `pymdp_mcp.__version__` declare the PEP 440
  development pre-release `2.0.0.dev0` while `2.0.0` remains unreleased. The
  MCP handshake and REST schema report that exact version; a final `2.0.0`
  artifact is produced only with the tagged release.
- `scripts/check_packaging.py` (called by `./run.sh docs`) gates the release
  state: an unreleased changelog entry requires a development version, the
  wheel ships only `src/pymdp_mcp` with no `mcp` import, the README keeps both
  the `v1.0.3` (`mcp.utils`) and `main` (`pymdp_mcp.utils`) import histories,
  and the MIT license metadata matches `LICENSE`.

### Breaking changes — import package renamed to `pymdp_mcp`

- On 2026-12-09, [#46](https://github.com/ActiveInferenceInstitute/pymcp/pull/46)
  changed the wheel target from `src/mcp` to `src/pymdp_mcp`. There is no
  compatibility shim because a package named `mcp` would shadow the official
  MCP Python SDK.
- Migration: `from mcp.<module> import ...` becomes
  `from pymdp_mcp.<module> import ...`; the direct uvicorn target is
  `pymdp_mcp.server.app:create_app --factory`. No runtime behavior changed.
- `tests/test_package_namespace.py` pins the layout: the source tree and the
  wheel target ship only `pymdp_mcp`, and when the official `mcp` SDK is
  installed in the same environment both import with distinct origins.

### Package metadata
- The MCP `serverInfo.version` and the REST OpenAPI `info.version` now come from
  `pymdp_mcp.__version__` instead of separate literals; `tests/test_version_metadata.py`
  checks both against `pyproject.toml`.
- `pyproject.toml` names the Active Inference Institute as author instead of a
  placeholder `example.com` contact.
- `pyproject.toml` declares the SPDX `MIT` license and `LICENSE` license file
  (PEP 639, with the hatchling build requirement raised to `>=1.27`) alongside
  the existing MIT classifier.
- `[tool.pytest.ini_options] filterwarnings` no longer mutes all
  `DeprecationWarning` and `UserWarning` globally: first-party `pymdp_mcp` and
  test warnings are errors, and only named third-party dependency modules are
  ignored. `scripts/check_dependencies.py` gates both dependency floors/lock
  agreement and the warning-filter policy.

### Native contract cutover
- Explicit native-object tool registry shared by MCP, REST and direct clients;
  bundled JSON-RPC initialization, strict schemas and bounded SSE channels.
- Predictive priors advance only after a successful token-matched transition
  or explicit external commit; reset invalidates pending actions.
- Complete unbatched model interchange, structural-support admission, signed
  VFE, full policy/expected-free-energy records and actual history-based plots.
- Bounded core/protocol/output/frame ownership, primary and companion symlink
  protection, real image bytes, actual run IDs and failure-visible processes.
- Retired duplicate servers/clients/visualization shims, category organizers,
  inert test templates and synthetic energy fallbacks. Current APIs and
  commands are documented in the tool/setup references.
- Parent qualification repaired passive one-action Agent construction,
  backpressured SSE channel release and the direct-client example consumer.
  Focused native/transport/process/render contracts were exercised; full gate,
  installed-artifact, image and release qualification remain separate.
- Reset defaults remain grid origin/custom first-state; configured starts and
  stop-on-done are explicit options, not new scientific default decisions.

### Added
- `run.sh` — the single gate entry point: `setup`, `lint`, `test` (fast arm),
  `test-full`, `links`, `docs`, `gnn`, `all`. CI calls these arms, so no gate
  command is duplicated in the workflow.
- `scripts/check_packaging.py` — release/package contract check (version matches
  the unreleased/released changelog state, wheel target and import history,
  MIT license metadata) and `scripts/check_dependencies.py` — dependency-floor,
  frozen-lock and warning-policy check; both run in the `docs` arm.
- `.github/pull_request_template.md` — records the required local `./run.sh all`
  gate receipt (commit, host, per-arm pass) while hosted Actions are unavailable.
- `scripts/gnn_conformance.py` — the pinned GNN check as a script instead of two
  inline heredocs in the workflow. It verifies `.github/gnn-pin.json`
  (`gnn-importer-pin/v1`), installs the pinned revision into an isolated
  `.gnn-venv/`, and treats the type checker's warning sentinel `2` as a failure
  rather than passing it through truthiness.
- GNN–FEP shared-reader adoption. `.github/gnn-pin.json` advances from GNN
  `v5.0.3` (`8f293d9ba810e6eda5c09842d9c7ed9ffa5f92c1`) to `v5.1.0`
  (`75c834bd8519dc7b5adc4d24f16bf393cfd1ecdf`), the revision that ships
  `src/gnn/importers.py`. `./run.sh gnn` now runs
  `python -m gnn.importers check --repo . --require-pointer --workflow
  .github/workflows/ci.yml --job gnn-conformance` inside the materialized
  `.gnn-venv/`, so pin discovery and shape, the `.github/GNN.md` pointer and
  `*.gnn.md` syntax validation come from the shared reader; the only pin key
  this repository still reads is the revision it must install.
- `scripts/check_docs.py` — relative Markdown link check plus `docs/`
  documentation-index coverage, run by `./run.sh links`.
- `scripts/gate_facts.py` — records gate wall times and collected test counts
  into `docs/_generated/arms.json` and renders `docs/_generated/gate-facts.md`.
  Recording times `./run.sh docs-source` (links and packaging/dependency
  policy), then checks the newly generated facts separately. `./run.sh docs`
  still requires both the source checks and current generated facts.
- Documentation: `docs/guides/RUN_GUIDE.md` (arms, CI jobs, pin facts),
  `docs/documentation-index.md` (flat index), `docs/_generated/README.md`.

### Changed
- GNN conformance: parser reuse in `.gnn-venv/` is bound to the pinned revision
  (installed `direct_url.json` → `vcs_info.commit_id`), not just the tag, so a
  same-version pin change re-installs instead of silently checking older code.
- GNN conformance: the local pin reader is deleted. Pin discovery and shape, the
  `.github/GNN.md` pointer and `*.gnn.md` syntax validation are the shared
  reader's, and the pin-shape regression tests went with the code they covered.
  The sketch-less upstream exemplar fallback is gone too: the repository carries
  `models/gridworld_3x3.gnn.md`, and the reader reports `spec-absent` if it ever
  disappears.
- CI (`.github/workflows/ci.yml`) now runs only `./run.sh` arms. Both jobs
  compose the same shared composite action
  `ActiveInferenceInstitute/.github/.github/actions/setup-python-uv`
  (pinned `@7159e67…`, `python-version: "3.12"`). The `tests` job syncs the
  frozen lock once and runs lint, docs and the full suite in that one
  environment; the `gnn-conformance` job installs no project dependency.
- Test suite: `pyproject.toml` declares the `slow` marker and `./run.sh test`
  deselects marked tests; no tests are currently marked `slow`, so `test` and
  `test-full` select the same suite.
- Lint debt retired: 435 ruff findings (W293/W291 whitespace, F401 unused
  imports, F841 unused locals, E402, I001) fixed, with `E402` exempted for
  `tests/*` and `scripts/*` because those files put `src/` on `sys.path` before
  importing project modules. That recorded retirement passed its lint gate;
  it is not a current-source lint receipt for the later native cutover.
- Documentation counts and test commands replaced with the `./run.sh` arms and
  the generated facts page; `AGENTS.md`, `tests/README.md`,
  `tests/DOCUMENTATION_TESTING.md`, `scripts/README.md` and the InstituteOS
  sidecar task entry updated to match.
- PyMDP floor raised to `inferactively-pymdp>=1.0.5`; `uv.lock` re-resolved with
  `uv lock` (1.0.4 → 1.0.5, `sha256:c5846121…` sdist / `sha256:5e423a33…`
  wheel). The previously recorded full-suite receipt belongs to that pin
  transition, not this later API cutover. Current gate counts come only from
  `docs/_generated/gate-facts.md` after an actual canonical producer run.

 ### Fixed
- Loopback SSE and REST requests now reject missing or non-loopback `Host`
  headers and cross-origin `Origin` headers, and POST endpoints require
  `Content-Type: application/json`.
- Client configuration writes are atomic: the directory is `0700`, the file is
  created `0600` with `O_NOFOLLOW`, and replacement does not follow a symlink.
- The gate uv pin `0.13.6` is passed explicitly to CI and the image, with
  `[tool.uv] required-version` declaring the wider compatibility floor;
  `scripts/check_packaging.py` checks the pins and the Dockerfile `LICENSE`
  copy.
- Restored the sidecar's `docs/INTEGRATION.md` and `docs/AGENTS.md` entries:
  the pinned InstituteOS validator resolves `docs[]` relative to `.aii/`, not
  the repository root; the audit's proposed `.aii/docs/` prefix was incorrect.
- GNN–FEP adoption is no longer blocked. The blocker was the pin naming a
  revision that predates `gnn.importers` (`8f293d9b`, `v5.0.3`); the pin now
  names `75c834bd8519` (`v5.1.0`), so the reader runs in the pinned environment
  and this repository no longer duplicates pin, pointer or syntax validation.
- GNN conformance verdict: the type-check result is now an identity check on
  `True`. The previous membership test accepted `False` (`False == 0`) and `1`
  (`1 == True`) alongside the clean value, and `ConformanceError` exited with
  the message as its status code rather than a fixed status 1. `False`, `2`,
  `1`, `0` and non-booleans now fail with status 1; regression tests are in
  `tests/test_gnn_conformance.py`.
- GNN conformance corpus: an empty corpus is now a failure instead of a pass.
  The type-check phase skipped the checker when discovery found no `*.gnn.md`,
  so the arm printed `"result": "verified"` with `"models": 0` without
  validating anything — the state `validate_gnn_files` reports as its `2`
  sentinel. `require_specs` refuses it with status 1 and names the reason, and
  `TestTypecheckCorpus` pins both the refusal and the non-empty case.

### Previously recorded
- CI workflow (`.github/workflows/ci.yml`): installs the frozen lock
  (`uv sync --frozen --python 3.12`) and runs the documented test gate
  (`uv run --frozen python -m pytest tests/`) on every push and pull request.
- Pinned GNN conformance job (`gnn conformance (pinned)`) in the same workflow:
  it verifies `.github/gnn-pin.json` (GNN v5.0.3) and, as the repository has no
  `.gnn.md` model file, validates the pinned upstream exemplar (`.github/GNN.md`).
- Raised the PyMDP floor to `inferactively-pymdp>=1.0.4` and re-resolved
  `uv.lock` (1.0.3 → 1.0.4). The suite is green against the new pin: 54 tests
  passed, also from a frozen lock under Python 3.12.
- Documented the role of each server entry point, and corrected the backlog
  wording that described `scripts/start_mcp_server.py` as a near-duplicate of
  `src/pymdp_mcp/server/app.py`: the script is the legacy standalone REST server and
  shares little code with the current app.

## [1.0.3] - 2026-08-01

### Added
- Missing `PyMDPInterface` methods that the servers/tools depend on:
  `visualize_simulation`, `get_all_agents`, `get_all_environments`,
  `get_all_simulations`, `visualize_agent_model`. The corresponding MCP tools and
  FastAPI endpoints no longer error.
- `run_simulation` now returns a `timesteps` list (one entry per step with
  `observation`, `state`, `action`) plus a `history` and stable `simulation_id`.
- `step_environment` returns a tracked `position` for grid-world environments.
- Learning configuration (`learn_A`, `learn_B`, `pA`, `pB`, …) is now honored at
  agent construction.
- New docs: `docs/architecture/ARCHITECTURE.md`; visual/Mermaid diagrams in the README and
  docs.

### Changed
- **Rewritten for the current PyMDP (immutable/equinox, batched) API.** Agents
  are configured at construction time; observations and priors use the batched
  one-hot convention; `infer_policies`/`sample_action` take the posterior/policy
  posterior. **Full test suite is green (54 tests).**
- Declared the real runtime dependency `inferactively-pymdp>=1.0.3` in
  `pyproject.toml` and removed all phantom `pymdp-clone` references.
- `src/main.py` now actually starts the MCP server when run; the FastMCP SSE
  server is loop-safe (`uvicorn.Server.serve()`).
- Docs rewritten to a single coherent README; fabricated tool documentation
  (`enable_jax`, `run_tmaze_example`, …) pruned.
- Version bumped `0.1.0` → `1.0.3`.

### Security
- FastAPI CORS restricted (no wildcard + credentials); env-configurable.
- HTTP `visualize_simulation` `output_file` is confined to a fixed output dir
  (path-traversal closed).
- Replaced shell-string `os.system` test runner with `subprocess` arg-list.

### Fixed
- `step_environment` could never reach dict-gridworld `env["step"]` (unreachable
  dead branch) — inline stepping now works.
- `create_agent` returned a cryptic `NameError` for empty `A`/`B` — now a clear
  validation error.
- `_normalize_A_matrix` produced invalid all-zero columns for degenerate input.
- `reward_positions` out-of-range values silently wrapped — now bounds-checked.

### Removed
- Git-tracked build/test artifacts (`tests/output/**`, `server.log`,
  `src/pymdp_mcp.egg-info/`) — now gitignored.

## [0.1.0] - 2025

Initial release (template-era snapshot). Pre-1.0 development state; no
semantic-version compatibility guarantees.
