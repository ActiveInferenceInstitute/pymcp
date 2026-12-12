# GNN conformance

`gnn conformance (pinned)` is the display name of the `gnn-conformance` job in
`.github/workflows/ci.yml`. The job runs one command, `./run.sh gnn`, which runs
`scripts/gnn_conformance.py` — the check itself lives there, not in YAML.

It reads `.github/gnn-pin.json`, the canonical pin file (schema
`gnn-importer-pin/v1`), which pins
`ActiveInferenceInstitute/Generalized_Notation_Notation` at `v6.0.0`
(`574a43ed25670d52e1e6c0a8418ab25cb2f47041`, recorded 2026-12-03). The script
materializes that exact revision into an isolated `.gnn-venv/`, reused only when
the installed parser's recorded git commit (`direct_url.json` →
`vcs_info.commit_id`) equals the pin revision, so a same-version pin change
re-installs rather than testing the old parser.

## The shared reader

This member has **adopted** the
[GNN–FEP shared-reader contract](https://github.com/ActiveInferenceInstitute/Generalized_Notation_Notation/blob/main/docs/workflows/gnn-fep.md).
The standalone producer bootstrap authenticates the installed parser, its
Git origin and source inventory before it imports GNN. The same guarded
process validates the pin, pointer and model syntax. The conformance script
downloads the bootstrap and source manifest from the immutable producer
resource commit and checks their reviewed SHA-256 digests. Follow the
[offline resource instructions](../docs/guides/RUN_GUIDE.md#the-gnn-arm)
to prepare and verify local copies.

The pin was `v5.0.3` at `8f293d9ba810e6eda5c09842d9c7ed9ffa5f92c1` until
2026-11-12. GNN first shipped the shared reader in v5.1.0.

## The type check

The reader validates syntax, not model semantics, so the arm also type-checks
the specifications the reader discovers (`gnn.importers.discover_specs`) with
the pinned `GNNTypeChecker`. Currently that is `models/gridworld_3x3.gnn.md`.

The type-check verdict is an identity check on the boolean `True`, the value
`GNNTypeChecker.validate_gnn_files` returns for a clean model. Equality tests
are unsound here: `GNNTypeChecker` returns `2` for its warning sentinel, `not 2`
is `False`, and `False == 0`, so a truthiness or membership test would pass on a
warning or a failure. `2`, `False`, `1` and `0` all fail the job;
`tests/test_gnn_conformance.py` pins those cases.

A corpus with no specifications is also a failure, not a skip:
`validate_gnn_files` reports "no GNN files found" as that same `2` sentinel, so
the arm refuses to print a verified verdict with nothing checked. A green GNN
job means at least one `*.gnn.md` specification passed the identity check.

The first run installs the pin over the network. Repeated checks can reuse
`.gnn-venv/` and take both local release files through `PYMCP_GNN_BOOTSTRAP`
and `PYMCP_GNN_MANIFEST`. See the
[Run Guide](../docs/guides/RUN_GUIDE.md) for the full gate.
