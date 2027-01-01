## Summary

<!-- What changed and why. -->

## Local gate receipt (required while hosted Actions are unavailable)

Run `./run.sh all` from the repository root on the commit being merged and
paste the receipt here. Do not merge without a passing receipt while the hosted
workflow is disabled. When hosted CI is enabled it is an advisory, non-required
check on pull requests and `workflow_dispatch`; this receipt remains documented
local evidence.

- Commit: `<short sha>`
- Host / date: `<OS and date>`
- `lint`: pass / fail
- `test-full`: pass / fail (include collected/passed count)
- `docs` (links, packaging, dependency policy, generated facts): pass / fail
- `gnn`: pass / fail
- Full `./run.sh all` output or excerpt:

```text
<paste here>
```

See `docs/guides/RUN_GUIDE.md` for the arms and the hosted-CI status notes.
