# Architecture

```mermaid
flowchart LR
    MCP["Bundled MCP: stdio / SSE"] --> Registry["ToolRegistry: explicit strict schemas"]
    REST["FastAPI create_app"] --> Registry
    Direct["DirectMCPClient"] --> Registry
    Registry --> Core["PyMDPInterface: owned model and episode state"]
    Core --> Agent["Installed PyMDP Agent"]
    Core --> Environment["Grid / custom environment objects"]
    Core --> History["Bounded measured histories and logs"]
    History --> Plots["Actual renderer + OutputPolicy"]
```

## Module layout

| Source | Responsibility |
| --- | --- |
| `src/main.py` | Bundled MCP entry point |
| `src/pymdp_mcp/api.py` | Explicit tool registry, discovery, strict argument schemas, dispatch lock |
| `src/pymdp_mcp/models.py` | Native model/settings admission and trusted limits |
| `src/pymdp_mcp/utils.py` | Native Agent calls, predictive priors, pending-action commits, runs, sessions and numerical helpers |
| `src/pymdp_mcp/environments/` | Real grid/custom objects and fixed observation contracts |
| `src/pymdp_mcp/outputs.py` | Primary/companion path confinement and owned output writes |
| `src/pymdp_mcp/server/fastmcp.py` | JSON-RPC lifecycle, stdio and bounded SSE channels |
| `src/pymdp_mcp/server/app.py` | Explicit REST application factory, independent instance state |
| `src/pymdp_mcp/client/` | HTTP client, explicit direct client, configuration and toolkit |
| `src/pymdp_mcp/visualization/`, `belief_dynamics.py` | Actual model/history plots and derived measurements |

## Ownership and boundaries

Each core owns its native agents, environment objects, predictive priors,
pending action tokens and bounded histories. Sessions bind existing entities
and accumulate real run IDs. Data exported to a caller is detached.
Different MCP, REST or direct instances do not share these registries.

Selection is not transition execution. Only successful token-matched stepping
or a caller's explicit external commit advances the predictive prior.
Agent reset restores its prior and invalidates tokens; environment reset is
separate. See the [complete lifecycle](../reference/mcp_tools.md).

Public matrices are unbatched; batching is an internal Agent boundary.
Transport adapters do not invent observations, models, histories or free-energy
components. The bundled `pymdp_mcp` package is not an official-SDK adoption.

## Operating boundary

REST is one process, one worker, no reload; neither sessions nor channels are
durable or distributed. MCP/REST bind loopback by default. Non-loopback exposure
requires an explicit operator decision; CORS and client token headers are not
server authentication. Native image/installed-package and release
qualification remain separate from source-contract proof.

