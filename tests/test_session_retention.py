"""Session history survives shared run-history eviction."""

from pymdp_mcp.models import Limits
from tests.contract_support import one_cell


def test_session_runs_survive_global_history_eviction():
    core = one_cell(limits=Limits(max_runs=2))
    assert "error" not in core.create_session("s", "a", "e")

    first = core.run_session("s", num_steps=1)
    assert "error" not in first

    # These two runs fill and overrun the shared LRU; the oldest entry is the
    # session's run, which the previous implementation evicted.
    assert "error" not in core.run_simulation("a", "e", 1)
    assert "error" not in core.run_simulation("a", "e", 1)

    history = core.get_session_history("s")
    assert "error" not in history
    assert history["simulation_ids"] == [first["simulation_id"]]

    second = core.run_session("s", num_steps=1)
    assert "error" not in second
    rebuilt = core.get_session_history("s")
    assert rebuilt["simulation_ids"] == [
        first["simulation_id"],
        second["simulation_id"],
    ]
