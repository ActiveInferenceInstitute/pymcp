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


def test_new_session_run_survives_when_other_sessions_fill_history():
    core = one_cell(limits=Limits(max_runs=2))
    assert "error" not in core.create_session("s1", "a", "e")
    assert "error" not in core.create_session("s2", "a", "e")

    # Two runs owned by s1 fill the shared history, so every older entry is
    # protected. The next session run used to be the only unreferenced entry
    # at eviction time and was dropped before s2 listed it.
    held = [core.run_session("s1", num_steps=1)["simulation_id"] for _ in range(2)]
    run = core.run_session("s2", num_steps=1)
    assert "error" not in run

    assert "error" not in core.get_simulation(run["simulation_id"])
    history = core.get_session_history("s2")
    assert "error" not in history
    assert history["simulation_ids"] == [run["simulation_id"]]
    assert core.get_session_history("s1")["simulation_ids"] == held

    again = core.run_session("s2", num_steps=1)
    assert "error" not in again
    assert core.get_session_history("s2")["simulation_ids"] == [
        run["simulation_id"],
        again["simulation_id"],
    ]


def test_failed_session_run_is_not_listed():
    core = one_cell(limits=Limits(max_runs=2))
    assert "error" not in core.create_session("s", "a", "e")

    failed = core.run_session("s", num_steps=-1)
    assert failed["error_code"] == "invalid_argument"
    assert core.get_session_history("s")["simulation_ids"] == []
