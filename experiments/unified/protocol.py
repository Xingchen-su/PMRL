"""Process-local execution settings from the server's formal PMRL training."""
from contextlib import ExitStack, contextmanager
from unittest.mock import patch

DECISION_STEPS = 5
MIN_GREEN_SECONDS = 15.0
YELLOW_SECONDS = 5.0
HORIZON_SECONDS = 3600
PHASE_LOCK_SECONDS = 100000.0


@contextmanager
def execution_protocol():
    from formal_runtime.training import core, phase
    from formal_runtime.env.signal_adapters import TraciSignalAdapter
    from scripts import train

    set_phase = TraciSignalAdapter.set_phase
    complete = TraciSignalAdapter.complete_pairwise_transition

    def hold(adapter, tls_id, phase_id):
        set_phase(adapter, tls_id, phase_id)
        adapter._traci.trafficlight.setPhaseDuration(str(tls_id), PHASE_LOCK_SECONDS)

    def commit(adapter, tls_id, *, target_phase_id):
        complete(adapter, tls_id, target_phase_id=target_phase_id)
        adapter._traci.trafficlight.setPhaseDuration(str(tls_id), PHASE_LOCK_SECONDS)

    with ExitStack() as stack:
        stack.enter_context(patch.object(core, "BASE_MIN_GREEN_SECONDS", MIN_GREEN_SECONDS))
        stack.enter_context(patch.object(core, "PAIRWISE_YELLOW_SECONDS", YELLOW_SECONDS))
        stack.enter_context(patch.object(phase, "V162_CONTROL_MIN_GREEN_SECONDS", MIN_GREEN_SECONDS))
        stack.enter_context(patch.object(train, "V162_CONTROL_MIN_GREEN_SECONDS", MIN_GREEN_SECONDS))
        stack.enter_context(patch.object(TraciSignalAdapter, "set_phase", hold))
        stack.enter_context(patch.object(TraciSignalAdapter, "complete_pairwise_transition", commit))
        yield
