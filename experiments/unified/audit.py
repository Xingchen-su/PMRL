"""Observe real libsumo signal states and dispatch requests during a validation run."""
from collections import Counter
from contextlib import ExitStack, contextmanager
from functools import wraps
from unittest.mock import patch

from .inputs import write_json
from .protocol import (
    DECISION_STEPS, HORIZON_SECONDS, MIN_GREEN_SECONDS, PHASE_LOCK_SECONDS, YELLOW_SECONDS,
)


def is_green(state):
    return any(light in "Gg" for light in state) and not any(light in "yY" for light in state)


class SignalAudit:
    def __init__(self, api):
        self.api = api
        self.sessions = []
        self.tls_ids = ()
        self.pending = {}
        self.green_since = {}

    def start(self):
        now = self.api.simulation.getTime()
        self.tls_ids = self.api.trafficlight.getIDList()
        self.pending = {}
        self.green_since = {
            name: now if is_green(state) else None
            for name, (_, _, state) in self.states().items()
        }
        self.session = {
            "begin": now, "end": now, "steps": 0, "traffic_lights": len(self.tls_ids),
            "decision_times": [], "yellow_durations": Counter(), "locked_writes": 0,
            "automatic_changes_after_lock": 0, "automatic_changes_before_lock": 0,
            "green_before_transition": Counter(),
            "actions": Counter(), "violations": Counter(),
        }
        self.locked = set()
        self.session["pending_transitions"] = self.pending
        self.sessions.append(self.session)

    def states(self):
        tls = self.api.trafficlight
        return {name: (tls.getProgram(name), tls.getPhase(name), tls.getRedYellowGreenState(name))
                for name in self.tls_ids}

    def step(self, before):
        self.session["steps"] += 1
        self.session["end"] = self.api.simulation.getTime()
        after = self.states()
        for name, (_, _, state) in after.items():
            if before[name] == after[name]:
                continue
            if name in self.locked:
                self.session["automatic_changes_after_lock"] += 1
            else:
                self.session["automatic_changes_before_lock"] += 1
                self.green_since[name] = self.session["end"] if is_green(state) else None

    def observe_green_duration(self, name, now):
        started = self.green_since[name]
        if started is None:
            self.session["violations"]["transition_from_non_green_state"] += 1
            return
        duration = now - started
        self.session["green_before_transition"][duration] += 1
        if duration < MIN_GREEN_SECONDS:
            self.session["violations"]["short_green_before_transition"] += 1

    def signal_write(self, method, name, before, requested):
        now = self.api.simulation.getTime()
        tls = self.api.trafficlight
        actual = tls.getRedYellowGreenState(name)
        violations = self.session["violations"]
        if method == "begin_pairwise_transition":
            self.observe_green_duration(name, now)
            if name in self.pending or actual != requested["yellow_state"] or not any(
                light in "yY" for light in actual
            ):
                violations["unexpected_yellow_state"] += 1
            self.pending[name] = (now, requested["target_phase_id"])
            self.locked.add(name)
            return
        if method == "complete_pairwise_transition":
            started, target = self.pending.pop(name)
            self.session["yellow_durations"][now - started] += 1
            if target != tls.getPhase(name):
                violations["unexpected_yellow_target"] += 1
            self.green_since[name] = now
        elif actual != before:
            if is_green(before):
                self.observe_green_duration(name, now)
            if any(a in "Gg" and b not in "Gg" for a, b in zip(before, actual)):
                violations["direct_change_terminates_green"] += 1
            self.green_since[name] = now if is_green(actual) else None
        self.locked.add(name)
        remaining = tls.getNextSwitch(name) - now
        self.session["locked_writes"] += 1
        if remaining != PHASE_LOCK_SECONDS:
            violations["phase_duration_not_locked"] += 1


@contextmanager
def audit_signals(output):
    from formal_runtime.env import phase_dispatch
    from formal_runtime.env.signal_adapters import TraciSignalAdapter
    from formal_runtime.env.sumo_backend import get_traci_module

    api = get_traci_module("libsumo")
    audit = SignalAudit(api)
    start = api.start
    step = api.simulationStep
    gate = phase_dispatch.apply_dispatch_safety_policy

    def observed_start(*args, **kwargs):
        result = start(*args, **kwargs)
        audit.start()
        return result

    def observed_step(*args, **kwargs):
        before = audit.states()
        result = step(*args, **kwargs)
        audit.step(before)
        return result

    def observed_gate(*args, **kwargs):
        result = gate(*args, **kwargs)
        audit.session["decision_times"].append(api.simulation.getTime())
        audit.session["actions"].update(row.get("safety_action") for row in result)
        return result

    def observe_write(method):
        original = getattr(TraciSignalAdapter, method)

        @wraps(original)
        def wrapped(adapter, tls_id, *args, **kwargs):
            name = str(tls_id)
            before = api.trafficlight.getRedYellowGreenState(name)
            result = original(adapter, tls_id, *args, **kwargs)
            audit.signal_write(method, name, before, kwargs)
            return result

        return wrapped

    try:
        with ExitStack() as stack:
            stack.enter_context(patch.object(api, "start", observed_start))
            stack.enter_context(patch.object(api, "simulationStep", observed_step))
            stack.enter_context(patch.object(phase_dispatch, "apply_dispatch_safety_policy", observed_gate))
            for method in ("set_phase", "begin_pairwise_transition", "complete_pairwise_transition"):
                stack.enter_context(patch.object(TraciSignalAdapter, method, observe_write(method)))
            yield
    finally:
        for session in audit.sessions:
            times = session.pop("decision_times")
            session["decisions"] = len(times)
            session["request_intervals"] = Counter(b - a for a, b in zip(times, times[1:]))
            session["simulator"] = api.getVersion()[1]
        write_json(output / "signal_audit.json", audit.sessions)

    expected_decisions = HORIZON_SECONDS // DECISION_STEPS
    if not audit.sessions or any(
        session["end"] - session["begin"] != HORIZON_SECONDS
        or session["steps"] != HORIZON_SECONDS
        or session["decisions"] != expected_decisions
        or session["request_intervals"] != {DECISION_STEPS: expected_decisions - 1}
        or set(session["yellow_durations"]) != {YELLOW_SECONDS}
        or sum(session["yellow_durations"].values()) != session["actions"]["route_to_pairwise_transition"]
        or session["pending_transitions"]
        or session["automatic_changes_after_lock"]
        or session["violations"]
        for session in audit.sessions
    ):
        raise RuntimeError("Signal protocol audit failed. See signal_audit.json.")
