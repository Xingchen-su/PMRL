import math
from collections import Counter


def calculate(demand, vehicles, horizon):
    if set(vehicles) - set(demand):
        raise ValueError('observed vehicle outside fixed demand')
    counts = Counter()
    cst = cst_strict = 0.
    n_departed = n_arrived = strict_arrived = teleport_events = teleported = 0
    for vid, scheduled in demand.items():
        if not 0 <= scheduled < horizon:
            raise ValueError('demand departure outside window')
        v = vehicles.get(vid, {})
        status = v.get('status', 'pending')
        counts[status] += 1
        depart, arrival = v.get('depart'), v.get('arrival')
        done = arrival is not None and 0 <= arrival <= horizon and status == 'arrived'
        n_departed += depart is not None and 0 <= depart < horizon
        n_arrived += done
        n_tp = v.get('teleports', 0)
        teleport_events += n_tp
        teleported += n_tp > 0
        strict_arrived += done and n_tp == 0
        release = arrival if done else horizon
        if release < scheduled:
            raise ValueError('arrival before scheduled departure')
        cst += release - scheduled
        cst_strict += (arrival if done and n_tp == 0 else horizon) - scheduled
    n = len(demand)
    valid = (sum(counts.values()) == n and not counts['unclassified']
             and not set(counts) - {'pending', 'arrived', 'on_network', 'teleporting', 'removed', 'unclassified'})
    return dict(planned=n, departed=n_departed, arrived=n_arrived, counts=dict(counts),
                completion_rate_plan=n_arrived / n if n else None,
                completion_rate_departed=n_arrived / n_departed if n_departed else None,
                completion_rate_plan_no_teleport=strict_arrived / n if n else None,
                cst_vehicle_seconds=cst, mean_cst_seconds=cst / n if n else None,
                cst_no_teleport_completion_vehicle_seconds=cst_strict,
                teleport_events=teleport_events, teleported_vehicles=teleported,
                conservation_valid=valid)
