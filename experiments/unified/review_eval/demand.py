import copy
import math
import xml.etree.ElementTree as ET


def expand_demand(paths, horizon, begin=0.):
    """Create an explicit millisecond-resolution fixed demand protocol.

    This defines a NEW protocol; it does not claim identical SUMO flow RNG order.
    """
    root = ET.Element('routes')
    window_begin=begin
    window_end=begin+horizon
    scheduled = []
    for path in paths:
        for e in ET.parse(path).getroot():
            if e.tag in {'vehicle', 'trip'}:
                try:
                    t = float(e.get('depart'))
                except (ValueError, TypeError):
                    raise ValueError('non-numeric/triggered departure is unsupported')
                if window_begin <= t < window_end:
                    scheduled.append((t, copy.deepcopy(e)))
            elif e.tag == 'flow':
                if e.get('probability') or str(e.get('period', '')).startswith('exp'):
                    raise ValueError('random flow must be frozen before evaluation')
                begin = float(e.get('begin', '0'))
                end = float(e.get('end', str(window_end)))
                if e.get('number') is not None:
                    count = int(e.get('number'))
                    period = (end - begin) / count if count else 0
                elif e.get('vehsPerHour') or e.get('period'):
                    period = (3600 / float(e.get('vehsPerHour')) if e.get('vehsPerHour')
                              else float(e.get('period')))
                    count = max(0, math.ceil((end - begin) / period - 1e-10))
                else:
                    raise ValueError('unsupported flow ' + str(e.attrib))
                if count and period <= 0:
                    raise ValueError('flow period must be positive')
                period = round(period, 3)
                if count and period <= 0:
                    raise ValueError('submillisecond demand unsupported')
                for i in range(count):
                    t = round(begin + i * period, 3)
                    if not window_begin <= t < min(end, window_end):
                        continue
                    item = copy.deepcopy(e)
                    item.tag = 'trip' if e.get('from') else 'vehicle'
                    for k in ['begin', 'end', 'number', 'vehsPerHour', 'period', 'probability']:
                        item.attrib.pop(k, None)
                    item.set('id', e.get('id') + '.' + str(i))
                    item.set('depart', str(t))
                    scheduled.append((t, item))
            elif e.tag in {'person', 'personFlow', 'container', 'containerFlow'}:
                raise ValueError('non-vehicle demand requires a separate protocol')
            else:
                root.append(copy.deepcopy(e))
    demand = {}
    for t, e in sorted(scheduled, key=lambda x: x[0]):
        vid = e.get('id')
        if vid in demand:
            raise ValueError('duplicate demand ID ' + vid)
        demand[vid] = t
        root.append(e)
    return demand, root
