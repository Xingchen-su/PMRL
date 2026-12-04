import csv
import json
import math
import time
import xml.etree.ElementTree as ET
from pathlib import Path

from .metrics import calculate


def write_json(path, data):
    def clean(v):
        if isinstance(v,float) and not math.isfinite(v):return None
        if isinstance(v,dict):return {k:clean(x) for k,x in v.items()}
        if isinstance(v,(tuple,list)):return [clean(x) for x in v]
        return v
    Path(path).write_text(json.dumps(clean(data), ensure_ascii=False, indent=2, allow_nan=False), encoding='utf-8')


class Recorder:
    def __init__(self, api, demand, output, horizon):
        self.api, self.demand, self.output = api, demand, Path(output)
        self.begin=api.simulation.getTime()
        self.duration=horizon
        self.horizon=self.begin+horizon
        self.rows = {k: dict(scheduled_depart=v, depart=None, arrival=None, teleports=0,
                            status='pending', removal_reason=None) for k, v in demand.items()}
        self.teleporting = set()
        self.seconds = 0.
        self.events = (self.output / 'events.jsonl').open('w', encoding='utf-8')
        self.system_handle = (self.output / 'system.csv').open('w', newline='', encoding='utf-8')
        self.writer = csv.writer(self.system_handle)
        self.writer.writerow(['time','active','departed','arrived','teleporting','removed','due','pending'])
        self.final_active = set()
        self.lanes = sorted({link[0] for tls in api.trafficlight.getIDList()
                             for group in api.trafficlight.getControlledLinks(tls)
                             for link in (group or []) if link and link[0]})
        self.queue_area = 0.
        self.last_time = self.begin

    def observe(self):
        start = time.perf_counter()
        a = self.api
        t = a.simulation.getTime()
        active = set(a.vehicle.getIDList())
        dt = t - self.last_time
        self.queue_area += dt * sum(a.lane.getLastStepHaltingNumber(l) for l in self.lanes)
        self.last_time = t
        for name, ids in [
            ('depart', a.simulation.getDepartedIDList()),
            ('teleport_start', a.simulation.getStartingTeleportIDList()),
            ('teleport_end', a.simulation.getEndingTeleportIDList()),
            ('arrival', a.simulation.getArrivedIDList()),
        ]:
            for vid in ids:
                if vid not in self.rows:
                    raise ValueError('unplanned ID ' + vid)
                r = self.rows[vid]
                self.events.write(json.dumps(dict(time=t, vehicle_id=vid, event=name)) + '\n')
                if name == 'depart':
                    r['depart'] = t
                elif name == 'teleport_start':
                    r['teleports'] += 1
                    self.teleporting.add(vid)
                elif name == 'teleport_end':
                    self.teleporting.discard(vid)
                else:
                    r['arrival'] = t
                    self.teleporting.discard(vid)
        counts = {'departed':0,'arrived':0,'removed':0,'pending':0}
        for vid, r in self.rows.items():
            if r['arrival'] is not None:
                r['status'] = 'arrived'
                counts['arrived'] += 1
            elif vid in active:
                r['status'] = 'on_network'
            elif vid in self.teleporting:
                r['status'] = 'teleporting'
            elif r['depart'] is not None:
                if r['status'] != 'removed':
                    self.events.write(json.dumps(dict(time=t,vehicle_id=vid,event='disappeared_without_arrival'))+'\n')
                r['status'] = 'removed'
                r['removal_reason'] = 'disappearance_pending_tripinfo_verification'
                counts['removed'] += 1
            else:
                r['status'] = 'pending'
                counts['pending'] += r['scheduled_depart'] < t
            counts['departed'] += r['depart'] is not None
        self.writer.writerow([t,len(active),counts['departed'],counts['arrived'],len(self.teleporting),
                              counts['removed'],sum(s<t for s in self.demand.values()),counts['pending']])
        self.final_active = active
        self.seconds += time.perf_counter() - start

    def finish(self, tripinfo):
        trip_rows = {}
        for e in ET.parse(tripinfo).getroot().findall('tripinfo'):
            vid = e.get('id')
            if vid in trip_rows or vid not in self.rows:
                raise ValueError('duplicate or unplanned TripInfo ID ' + str(vid))
            trip_rows[vid] = dict(e.attrib)
            r = self.rows[vid]
            depart = float(e.get('depart', '-1'))
            if depart >= 0:
                r['depart'] = depart
                r['scheduled_depart_xml'] = depart - float(e.get('departDelay', '0'))
            arrival = float(e.get('arrival', '-1'))
            vaporized = e.get('vaporized', '')
            if arrival >= 0 and not vaporized:
                r.update(arrival=arrival, status='arrived')
            elif vaporized not in {'', 'end'}:
                r.update(arrival=None, status='removed', removal_reason=vaporized)
            else:
                r['arrival'] = None
                if vid in self.final_active:
                    r['status'] = 'on_network'
                elif vid in self.teleporting:
                    r['status'] = 'teleporting'
                elif depart >= 0 and r['status'] != 'removed':
                    r['status'] = 'unclassified'
            for k in ['duration','waitingTime','routeLength','timeLoss','departDelay','vaporized']:
                r[k] = e.get(k)
        for r in self.rows.values():
            if r.get('removal_reason') == 'disappearance_pending_tripinfo_verification' and r['status']=='removed':
                r['status']='unclassified'
        discrepancies = [vid for vid,r in self.rows.items()
                         if r.get('scheduled_depart_xml') is not None
                         and abs(r['scheduled_depart_xml'] - self.demand[vid]) > .011]
        metrics = calculate(self.demand, self.rows, self.horizon)
        metrics['schedule_validation_valid'] = not discrepancies
        metrics['schedule_mismatch_ids'] = discrepancies[:20]
        metrics['raw_tripinfo_records'] = len(trip_rows)
        metrics['recording_seconds'] = self.seconds
        metrics['observed_end'] = self.last_time
        metrics['simulation_begin'] = self.begin
        metrics['duration_seconds'] = self.duration
        metrics['horizon_valid'] = abs(self.last_time - self.horizon) < 1e-6
        metrics['aql_unique_controlled_incoming_lanes'] = self.queue_area / len(self.lanes) / self.duration if self.lanes else None
        metrics['controlled_incoming_lane_count'] = len(self.lanes)
        arrived = [v for v in self.rows.values() if v['status']=='arrived']
        for name, attr in [('att_completed','duration'),('awt_completed','waitingTime')]:
            metrics[name] = sum(float(v[attr]) for v in arrived)/len(arrived) if arrived else None
        fields = sorted({k for r in self.rows.values() for k in r})
        with (self.output/'vehicles.csv').open('w',newline='',encoding='utf-8') as h:
            w=csv.DictWriter(h,fieldnames=['vehicle_id']+fields);w.writeheader()
            for vid,r in self.rows.items():w.writerow(dict(vehicle_id=vid,**r))
        write_json(self.output/'metrics.json',metrics)
        self.events.close()
        self.system_handle.close()
        return metrics
