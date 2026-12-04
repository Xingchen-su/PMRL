"""Stage SUMO inputs using the formal run's route and detector handling."""
from contextlib import contextmanager
from hashlib import sha256
import json
import os
from pathlib import Path
import xml.etree.ElementTree as ET

from formal_runtime.env import scenario_registry as registry

from .protocol import HORIZON_SECONDS

MONACO_ROUTE = Path(__file__).with_name("scenarios") / "monaco_formal.rou.xml"
MONACO_SHA256 = "f5e39ab4490174f2855392b9d498277dff320d145325c3c86fee6e7069250ede"
DETECTORS = {
    "inductionLoop", "laneAreaDetector", "entryExitDetector",
    "e1Detector", "e2Detector", "e3Detector", "instantInductionLoop",
}


def file_hash(path):
    return sha256(path.read_bytes()).hexdigest()


def write_json(path, payload):
    path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")


@contextmanager
def staged_scenarios(names, output, *, fixed_demand=False):
    original = {}
    manifest = {}
    demands = {}
    try:
        for name in names:
            source = registry.get_scenario_config(name)["sumocfg"]
            target = output / "inputs" / name
            target.mkdir(parents=True)
            tree = ET.parse(source)
            root = tree.getroot()
            begin = float(root.find("./time/begin").get("value"))
            root.find("./time/end").set("value", str(begin + HORIZON_SECONDS))
            hashes = []
            for item in root.findall("./input/*"):
                files = [(source.parent / value.strip()).resolve()
                         for value in item.get("value").split(",")]
                if name == registry.MONACO_SCENARIO and item.tag == "route-files":
                    files = [MONACO_ROUTE.resolve()]
                    if file_hash(files[0]) != MONACO_SHA256:
                        raise ValueError("Monaco formal route checksum mismatch")
                hashes.extend({"name": path.name, "kind": item.tag, "sha256": file_hash(path)}
                              for path in files)
                if item.tag == "additional-files":
                    rewritten = []
                    for index, path in enumerate(files):
                        additional = ET.parse(path)
                        for node in additional.iter():
                            destination = node.get("file")
                            if not destination:
                                continue
                            if node.tag in DETECTORS:
                                node.set("file", os.devnull)
                            elif destination not in {os.devnull, "NUL", "stdout", "stderr"}:
                                reference = (path.parent / destination).resolve(strict=True)
                                node.set("file", str(reference))
                        private = target / f"{index}_{path.name}"
                        additional.write(private, encoding="utf-8", xml_declaration=True)
                        rewritten.append(private)
                    files = rewritten
                if fixed_demand and item.tag == "route-files":
                    from .review_eval.demand import expand_demand

                    demand, expanded = expand_demand(files, HORIZON_SECONDS, begin=begin)
                    fixed = target / "review_fixed.rou.xml"
                    ET.ElementTree(expanded).write(fixed, encoding="utf-8", xml_declaration=True)
                    demands[name] = demand
                    hashes.append({"name": fixed.name, "kind": "expanded-routes",
                                   "sha256": file_hash(fixed)})
                    files = [fixed]
                item.set("value", ",".join(map(str, files)))
            config = target / source.name
            tree.write(config, encoding="utf-8", xml_declaration=True)
            original[name] = registry._SCENARIO_SPECS[name]
            registry._SCENARIO_SPECS[name] = {
                **original[name], "sumocfg_rel": config,
            }
            manifest[name] = {"begin": begin, "end": begin + HORIZON_SECONDS, "files": hashes}
        write_json(output / "input_manifest.json", manifest)
        yield manifest, demands
    finally:
        registry._SCENARIO_SPECS.update(original)
