"""Give each training run private SUMO inputs and detector output paths."""

from __future__ import annotations

import contextlib
import hashlib
import json
from pathlib import Path
import shutil
import tempfile
import xml.etree.ElementTree as ET

from formal_runtime.env import scenario_registry


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


@contextlib.contextmanager
def isolated_scenarios(
    names: list[str], output: Path, *, manifest_name: str = "scenario_manifest.json"
):
    """Route each run through temporary scene copies and retain their source manifest.

    Network and route bytes stay unchanged. Detector output attributes in copied
    additional XML files point into the run's private scene directory.
    """
    original = {}
    manifest = {}
    with tempfile.TemporaryDirectory(prefix="pmrl_scenarios_") as temp:
        try:
            for name in dict.fromkeys(names):
                source_config = Path(
                    scenario_registry.get_scenario_config(name)["sumocfg"]
                )
                source_dir = source_config.parent
                target_dir = Path(temp) / name
                shutil.copytree(source_dir, target_dir)
                rewrites = {}
                for additional in target_dir.glob("*.add.xml"):
                    tree = ET.parse(additional)
                    changed = False
                    for element in tree.iter():
                        old = element.attrib.get("file")
                        if old and old not in {"/dev/null", "NUL", "stdout", "stderr"}:
                            new = str((target_dir / Path(old).name).resolve())
                            element.set("file", new)
                            rewrites[old] = new
                            changed = True
                    if changed:
                        tree.write(additional, encoding="utf-8", xml_declaration=True)
                config = target_dir / source_config.name
                if not config.is_file():
                    raise FileNotFoundError(config)
                original[name] = scenario_registry._SCENARIO_SPECS[name]
                scenario_registry._SCENARIO_SPECS[name] = {
                    **original[name],
                    "sumocfg_rel": config.resolve(),
                }
                manifest[name] = {
                    "source_config": str(source_config),
                    "private_config": str(config.resolve()),
                    "source_config_sha256": _sha256(source_config),
                    "private_config_sha256": _sha256(config),
                    "detector_output_rewrites": rewrites,
                    "inputs_retained": False,
                }
            (output / manifest_name).write_text(
                json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8"
            )
            yield manifest
        finally:
            scenario_registry._SCENARIO_SPECS.update(original)
