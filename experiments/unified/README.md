# PMRL unified execution experiments

The unified workflow reuses the [PMRL implementation](../../README.md) for
single-scenario training, ablations, and zero-shot evaluation. Training and
frozen evaluation share the same signal execution settings.

## Installation

Run from the repository root. The formal server used Python 3.8.20, PyTorch
2.4.1+cu121, NumPy 1.24.4, and the embedded libsumo simulator (SUMO 1.25.0).

```bash
python -m pip install -r experiments/unified/requirements.txt
python -m pip install --no-deps -r requirements-sumo.txt
python -c "import libsumo; print(libsumo.getVersion())"
```

The version check should report SUMO 1.25.0. See the
[SUMO installation notes](../../README.md#2-install-dependencies-and-sumo)
for the reason behind the separate install.

## Quick start

Train one full 3600-second episode using the formal schedule and audit the
observed signal timings. Then evaluate the checkpoint from that run. Use fresh
output directories for each invocation.

```bash
python -m experiments.unified.train --scenario monaco_network_30 --seed 0 --stop-after 1 --audit-signals --output ../PMRL_results/unified_smoke
python -m experiments.unified.evaluate --checkpoint ../PMRL_results/unified_smoke/native/last_checkpoint.pt --scenario monaco_network_30 --traffic-seed 0 --output ../PMRL_results/unified_smoke_eval
```

The training output includes `signal_audit.json`, which records observed
request intervals, green and yellow timings, and automatic phase changes.

## Train

```bash
python -m experiments.unified.train --experiment full --scenario monaco_network_30 --seed 0 --output ../PMRL_results/unified_monaco_seed0
```

The single-scene budget is 180 episodes with 5-episode checkpoint intervals.
Each episode runs for 3600 s from the registered start time. Training and
evaluation check requests every 5 s, enforce a 15 s minimum green, use 5 s
pairwise yellow when terminating green, and lock commanded phases.
The Monaco route is the formal experiment input.
Its provenance and licensing follow the existing [Monaco scenario notice](../../THIRD_PARTY_NOTICES.md)
and [license](../../scenarios/monaco_network_30/LICENSE).

Run `python -m experiments.unified.train --help` for the full model and
ablation options. Select `independent_group_scoring` for the scoring ablation.
Use `--experiment joint_phase_state` for PMRL-ZS. Its defaults are Grid and
Cologne, 150 episodes shared across the two training scenes, and checkpointing
every 5 episodes.

## Frozen evaluation

```bash
python -m experiments.unified.evaluate --checkpoint ../PMRL_results/unified_monaco_seed0/native/periodic_checkpoints/checkpoint_ep180.pt --scenario monaco_network_30 --traffic-seed 0 --output ../PMRL_results/unified_monaco_seed0/eval_ep180
```

The evaluator runs one checkpoint, scenario, and traffic seed per invocation.
It expands explicit demand, records vehicle outcomes under a 3600 s horizon,
and checks checkpoint integrity, vehicle conservation, and departure schedules.
