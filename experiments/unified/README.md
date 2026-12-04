# PMRL unified execution experiments

The unified workflow reuses the [PMRL implementation](../../README.md) for
single-scenario training, ablations, and zero-shot evaluation. Training and
frozen evaluation share the same signal execution settings.

## Installation

Run from the repository root. The formal server used Python 3.8.20, PyTorch
2.4.1+cu121, NumPy 1.24.4, and the embedded libsumo simulator (SUMO 1.25.0).
The repository also declares pandas, which the formal PMRL runner does not
import. The unified requirements pin a Python 3.8-compatible version.

```bash
python -m pip install -r experiments/unified/requirements.txt
python -m pip install --no-deps -r requirements-sumo.txt
python -c "import libsumo; print(libsumo.getVersion())"
```

Install the SUMO versions in a separate step. The observed formal environment
has libsumo 1.25.0 alongside eclipse-sumo, traci, and sumolib 1.24.0.
libsumo 1.25.0 declares traci >=1.25.0 in its package metadata, so pip's
dependency resolver rejects these exact historical pins in a single install.
The embedded version reported by the final command is SUMO 1.25.0.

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
A single complete training episode was verified on each of Monaco and HZ
using the formal server environment. The Monaco checkpoint also completed
one frozen evaluation under the unified settings.

## Train

```bash
python -m experiments.unified.train --experiment full --scenario monaco_network_30 --seed 0 --output ../PMRL_results/unified_monaco_seed0
```

The single-scene budget is 180 episodes with 5-episode checkpoint intervals.
Each episode uses the registered start time and a 3600 s horizon. The controller
checks requests every 5 s, uses a minimum green of 15 s and a 5 s pairwise yellow
when losing green, and holds a commanded green until the next accepted change.
The simulator backend is libsumo. The Monaco route is the server's formal input.
Its provenance and licensing follow the existing [Monaco scenario notice](../../THIRD_PARTY_NOTICES.md)
and [license](../../scenarios/monaco_network_30/LICENSE).

The training CLI lists the Full and six server ablation configurations.
The server used `independent_group_scoring` for its scoring intervention.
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
It applies the same execution adapter as unified training, with 5 s request
intervals, a 15 s minimum green, 5 s pairwise yellow, and phase locking.

### Checkpoint and seed selection

For a new unified evaluation using the main server batch's sampling plan,
evaluate the last five available periodic checkpoints from each training
run. Use the training seed as the traffic seed. For PMRL-ZS, evaluate
episodes 130, 135, 140, 145, and 150 for each of the three training seeds on
HZ, Ingo21, and Monaco, using each of the three traffic seeds. Average
checkpoint and traffic-seed repetitions within each training seed.

These rules describe checkpoint and seed selection. Record a fresh evaluation
manifest for results generated with the 5-second yellow protocol.
