# PMRL: Phase–Movement Relational Reinforcement Learning

**Phase–Movement Relational Reinforcement Learning for Adaptive Traffic Signal Control**

PMRL learns traffic signal control policies by explicitly connecting traffic demand to the movements served by each candidate phase. It combines movement states with phase-specific service roles, uses the joint context of served and unserved demand to guide grouped attention, and compares candidates relative to the current phase. Policy learning follows effective decision events and their actual execution durations.

This repository provides the PMRL implementation, five registered SUMO scenarios, and commands for training, ablation studies, direct evaluation on unseen scenarios, and optional warm-start adaptation. Baseline implementations and pretrained checkpoints are not included in this snapshot.

[Unified execution](#unified-execution-experiments) · [Installation](#installation) · [Quick start](#quick-start) · [Training](#training) · [Ablations](#ablations) · [Unseen scenarios](#unseen-scenarios) · [Evaluation](#evaluation) · [Metrics](#metrics-and-reporting)

## Unified execution experiments

The revised experiment workflow provides training and frozen evaluation for
PMRL, its ablations, and PMRL-ZS. Both entry points reuse the existing PMRL
implementation and apply the same signal execution settings. They check
requests every 5 seconds, enforce a 15-second minimum green, and use a
5-second pairwise yellow when a phase change terminates green. Commanded
phases are held until the next accepted change.

Follow the [unified execution guide](experiments/unified/README.md) to install
the tested dependencies, run a one-episode check, or start a full experiment.
The original entry points remain available in the sections below.

## Method overview

| Component | Purpose |
| --- | --- |
| Phase–movement relational modeling | Combine movement-level traffic states with each candidate's service roles. |
| Demand relationship learning | Use joint served–unserved context to guide attention within each demand group. |
| Relative candidate scoring | Compare legal candidates against the current phase, accounting for transition context. |
| Event-level PPO | Attribute traffic feedback to effective decisions and account for their durations. |

The actor returns a **candidate index**, not a SUMO phase ID. The runtime maps `action_idx` to `candidate_phase_ids[action_idx]` before dispatching the request under the native signal constraints.

## Repository structure

```text
PMRL/
├── experiments/
│   ├── train.py              # Full model, joint training, and ablations
│   ├── evaluate.py           # Independent evaluation and aggregation
│   ├── short_train.py        # Warm-start adaptation
│   ├── ablations/            # Component interventions
│   ├── training/             # Configuration, checkpoints, scenario isolation
│   └── unified/              # Unified training, frozen evaluation, and signal audit
├── formal_runtime/
│   ├── env/                  # SUMO backend, scenarios, and phase dispatch
│   ├── features/             # Traffic observations
│   ├── models/               # Actor, critic, and phase-state encoder
│   ├── training/             # Learning and execution constraints
│   ├── rewards/              # Traffic costs and rewards
│   ├── metrics/              # Episode metric computation
│   └── diagnostics/          # Runtime diagnostics
├── semantic_interface/       # Movement semantic adapter
├── metrics/                  # Auxiliary metric utilities
├── scenarios/                # SUMO network and demand assets
├── scripts/                  # Shared training and episode routines
├── requirements.txt
└── README.md
```

Use the modules in `experiments/` as the public entry points. Some internal names retain historical `CSARL` or version identifiers.

## Installation

Run all commands from the repository root, which contains `experiments/` and `requirements.txt`.

### 1. Create a Python environment

Use Python 3.10 as a starting environment. The dependency file pins NumPy to `1.24.4`, PyTorch to `2.4.1`, and pytest to `8.3.5`; pandas is unpinned. This snapshot does not define a tested platform/version matrix.

```bash
python -m venv .venv
```

Activate on Linux/macOS:

```bash
source .venv/bin/activate
```

Or on Windows PowerShell:

```powershell
.\.venv\Scripts\Activate.ps1
```

### 2. Install dependencies and SUMO

```bash
python -m pip install -r requirements.txt
python -m pip install --no-deps -r requirements-sumo.txt
```

The experiment entry points use **libsumo**. The established server training
environment was checked on 2026-10-19: `libsumo.getVersion()` reports **SUMO
1.25.0**. Its installed packages are pinned in
[`requirements-sumo.txt`](requirements-sumo.txt): libsumo `1.25.0`, with
eclipse-sumo, traci, and sumolib at `1.24.0`. The backend uses the simulator
embedded in libsumo; a standalone `sumo` executable or `SUMO_HOME` may refer to a
different installation and does not identify this backend's effective version.
The SUMO packages are installed separately with `--no-deps` because libsumo
1.25.0 declares traci >=1.25.0, while the observed environment uses traci
1.24.0. The import and version checks below verify which modules are available.

The same server environment reports Python `3.8.20`, PyTorch `2.4.1`, and NumPy
`1.24.4`. This is an observed runtime record, not a complete compatibility matrix
or a version assertion for every historical experiment. Official installation
options are documented by [SUMO](https://sumo.dlr.de/docs/Downloads.php).

For a standalone SUMO installation, set `SUMO_HOME` to the installation directory and add its `bin/` directory to `PATH`. See the [libsumo setup instructions](https://sumo.dlr.de/docs/Libsumo.html).

### 3. Check the environment

```bash
python -c "import numpy, pandas, torch, libsumo, traci, sumolib; print('Dependency imports OK')"
python -c "from formal_runtime.env.sumo_backend import prepare_runtime_for_backend; prepare_runtime_for_backend('libsumo'); import libsumo; print(libsumo.getVersion())"
python -m experiments.train --help
python -m experiments.evaluate --help
```

## Quick start

Train for one episode, then evaluate the resulting checkpoint:

```bash
python -m experiments.train --scenario external_gesa_ingolstadt21 --seed 0 --episodes 1 --checkpoint-interval 0 --output ../PMRL_results/quickstart_seed0

python -m experiments.evaluate --checkpoint ../PMRL_results/quickstart_seed0/last_checkpoint.pt --scenario external_gesa_ingolstadt21 --min-green-seconds 15 --sumo-seed-offset 0 --output ../PMRL_results/quickstart_seed0/evaluation
```

One episode runs the scenario horizon; this is a workflow check, not a performance benchmark. Training requires a **new output directory**, so change `--output` before repeating a run.

The evaluation command explicitly sets its control and seed options to match the training settings. Standalone evaluation otherwise defaults to a 10-second minimum-green lower bound and a SUMO seed offset of 10000, while training uses a 15-second lower bound and the run seed directly. Native phase constraints may impose longer minimum durations.

## Scenarios

Use the exact identifier in `--scenario`:

| Paper name | Command-line identifier | Recorded provenance |
| --- | --- | --- |
| HZ | `external_maclight_hangzhou_4x4_gudang_18041610_1h` | TSCC Gudang; CityFlow-to-SUMO conversion using LibSignal |
| Ingo21 | `external_gesa_ingolstadt21` | GESA / RESCO |
| Cologne | `external_gesa_cologne8` | GESA / RESCO |
| Grid | `grid_network_5_5` | Synthetic grid included in this package |
| Monaco | `monaco_network_30` | Monaco network included in this package |

Definitions are in [`scenario_registry.py`](formal_runtime/env/scenario_registry.py). Directory identifiers such as `monaco_network_30` are asset names, not statements about the number of controlled intersections. Keep network, route, configuration, and additional files together.

## Training

### Single-scenario training

```bash
python -m experiments.train --experiment full --scenario external_gesa_ingolstadt21 --seed 0 --episodes 100 --checkpoint-interval 10 --output ../PMRL_results/ingo21_seed0
```

Repeat with separate model seeds, such as `0`, `1`, and `2`, and separate output directories to obtain independently trained policies. Example episode budgets documented for this code snapshot are:

| HZ | Ingo21 | Cologne | Grid | Monaco |
| --- | --- | --- | --- | --- |
| 150 | 100 | 100 | 160 | 100 |

`full` is the default experiment. Single-scenario and ablation runs accept one scenario. Shared learning settings are in [`config.py`](experiments/training/config.py); entry-point overrides are in [`train.py`](experiments/train.py). Each run saves the effective settings in `run_config.json`.

### Joint training

```bash
python -m experiments.train --experiment joint_phase_state --scenario grid_network_5_5 --scenario external_gesa_cologne8 --seed 0 --episodes 150 --checkpoint-interval 10 --output ../PMRL_results/joint_grid_cologne_seed0
```

Repeat `--scenario` for at least two distinct training scenarios. `joint_phase_state` enables the unified phase-state encoder and uses one shared episode budget for the run.

### Common options

| Option | Behavior |
| --- | --- |
| `--experiment` | Model configuration; default: `full`. |
| `--scenario` | Registered scenario; repeat only for joint training. |
| `--seed` | Required nonnegative training seed. |
| `--episodes` | Required positive episode count. |
| `--checkpoint-interval` | Save every N episodes; default: `20`; `0` saves only the final checkpoint. |
| `--output` | Explicit new run directory. |
| `--result-root` | Root for automatic output placement; default: sibling `PMRL_results/`. |

Training saves final and periodic weights. It does not run evaluation, select an evaluation-best checkpoint, or roll back parameters based on evaluation scores.

## Ablations

The six paper variants map to command-line configurations as follows:

| Paper label | `--experiment` | Intervention |
| --- | --- | --- |
| PMRL | `full` | Complete model. |
| w/o-AA | `without_attention` | Replace within-group attention with uniform aggregation. |
| w/o-GR | `without_grouping` | Remove served–unserved grouping and use ungrouped attention. |
| w/o-RE | `without_role_embedding` | Remove service-role embeddings. |
| w/o-RS | `without_relative_scoring` | Score candidates independently of the current-phase reference. |
| w/o-EOE | `without_effective_event` | Replace effective-event learning with step-based learning. |
| w/o-JQ | `without_joint_query` | Build queries from each group's own demand context. |

For example:

```bash
python -m experiments.train --experiment without_joint_query --scenario external_gesa_ingolstadt21 --seed 0 --episodes 100 --checkpoint-interval 10 --output ../PMRL_results/ingo21_wo_jq_seed0
```

Use the same episode budget, model seeds, checkpoint selection, and evaluation settings for the full model and its variants. Additional exploratory configurations are listed by `python -m experiments.train --help`; they are separate from the six paper ablations.

## Unseen scenarios

### Direct evaluation without adaptation

After the Grid + Cologne joint-training example, evaluate on the three held-out networks:

```bash
python -m experiments.evaluate --checkpoint ../PMRL_results/joint_grid_cologne_seed0/last_checkpoint.pt --scenario external_maclight_hangzhou_4x4_gudang_18041610_1h --scenario external_gesa_ingolstadt21 --scenario monaco_network_30 --min-green-seconds 15 --sumo-seed-offset 0 --output ../PMRL_results/joint_grid_cologne_seed0/zero_shot
```

This workflow loads a fixed policy and makes no target-scenario updates. Repeat joint training with independent model seeds for cross-seed reporting.

### Optional warm-start adaptation

```bash
python -m experiments.short_train --checkpoint ../PMRL_results/joint_grid_cologne_seed0/last_checkpoint.pt --scenario external_gesa_ingolstadt21 --episodes 25 --output ../PMRL_results/short_ingo21_seed0
```

Short training restores the actor, critic, and optimizer states and retains the source model configuration. The seed defaults to the source model seed; a conflicting `--seed` is rejected. Adaptation updates the policy on the target network and must be reported separately from direct evaluation. The source checkpoint is preserved.

## Evaluation

The evaluator reconstructs the model from checkpoint metadata and parameter structure, selects actions greedily, and checks that evaluation leaves the actor parameters and source checkpoint files unchanged.

### Select checkpoints explicitly

The following example evaluates five fixed late-training checkpoints from the 100-episode run above:

```bash
python -m experiments.evaluate --checkpoint ../PMRL_results/ingo21_seed0/periodic_checkpoints/checkpoint_ep060.pt --checkpoint ../PMRL_results/ingo21_seed0/periodic_checkpoints/checkpoint_ep070.pt --checkpoint ../PMRL_results/ingo21_seed0/periodic_checkpoints/checkpoint_ep080.pt --checkpoint ../PMRL_results/ingo21_seed0/periodic_checkpoints/checkpoint_ep090.pt --checkpoint ../PMRL_results/ingo21_seed0/periodic_checkpoints/checkpoint_ep100.pt --scenario external_gesa_ingolstadt21 --min-green-seconds 15 --sumo-seed-offset 0 --output ../PMRL_results/ingo21_seed0/late_evaluation
```

Episodes 60–100 are an explicit selection example, not a verified checkpoint list for the paper tables. Reproducing a table also requires its original checkpoint window, simulator version, scenario files, and evaluation settings. Passing every periodic checkpoint would average a different training interval.

Repeat `--checkpoint` to combine selected checkpoints from independently trained model seeds. For equal model configurations and source training-scenario sets, the evaluator groups them by target scenario and model seed before aggregation.

### Model seeds and evaluation seeds

`--seed` in the evaluator controls the simulation seed, not model initialization. For example, appending `--seed 0 --seed 1 --seed 2` evaluates each checkpoint under three simulation seeds; it does not create three independently trained models. When omitted, the evaluation seed defaults to each checkpoint's model seed. The actual SUMO seed is the evaluation seed plus `--sumo-seed-offset`.

| Option | Behavior |
| --- | --- |
| `--checkpoint` | Required; repeat paths or use a quoted wildcard. |
| `--scenario` | Required; repeat for distinct target scenarios. |
| `--seed` | Repeat for multiple simulation seeds. |
| `--min-green-seconds` | Control minimum-green lower bound; default: `10`. |
| `--sumo-seed-offset` | Offset added to the evaluation seed; default: `10000`. |
| `--model-seed` | Supply a model seed for one checkpoint lacking seed metadata. |
| `--output` | Default: `evaluation/` beside the first checkpoint. |
| `--label` | Output filename prefix; existing prefixes are rejected. |

The examples use `--min-green-seconds 15 --sumo-seed-offset 0` to make those settings explicit. Use the settings of the experiment being reproduced when they differ.

## Metrics and reporting

The active metric profile is `baseline_portable_sumo_att_as_aq_awt_v1`.

| Paper metric | Output field | Definition |
| --- | --- | --- |
| ATT ↓ | `average_travel_time` | Mean duration of completed trips, in seconds. |
| AWT ↓ | `average_waiting_time` | Mean SUMO `waitingTime` of completed trips, in seconds. |
| AS ↑ | `average_speed` | Mean per-trip route length / duration over completed trips, in m/s. |
| Throughput ↑ | `throughput` | Number of completed trips within the simulation horizon. |
| CR ↑ | `completion_rate` | Completed / observed tripinfo records, including unfinished trips. Stored as a fraction; multiply by 100 for a percentage. |
| AQL ↓ | `average_queue_length` | Time-weighted mean halted-vehicle count per controlled incoming lane, including lanes with zero halted vehicles. |

The SUMO backend requests unfinished trip records. Vehicles that have not departed are not included in the tripinfo denominator. ATT, AWT, and AS exclude unfinished trips and should be interpreted alongside completion and queuing metrics.

Definitions are implemented in [`sumo_episode_metrics.py`](formal_runtime/metrics/sumo_episode_metrics.py), with field normalization in [`official_episode_metrics.py`](formal_runtime/metrics/official_episode_metrics.py).

**Aggregation follows the model seed:**

1. Average valid metric values across the selected checkpoints and evaluation repetitions within each model seed.
2. Calculate the mean and sample standard deviation across the resulting seed-level means.
3. Report the checkpoint window, number of model seeds, evaluation seeds, minimum-green setting, and seed offset with the result.

A single model seed has no sample standard deviation; the summary stores `null`. Invalid or non-finite metric values are excluded. The main paper tables use three model seeds and five late-training checkpoints per seed; the unseen-scenario study uses three evaluations per training seed. The examples above illustrate the interface, not a complete archived reproduction of those tables.

## Outputs

With an explicit `--output`, training writes:

```text
run_directory/
├── run_config.json
├── scenario_manifest.json
├── train_metrics.csv
├── episode_metrics.csv
├── progress.csv
├── last_checkpoint.pt
├── periodic_checkpoints/      # When checkpoint-interval > 0
└── RUN_COMPLETED.json         # Written on successful completion
```

Without `--output`, runs are organized under the sibling `PMRL_results/` directory using the existing Chinese folder names for training, joint training, ablations, and short training. Each run uses temporary scenario copies to isolate generated outputs and records source hashes in the scenario manifest.

Evaluation writes `<label>_metrics.csv`, `<label>_episodes.csv`, `<label>_summary.json`, `<label>_manifest.json`, and `<label>_scenarios.json`. The summary contains per-seed means and cross-seed aggregates; the manifest records evaluation settings and completion status. Preserve these files together with the code revision, dependency versions, and checkpoints when reporting results.

## Troubleshooting

| Problem | Resolution |
| --- | --- |
| `No module named experiments` | Run the commands from the repository root. |
| libsumo cannot be imported | Check the active environment, native binding compatibility, and SUMO setup. |
| Training output already exists | Choose a new `--output` directory. |
| No checkpoints match | Check the actual filenames and quote wildcard paths. |
| Checkpoint seed cannot be inferred | Evaluate one checkpoint with `--model-seed`. |
| Short-training seed is rejected | Omit `--seed` or retain the source model seed. |
| Evaluation results differ | Compare checkpoint selection, scenario files, SUMO versions, simulation seeds, minimum-green settings, and seed offsets. |

## Paper and attribution

This repository accompanies *Phase-Movement Relational Reinforcement Learning for Adaptive Traffic Signal Control*.

PMRL uses [SUMO](https://sumo.dlr.de/) and [PyTorch](https://pytorch.org/).
Cologne and Ingo21 are obtained from GESA / RESCO, and Monaco is adapted from MoST.
HZ uses the [TSCC Gudang dataset](https://github.com/traffic-signal-control/sample-code/tree/master/data/hangzhou_4x4_gudang_18041610_1h), converted from CityFlow to SUMO using [LibSignal](https://github.com/DaRL-LibSignal/LibSignal).

Original PMRL code and documentation are released under the [MIT License](LICENSE).
For scenario sources and licenses, see [Third-party notices](THIRD_PARTY_NOTICES.md).
