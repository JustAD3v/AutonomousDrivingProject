# Autonomous Driving Project

This project trains and evaluates reinforcement-learning agents in the
environments of `highway-env` (`highway-fast-v0` by default, selectable with
`--env`). The command-line entry point is `src/main.py`; `src/run_tests.py`
replays a fixed set of scenarios for regression checking, and `GUI.py` is a
graphical launcher for both.

## Quick start

The graphical interface works the same way as the `src/main.py` commands described below, so no command-line knowledge is needed.

From the repository root (the directory containing `GUI.py` and `src/`):

```powershell
pip install -r requirements.txt
python GUI.py
```

Then pick the **Train** tab to train a model, or the **Evaluate** tab to load an
existing model from `tests/models` and watch it drive.

Existing pretrained models and their corresponding configuration files can be found in `tests/configs` and `tests/models` folders.

All commands in this README, GUI included, must be run from the repository root.

## Project structure

```mermaid
graph TD
    MAIN["main.py - Selects operation and model type"]
    MODE{"Train?"}
    MAIN --> MODE

    subgraph TRAIN["Training flow"]
        CONFIG["TrainConfig / TrainConfigBuilder - Training parameters"]
        SWEEP["TrainConfigSweep + TrainSweep - One run per parameter combination"]
        ENVFACTORY["EnvFactory - Builds the environment from the config"]
        NETWORKS["NetworkFactory - Builds model networks"]
        POLICY["Policy - Chooses actions"]
        FACTORY["TrainerFactory - Creates trainer (wrapped in TrainerWrapper)"]
        ALGORITHM["Trainer implementation: DQN, PPO, WOCA-R DQN, WOCA-R PPO, SB3 DQN, SB3 PPO"]
        LEARN["Train model"]

        CONFIG --> FACTORY
        CONFIG -.->|--sweep| SWEEP
        SWEEP -.-> FACTORY
        ENVFACTORY --> FACTORY
        NETWORKS --> FACTORY
        POLICY --> FACTORY
        FACTORY --> ALGORITHM
        ALGORITHM --> LEARN
        LEARN --> TRAINRESULT["TrainResult - Returns and timings"]
    end

    subgraph EVALUATE["Evaluation flow"]
        LOAD["Load model and select matching policy"]
        EVALUATOR["Evaluator"]
        EVAL_ENV["Environment from EnvFactory (discrete or continuous actions)"]
        OPTIONS["Optional adversarial perturbation (FGSM or random) and rendering"]
        RESULTS["Episode results"]

        LOAD --> EVALUATOR
        EVAL_ENV --> EVALUATOR
        OPTIONS -.-> EVALUATOR
        EVALUATOR --> RESULTS
    end

    MODE -->|Yes| CONFIG
    MODE -->|No| LOAD
    LEARN --> SAVE["Save network file: ./models"]
    SAVE -.->|Load for evaluation| LOAD
```

Source layout:

| Directory           | Content                                                                    |
| ------------------- | -------------------------------------------------------------------------- |
| `src/Trainers/`     | Trainers (`DQNTrainer`, `PPOTrainer`, `WocaRDQN`, `WocaRPPO`), buffers, `TrainConfig`, `TrainConfigSweep`, `TrainSweep`, `TrainerFactory`, `TrainerWrapper` |
| `src/Networks/`     | Networks (`StateOnlyNN`, `ActorNetwork`, `CriticNetwork`, `WocaPPONN`) and `NetworkFactory` |
| `src/Policies/`     | `CustomPolicy` (value-based) and `PPOPolicy` (discrete or continuous)      |
| `src/Adversarial/`  | Observation attacks: `FGSMAdversarial`, `RandomAdversarial`, `NeutralAdversarial` |
| `src/Environments/` | `CustomHighwayEnv` (registered as `custom-highway-v0`), `CustomVehicle` and `EnvWrapper` (per-environment success condition) |
| `src/Evaluator/`    | `Evaluator` and `EvalResult`                                               |
| `src/Utils/`        | `EnvFactory`, `Results`, `Timer`                                           |
| `src/run_tests.py`  | Test framework: trains and evaluates the scenarios of `tests/configs/` and compares them to reference success rates |
| `GUI.py`, `ui/`     | Graphical launcher (PyQt6): tabs that build and run a `main.py` command |

## Setup

Use Python and install the dependencies from the repository root:

```powershell
pip install -r requirements.txt
```

The requirements file is a pinned environment snapshot; GPU
support and availability of every pinned package can depend on your platform (especially GPU support for pytorch).

## Command line

Run these commands from the repository root. Training is enabled with
`--train`; without it, the program loads a model and evaluates it for 100
episodes.

### Train a model

```powershell
py src/main.py --train --model_type dqn
```

The supported `--model_type` values are:

| Value       | Trainer / model                        |
| ----------- | -------------------------------------- |
| `dqn`       | Project's custom DQN                   |
| `wocar_dqn` | Robust WOCA-R DQN                      |
| `ppo`       | Project's PPO implementation           |
| `wocar_ppo` | Robust WOCA-R PPO                      |
| `sb3_dqn`   | Stable-Baselines3 DQN                  |
| `sb3-ppo`   | Stable-Baselines3 PPO (vectorized envs)|

Examples:

```powershell
python src/main.py --train --model_type ppo --net_file models\ppo-agent.pt
python src/main.py --train --model_type wocar_ppo --net_file models\wocar-ppo-agent.pt
python src/main.py --train --model_type sb3-ppo --net_file models\sb3-ppo-agent.zip
```

Custom DQN, WOCA-R, and PPO checkpoints are saved as PyTorch network weights
(the actor network for the PPO variants, the robust network for the WOCA-R
ones). Stable-Baselines3 saves its model in its own archive format and also
writes its best model and evaluation logs to `./logs/`. Choose a separate
`--net_file` when you do not want to overwrite the default
`models/targetNetwork_trained` checkpoint.

Training parameters are initialized in `src/main.py` through
`TrainConfigBuilder`. An optional JSON file can override `TrainConfig` values:

```powershell
python src/main.py --train --model_type dqn --config path/to/config.json
```

For example, a config file can contain:

```json
{
  "iterations": 500,
  "learning_rate": 0.0005,
  "seed": 123
}
```

The configured `learning_rate` is applied to every network built by
`NetworkFactory`, and the network input/output sizes are derived from the
environment (observation size, discrete action count, or action dimension in
continuous mode) instead of being hardcoded.

Besides the PPO and WOCA-R parameters already present, the WOCA-R PPO
continuous path reads these `TrainConfig` fields:

| Field                   | Meaning                                                                 |
| ----------------------- | ----------------------------------------------------------------------- |
| `woca_update_epochs`    | Passes of the worst-case network over a collected batch.                |
| `woca_baseline_samples` | Actions sampled per state for the Monte-Carlo weighted baseline of the continuous worst-case advantage. |
| `log_std_min`           | Floor of the continuous actor's log standard deviation, i.e. a sigma floor of `exp(log_std_min)`. |

#### Environment

`--env` selects the `highway-env` environment id to train or evaluate in; it
overrides `env_name` from the config file (default `highway-fast-v0`):

```powershell
python src/main.py --train --model_type ppo --env merge-v1
```

`EnvFactory` wraps every environment in `EnvWrapper`, which adds a
`success` entry to the `info` dict so the evaluator counts successes the same
way for all environments. The condition depends on the environment:

| Environment      | Success                                                       |
| ---------------- | ------------------------------------------------------------- |
| `merge-v1`       | ego vehicle past `x = 370` without crashing                   |
| others           | episode truncated, i.e. survived until the time limit         |

Note that the configured `env_config` is passed to whichever environment is
selected, so values that only exist for the highway scenarios (such as
`lanes_count`) may be ignored or rejected by another environment.

#### Continuous actions (PPO)

`--continuous` switches the PPO trainers and the evaluator to the
`ContinuousAction` space of `highway-env`. It sets `ppo_continuous` on the
config, which makes `EnvFactory` build a continuous environment and
`NetworkFactory` build a Gaussian actor:

```powershell
python src/main.py --train --model_type ppo --continuous --net_file models\ppo-continuous.pt
python src/main.py --model_type ppo --continuous --net_file models\ppo-continuous.pt
```

Use the same flag for training and evaluation: a checkpoint trained in
continuous mode does not load into the discrete actor.

#### Parallel sample collection (PPO)

The project's PPO collects its rollout buffer either sequentially or in
several worker processes. `--parallel` (training only) enables the parallel
path, which splits `buffer_size` over `ppo_nworkers` processes
(the worker count is rounded down to a divisor of `buffer_size`):

```powershell
python src/main.py --train --model_type ppo --parallel
```

Each worker builds its own environment from the same config, so collection
stays identical to the sequential path.

### Train in a container

Training can run inside a Docker container, which avoids installing the
dependencies locally. The image is CPU-only (see `Dockerfile` and
`container-requirements.txt`), so it is meant for training, not for rendering
or evaluating with a window.

`docker-compose.yaml` defines a single `train` service with two mounts:

- `./models` is mounted read-write, so checkpoints and training curves written
  by the container stay on the host;
- `./src` is mounted read-only, so changing the code does not need an image
  rebuild.

Build the image once:

```powershell
docker compose build
```

Then use the shortcut script for your shell, which forwards every argument to
`src/main.py` and adds `--container`:

```powershell
./train.ps1 --train --model_type ppo --parallel
```

```bash
./train.sh --train --model_type ppo --parallel
```

Both are equivalent to:

```powershell
docker compose run --rm train python src/main.py --container --train --model_type ppo --parallel
```

`--container` only changes how the results are reported: the training curves
are saved next to the checkpoint as `<net_file>_curves.png` instead of being
shown in a window, since a container has no display. Write the checkpoint
under `models/` (the default) so that both it and the curves land on the host.

### Parameter sweeps

A sweep trains the same model several times, once per combination of the
parameters you vary, and keeps one result per run. It is built from two
classes:

- `TrainConfigSweep` takes a base `TrainConfig` and records the parameters to
  vary. `vary(name, values)` adds one parameter (the name must exist on
  `TrainConfig`), and `seeds(n)` is a shortcut that varies `seed` over `n`
  random seeds (or over an explicit list). `configs()` yields the cartesian
  product of all varied values as `(overrides, config)` pairs.
- `TrainSweep` runs them: for each point it builds a trainer with
  `TrainerFactory`, calls `learn()`, names the result after the run's
  overrides, optionally saves the model, and returns the list of
  `(overrides, config, result)` tuples.

The sweep is launched with `--train --sweep`, and `--model_dir` sets the
existing directory where one checkpoint per run is written (default
`./models`):

```powershell
python src/main.py --train --sweep --model_type ppo --model_dir models
```

Each file is named after the sweep name, the model type, the run's overrides
and its index, for example
`eps-sweep_ppo_attack_budget-0.05_seed-1234567890_3.pt`.

The sweep itself is defined in `src/main.py`; edit that call to choose what to
vary. The current one sweeps the attack budget over two seeds (6 runs):

```python
sweep = TrainConfigSweep(train_config).vary("attack_budget", [0.0, 0.05, 0.1]).seeds(2)
runs = TrainSweep(sweep, trainer_type=MODEL_TYPE, model_dir=MODEL_DIR, name="eps-sweep").run()
```

Any other `TrainConfig` field can be varied the same way, and calls chain:

```python
sweep = (
    TrainConfigSweep(train_config)
    .vary("learning_rate", [1e-4, 5e-4])
    .vary("ppo_clip_epsilon", [0.1, 0.2])
    .seeds([1, 2, 3])
)
```

Note that the sweep is still an experimental feature: the number of runs is
the product of all varied lists, so keep the lists and `iterations` small
before launching a long sweep.

### Evaluate a model

Evaluation is the default mode. Use the same model type and checkpoint path
that were used when training:

```powershell
python src/main.py --model_type dqn --net_file models\targetNetwork_trained
python src/main.py --model_type ppo --net_file models\ppo-agent.pt
python src/main.py --model_type sb3_dqn --net_file models\sb3-agent.zip
```

By default the evaluator runs without a rendered window and reports success,
crash, and action counts. To display the environment, add `--render_human`;
`--render_delay` sets a delay in seconds between simulation steps:

```powershell
python src/main.py --model_type dqn --net_file models\targetNetwork_trained --render_human --render_delay 0.05
```

To evaluate with an adversarial perturbation of the observations, add
`--adversarial`. `--attack_type` selects the attack (`fgsm`, the default, or
`random`) and `--attack_bound` sets its perturbation bound (default `0.2`):

```powershell
python src/main.py --model_type dqn --net_file models\targetNetwork_trained --adversarial --attack_bound 0.1
python src/main.py --model_type dqn --net_file models\targetNetwork_trained --adversarial --attack_type random
```

`--attack_bound` is not an absolute perturbation size: it is a fraction of the
range of each observation feature. Both attacks read those ranges from the
evaluated environment (its observation `features` and `features_range`) and
scale the perturbation of a feature by `attack_bound * half_range_feature`.
Features the environment normalizes are mapped to `[-1, 1]`, so their half-range
is `1`; features it leaves unnormalized keep their own range (`presence` lives in
`[0, 1]`, half-range `0.5`). The bound is therefore fixed, but relative to the
range of every feature, so a given `--attack_bound` perturbs features of
different scales (positions, speeds, ...) by a comparable proportion instead of
overwhelming the small ones.

### Reproducible test runs

`src/run_tests.py` is a small test framework used to check that a change does
not degrade the agents. It trains one checkpoint per scenario, then
evaluates it under several attack variants and compares each success rate to a
reference value recorded in the script.

Each scenario is a `(model_type, config file, evaluation variants, reference
success rates)` entry of the `SCENARIOS` dict at the top of the script. The
config files live in `tests/configs/`:

| Scenario group                             | Content                                                     |
| ------------------------------------------ | ----------------------------------------------------------- |
| `dqn`, `sb3_dqn`, `wocar_dqn`              | Value-based agents on the default highway environment        |
| `ppo`, `sb3_ppo`, `wocar_ppo`              | PPO agents on the default highway environment                |
| `ppo_continuous`, `wocar_ppo_continuous`   | The same PPO agents in continuous mode                       |
| `ppo_<env>`, `wocar_ppo_<env>`             | One pair per environment (`highway`, `merge`, `two_way`)     |

Use `--list` for the current list with model type, config and variants.

An evaluation variant is a `(name, attack, attack_bound)` entry: `clean`,
`fgsm_5`, `fgsm_10`, `fgsm_50`, `random_10` and `random_80`, the number being the
`attack_bound` in percent. Variants are evaluated in parallel processes. A
scenario is reported as `DRIFT` when a
success rate moves further than `TOLERANCE` (0.10) from its reference, `NEW` when
no reference is recorded yet, and `OK` otherwise. Checkpoints go to
`tests/models/`, and a JSON report to `tests/results/<timestamp>.json`.

Scenarios whose model type is in `CONTAINER_MODEL_TYPES` (`ppo`, `wocar_ppo` and
`sb3-ppo`) are trained through `docker compose run train` instead of
in-process, so the container image must be built first (see
[Train in a container](#train-in-a-container)).

```powershell
python src/run_tests.py --list
python src/run_tests.py
python src/run_tests.py --only ppo ppo_continuous
python src/run_tests.py --exclude wocar_dqn --skip-train
python src/run_tests.py --skip-train --only-attack clean fgsm_10 --episodes 50
```

| Option                     | Description                                                                  |
| -------------------------- | ---------------------------------------------------------------------------- |
| `--list`                   | List the scenarios (name, model type, config, variants) and exit.             |
| `--only NAME [NAME ...]`   | Run only these scenarios (default: all).                                     |
| `--exclude NAME [NAME ...]`| Skip these scenarios.                                                        |
| `--only-attack NAME [...]` | Run only these evaluation variants of the selected scenarios.                |
| `--seeds SEED [SEED ...]`  | Run every selected scenario once per seed, overriding the seed of its config.|
| `--skip-train`             | Reuse the checkpoints already in `tests/models/` instead of training.        |
| `--workers INTEGER`        | Number of parallel evaluation workers (default: one per scenario variant).   |
| `--episodes INTEGER`       | Evaluation episodes per variant (default: 100).                              |
| `--out PATH`               | Where to write the result file (default `tests/results/<timestamp>.json`).   |

### Available options

| Option                                 | Description                                                    |
| -------------------------------------- | -------------------------------------------------------------- |
| `--train`                              | Train and save a model instead of evaluating one.              |
| `--model_type {dqn,sb3_dqn,wocar_dqn,ppo,wocar_ppo,sb3-ppo}` | Select the training/evaluation model. Defaults to `dqn`. |
| `--env ENV_ID`                         | Environment id to train or evaluate in, overriding the config (default `highway-fast-v0`). |
| `--net_file PATH`                      | Checkpoint path to load for evaluation or save after training. |
| `--model_dir PATH`                     | Directory where a sweep saves one model per run (default `./models`). Only used with `--sweep`. |
| `--config PATH`                        | JSON file containing training configuration overrides.         |
| `--seed INTEGER`                       | Set the training/evaluation seed.                              |
| `--continuous`                         | Use the continuous action space (PPO only), for training and evaluation. |
| `--sweep`                              | Run the parameter sweep defined in `main.py` instead of a single training run (experimental). |
| `--parallel`                           | Collect PPO samples in parallel worker processes (training only). |
| `--container`                          | Container mode (training only): save the training curves next to the checkpoint instead of showing them in a window. |
| `--render_human`                       | Render the environment during evaluation.                      |
| `--render_delay SECONDS`               | Delay between evaluation steps.                                |
| `--adversarial`                        | Enable adversarial perturbations during evaluation.            |
| `--attack_type {fgsm,random}`          | Select the adversarial attack. Defaults to `fgsm`.             |
| `--attack_bound FLOAT`                 | Set the adversarial perturbation bound.                        |

## Graphical interface

`GUI.py` is a PyQt6 front end for the same entry point: it builds a
`src/main.py` command from the options you select, runs it, and shows its output
in a terminal panel.

```powershell
python GUI.py
```

It has four tabs:

- **Train** — model type, config file, checkpoint or sweep directory, seed,
  continuous and parallel options;
- **Evaluate** — model type, config file, checkpoint, seed, rendering and the
  adversarial options;
- **Config** — builds a `TrainConfig` JSON override file from a form and saves
  it, so it can be reused by both other tabs and the command line;
- **Help** — a short description of the options.

The GUI only assembles command lines, so everything it does is also available
from the command line described above.
