# Training agents

[README](../README.md) · [The environment](environment.md) · [Videos and figures](visualisation.md) · **Training agents**

![A trained agent from four different starts](media/training/episodes.gif)

`baselines/` holds single-file training scripts: DQN and PPO (from PureJaxRL) and PQN (from purejaxql). They show how to use the environment and confirm that it can be learned. They are not part of the package, so run them from a clone of the repository, after `uv sync` (or `uv sync --extra cuda`). They are meant for a GPU, and are slow on a CPU.

| File | What it is for |
| --- | --- |
| `dqn.py`, `ppo.py`, `pqn.py` | **train** an agent, in JAX |
| `sb3_dqn.py` | **train** with Stable-Baselines3's DQN, in PyTorch, for comparison |
| `enjoy.py` | **look** at one trained agent: videos and plots |
| `results.py` | **compare** several runs: a figure and a table |
| `run_all.sh` | do all the training and comparing in one go |
| `common.py` | what the scripts share; not run on its own |

## Training

```bash
uv run python -m baselines.dqn --task blue --out runs/dqn_blue
uv run python -m baselines.ppo --task "blue & ~square" --slip-prob 0.1 --out runs/ppo_blue_not_square
uv run python -m baselines.pqn --task blue --num-seeds 4 --out runs/pqn_blue
uv run python -m baselines.dqn --help
```

- Every setting in a script's `CONFIG` is also an option, so `TOTAL_TIMESTEPS` is `--total-timesteps`.
- By default the objects are where the papers had them and the agent starts at random. `--fixed-objects false` puts the objects at random too.
- `--num-seeds N` trains N seeds at once, into `seed_0`, `seed_1` and so on.
- `--no-figures` skips the images.

Each run saves:

| File | Contents |
| --- | --- |
| `config.json` | the settings |
| `params.msgpack` | the network's weights |
| `history.npz` | the learning curve, against steps and time |
| `eval.json` | a greedy evaluation over 1,000 episodes, and the training time |
| `episode.npz`, `trajectory.png` | a recorded greedy episode, and its path |
| `values.npz`, `values.png` | the value of each cell |

## Looking at a trained agent

```bash
uv run python -m baselines.enjoy runs/dqn_blue
uv run python -m baselines.enjoy runs/pqn_blue/seed_0 --episodes 8 --no-videos
uv run python -m baselines.enjoy --help
```

This writes, into the run's `enjoy` folder, a video and a trajectory still of several greedy episodes, the same with all of them together, the value function and the learning curve. The pictures below, and the one at the top of this page, show a PQN agent trained on "blue" for 300k steps:

| The paths of four episodes | The learned value function |
| --- | --- |
| ![Four paths on one board](media/training/trajectories.png) | ![The learned value function](media/training/values.png) |

## Comparing runs

`baselines.results` draws the learning curves of several runs on one figure, against environment steps and against training time, with the range over seeds. It also prints a table of their evaluations and training times:

```bash
uv run python -m baselines.results runs/dqn_blue runs/pqn_blue --out comparison.png
```

Training times include compiling. Seeds trained together with `--num-seeds` share one time, which covers all of them.

## Results

These come from `run_all.sh` on an RTX 2080 Ti, with three seeds for each method, trained one at a time. After training, each seed plays 1,000 greedy episodes of at most 100 steps. The numbers are means over the seeds.

| Setting | Steps | | PQN | PPO | DQN |
| --- | --- | --- | --- | --- | --- |
| Blue | 300k | success | 100% | 99.0% | 100% |
| | | episode length | 5.2 | 7.9 | 5.2 |
| Blue AND NOT square | 300k | success | 100% | 98.5% | 100% |
| | | episode length | 7.9 | 7.7 | 7.9 |
| Purple OR circle | 300k | success | 100% | 100% | 100% |
| | | episode length | 3.7 | 4.8 | 3.7 |
| Blue, slipping with probability 0.1 | 300k | success | 100% | 99.0% | 100% |
| | | episode length | 6.0 | 9.0 | 5.9 |
| Blue, objects in random places | 2M | success | 100% | 53.1% | 99.9% |
| | | episode length | 5.1 | 5.0 | 5.1 |
| **Training time per seed** | 300k | | about 20 s | about 32 s | about 4.5 min |
| | 2M | | 1m 56s | 3m 24s | 31m 03s |

The episode length counts only the episodes that ended.

- **PQN** is the one to start with: it did as well as DQN in every setting, and trained 13 to 16 times faster.
- **PPO** is less reliable here. On "blue" each seed learned to fetch the same blue object every time (one the square, two the circle), even when the other was closer. With the objects in random places its seeds reached 24.9%, 35.0% and 99.3%; in the two poor ones, most greedy episodes never ended.

The figures show the mean and the range over seeds. The success rates in them are of the episodes that ended during training, with exploration, so they can differ from the table.

![Learning curves on blue](media/training/blue.png)

![Learning curves with the objects in random places](media/training/random_layout.png)

The other settings: [blue AND NOT square](media/training/blue_not_square.png), [purple OR circle](media/training/purple_or_circle.png), [slipping](media/training/slip.png).

### JAX against PyTorch

The same DQN, with the same settings, on "blue" for 300k steps. Both versions learn the task equally well; the one in JAX took 4m 25s per seed and Stable-Baselines3 took 10m 04s, so JAX was 2.3 times faster.

![DQN in JAX and in PyTorch](media/training/pytorch.png)

### Running it yourself

On an NVIDIA GPU, after `uv sync --extra cuda`:

```bash
bash baselines/run_all.sh                    # everything, into runs/results: about three and a half hours
SEEDS="0" bash baselines/run_all.sh          # one seed instead of three
OUT=runs/try bash baselines/run_all.sh       # somewhere else
```

It skips the runs that are already finished, so you can stop it and start it again. The tasks and the numbers of steps are at the bottom of the script. For runs shorter than the default 2M steps it also shortens DQN's and PQN's exploration schedules to match.

## From Python

```python
import jax
from baselines import common, dqn

config = {**dqn.CONFIG, "TASK": "blue & ~square", "SLIP_PROB": 0.1}
outs = jax.jit(dqn.make_train(config))(jax.random.key(0))  # the whole run, compiled
params = outs["runner_state"][0].params

env, env_params = common.make_env(config)
q = lambda obs: dqn.QNetwork(action_dim=5).apply(params, obs)
common.save_run("runs/dqn_example", config, params, outs["metrics"], env, env_params,
                act=lambda obs: q(obs).argmax(-1), q=q)
```

For several seeds at once, `jax.jit(jax.vmap(dqn.make_train(config)))(jax.random.split(key, n))` gives every output a leading seed axis.

## Stable-Baselines3

`baselines/sb3_dqn.py` trains Stable-Baselines3's DQN, in PyTorch, through the Gymnasium interface. It takes the same options as `baselines.dqn` and saves the same files, except the network's weights, so `baselines.enjoy` can't open it. It runs in its own environment, which uv sets up:

```bash
uv run --script baselines/sb3_dqn.py --task blue --out runs/sb3_blue
```
