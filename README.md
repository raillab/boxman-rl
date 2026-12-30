# BoxMan

![The agent fetches a blue circle](docs/media/episode.gif)

BoxMan is a small, fast gridworld for reinforcement learning from pixels. The agent walks around a 10×10 board with six objects on it (a square and a circle in each of purple, beige and blue) and has to pick up one that satisfies its task, such as "blue" or "blue and not square". It is written in JAX, so thousands of copies run at once on a CPU or a GPU. It also has a visualiser that turns recorded episodes into videos and figures like the ones on this page.

It was introduced in ["Composing Value Functions in Reinforcement Learning"](https://proceedings.mlr.press/v97/van-niekerk19a.html) (Van Niekerk, James, Earle and Rosman, ICML 2019) and used again in ["A Boolean Task Algebra for Reinforcement Learning"](https://proceedings.neurips.cc/paper/2020/hash/6ba3af5d7b2790e73f0de32e5c8c1798-Abstract.html) (Nangue Tasse, James and Rosman, NeurIPS 2020). This package is a rebuild of it. See [Citing](#citing) for the papers it appears in.

## Documentation

- [The environment](docs/environment.md): the rules, tasks and options, and every way to run it (Gymnasium, vectorised Gymnasium, gymnax, plain JAX functions, and episodes with several pick-ups).
- [Videos and figures](docs/visualisation.md): recording episodes, and making videos, stills, trajectory images and value-function plots.
- [Training agents](docs/training.md): the DQN, PPO and PQN scripts, their results, and how to train in your own code, in JAX or PyTorch.

## Install

The package is `boxman-rl` on PyPI and `boxman` in Python. It needs Python 3.11 or later.

```bash
pip install "boxman-rl[all]"
```

The base install only needs `jax` and `numpy`. The rest is optional:

| Install | Adds |
| --- | --- |
| `boxman-rl` | the environment, the gymnax interface and `boxman.multi` |
| `boxman-rl[gym]` | the Gymnasium interface, with `BoxMan-v0` and `BoxMan-v1` registered |
| `boxman-rl[viz]` | videos and stills (`boxman.viz`); ffmpeg is included |
| `boxman-rl[plots]` | value-function figures (`boxman.plots`), and everything in `viz` |
| `boxman-rl[all]` | all of the above |
| `boxman-rl[cuda]` | JAX on an NVIDIA GPU (Linux; only the driver is needed) |

To install from a clone instead, run `pip install ".[all]"` in it. For everything on a GPU, use `boxman-rl[all,cuda]`.

## Quick start

Play a random episode and make a video of it:

```python
import gymnasium
import jax
import numpy as np

import boxman  # registers the environments
from boxman import env as bx, viz

env = gymnasium.make("BoxMan-v1", task=bx.BLUE & ~bx.SQUARE, max_steps=50)
obs, info = env.reset(seed=0)
env.action_space.seed(0)
states = [env.unwrapped.state]

done = False
while not done:
    obs, reward, terminated, truncated, info = env.step(env.action_space.sample())
    states.append(env.unwrapped.state)
    done = terminated or truncated

episode = jax.tree.map(lambda *x: np.stack(x), *states)
viz.write_video(episode, "episode.mp4")
```

There are several ways to run it, depending on your training code:

| Interface | For |
| --- | --- |
| [`gymnasium.make("BoxMan-v1")`](docs/environment.md#gymnasium) | ordinary RL code, one environment at a time |
| [`gymnasium.make_vec("BoxMan-v1", ...)`](docs/environment.md#many-environments) | ordinary RL code, many environments in one batch |
| [`gymnax_env.make("BoxMan-v1")`](docs/environment.md#gymnax) | training loops written wholly in JAX, such as PureJaxRL |
| [`env.reset`, `env.step`, `env.observe`](docs/environment.md#plain-jax-functions) | your own JAX code |
| [`boxman.multi`](docs/environment.md#several-pick-ups-per-episode) | episodes that need several pick-ups |

## Train an agent

In PyTorch, with Stable-Baselines3 (`pip install stable-baselines3`):

```python
import gymnasium
from stable_baselines3 import DQN

import boxman  # registers the environments
from boxman import env as bx

# The environment
env = gymnasium.make("BoxMan-v1", task=bx.BLUE, objects=bx.PAPER_OBJECTS, max_steps=100)

# Set up the training: DQN with a convolutional network, on the GPU if there is one
model = DQN("CnnPolicy", env, learning_rate=1e-4, buffer_size=50_000, learning_starts=10_000, batch_size=128,
            train_freq=4, target_update_interval=1_000, exploration_fraction=0.5, exploration_final_eps=0.01,
            seed=0, verbose=1)

# Train
model.learn(total_timesteps=200_000, log_interval=1_000)  # print progress every 1,000 episodes

# Save the model, and load it again
model.save("boxman_pytorch")
model = DQN.load("boxman_pytorch")
```

[Training in your own code](docs/training.md#training-in-your-own-code) has this example in full, and the same in JAX, where the whole run is compiled and takes about 30 seconds on a GPU.

## Gallery

| What the agent sees | A wrong pick-up |
| --- | --- |
| ![The 84×84 observations](docs/media/agent_view.gif) | ![The agent picks up the wrong object](docs/media/wrong.gif) |
| **Several episodes on one board** | **Several pick-ups in one episode** |
| ![Three agents at once](docs/media/together.gif) | ![A purple object, then a blue one](docs/media/multi.gif) |
| **A whole path in one image** | **A value function** |
| ![A trajectory still](docs/media/trajectory.png) | ![A value surface over the board](docs/media/surface.png) |

[Videos and figures](docs/visualisation.md) shows how to make each of these.

## Baselines

`baselines/` has training scripts for DQN, PPO and PQN in JAX, and for Stable-Baselines3's DQN in PyTorch. Here they learn to fetch a blue object, with the objects in random places (three seeds each, on an RTX 2080 Ti):

![Learning curves of DQN, PPO and PQN](docs/media/training/random_layout.png)

| Task: blue | PQN | PPO | DQN | DQN in PyTorch |
| --- | --- | --- | --- | --- |
| Objects in the papers' places, 300k steps: success | 100% | 99.0% | 100% | 100% |
| Training time | 18 s | 31 s | 4m 25s | 10m 04s |
| Objects in random places, 2M steps: success | 100% | 53.1% | 99.9% | not run |
| Training time | 1m 56s | 3m 24s | 31m 03s | not run |

[Training agents](docs/training.md#results) has the other tasks and the details.

## Citing

BoxMan appears in the following papers. If you use it in your research, please cite whichever is most relevant:

- Benjamin van Niekerk, Steven James, Adam Earle and Benjamin Rosman. [Composing Value Functions in Reinforcement Learning](https://proceedings.mlr.press/v97/van-niekerk19a.html). ICML 2019.
- Geraud Nangue Tasse, Steven James and Benjamin Rosman. [A Boolean Task Algebra for Reinforcement Learning](https://proceedings.neurips.cc/paper/2020/hash/6ba3af5d7b2790e73f0de32e5c8c1798-Abstract.html). NeurIPS 2020.
- Geraud Nangue Tasse, Steven James and Benjamin Rosman. [Composition and Zero-Shot Transfer with Lattice Structures in Reinforcement Learning](https://doi.org/10.1613/jair.1.16817). Journal of Artificial Intelligence Research, 2025.

```bibtex
@inproceedings{vanniekerk2019composing,
  title     = {Composing Value Functions in Reinforcement Learning},
  author    = {Van Niekerk, Benjamin and James, Steven and Earle, Adam and Rosman, Benjamin},
  booktitle = {Proceedings of the 36th International Conference on Machine Learning},
  series    = {Proceedings of Machine Learning Research},
  volume    = {97},
  pages     = {6401--6409},
  year      = {2019},
  publisher = {PMLR}
}

@inproceedings{nanguetasse2020boolean,
  title     = {A Boolean Task Algebra for Reinforcement Learning},
  author    = {Nangue Tasse, Geraud and James, Steven and Rosman, Benjamin},
  booktitle = {Advances in Neural Information Processing Systems},
  volume    = {33},
  pages     = {9497--9507},
  year      = {2020}
}

@article{nanguetasse2025composition,
  title   = {Composition and Zero-Shot Transfer with Lattice Structures in Reinforcement Learning},
  author  = {Nangue Tasse, Geraud and James, Steven and Rosman, Benjamin},
  journal = {Journal of Artificial Intelligence Research},
  volume  = {82},
  pages   = {2325--2388},
  year    = {2025},
  doi     = {10.1613/jair.1.16817}
}
```

## Development

The repository uses [uv](https://docs.astral.sh/uv/). From a clone:

```bash
uv sync                              # everything, including the baselines and what the tests need
uv sync --extra cuda                 # the same, with JAX on an NVIDIA GPU
uv run pytest                        # about two minutes
uv run python docs/make_media.py     # rebuild the images in docs/media
uv build                             # the wheel and the source distribution, into dist/
```

The tests run `BoxMan-v0` beside the original code and compare positions, rewards, episode ends, observations, and the distributions of starts and slips. They also check the other interfaces, the visualiser and a tiny DQN run, and print the environment's speed (about 190,000 steps per second with observations on an Apple M5 CPU).

| Path | Contents |
| --- | --- |
| `src/boxman/env.py` | the game, the tasks, the observations, and saving episodes |
| `src/boxman/gym.py` | the Gymnasium interface |
| `src/boxman/gymnax_env.py` | the gymnax interface |
| `src/boxman/multi.py` | several pick-ups per episode |
| `src/boxman/viz.py` | videos and stills |
| `src/boxman/plots.py` | value-function figures |
| `src/boxman/assets/` | sprites, sounds and observation tables |
| `baselines/` | training scripts (not installed) |
| `reference/` | the original code, unchanged, for the tests (not installed) |
| `docs/` | the documentation and its images |

## Use of AI

The documentation was generated with [Claude](https://claude.com/product/claude-code), which also assisted with the coding.

## Licence

MIT, including the original BoxMan code and sprites; see `LICENSE`. The original code is from [geraudnt/boolean_composition](https://github.com/geraudnt/boolean_composition). The new art, sounds and font are by [Kenney](https://kenney.nl), CC0 (`src/boxman/assets/LICENSE.txt`).
