# BoxMan

BoxMan is the gridworld from "A Boolean Task Algebra for Reinforcement Learning" (Nangue Tasse, James and Rosman, NeurIPS 2020), rebuilt in JAX with a Gymnasium interface, plus tools for videos and figures.

- `BoxMan-v0` matches the original exactly: same sprites, and the episode ends one step after the pick-up. Use it to compare with published results.
- `BoxMan-v1` is the current version. Its observations use the Kenney sprites, and the episode ends on the pick-up itself.

## Install

```bash
uv sync --extra viz --extra plots                 # CPU
uv sync --extra cuda --extra viz --extra plots    # NVIDIA GPU (Linux; only the driver is needed)
uv run python -c "import jax; print(jax.devices())"
```

The extras:
- `viz`: videos and stills.
- `plots`: value-function figures.
- `cuda`: JAX on the GPU.

## The environment

```python
import gymnasium, gym_boxman
from gym_boxman import env as bx

env = gymnasium.make("BoxMan-v1", task=bx.BLUE & ~bx.SQUARE)
obs, info = env.reset(seed=0)
obs, reward, terminated, truncated, info = env.step(4)

envs = gymnasium.make_vec("BoxMan-v1", num_envs=256, task=bx.BLUE)
```

Tasks:
- A task is a mask over the six objects, built from `bx.PURPLE`, `bx.BEIGE`, `bx.BLUE`, `bx.SQUARE`, `bx.CIRCLE` and `bx.ANY`.
- Combine masks with `&`, `|` and `~`.

Actions: 0 north, 1 east, 2 south, 3 west, 4 stay. Staying on an object picks it up.

Other arguments:
- `slip_prob`
- `max_steps`
- Fixed start cells: `objects=` (a dict by name or a (6, 2) array) and `player=(row, col)`. Anything left out is random.

Without Gymnasium, `bx.reset(key, task)` and `bx.step(key, state, action)` are pure JAX functions, and `bx.observe(state)` gives the 84×84 image. All three work under `jit` and `vmap`.

## Recording an episode

The visualiser reads episodes saved as stacked states:

```python
import jax, jax.numpy as jnp
from gym_boxman import env as bx

state = bx.reset(jax.random.key(0), bx.BLUE)
states = [state]
for t, action in enumerate([0, 0, 1, 1, 4]):
    state, reward, terminated = bx.step(jax.random.key(t), state, action)
    states.append(state)
    if terminated:
        break
bx.save_episode("episode.npz", jax.tree.map(lambda *x: jnp.stack(x), *states))
```

With a Gymnasium env, collect `env.unwrapped.state` after each step instead.

## Videos and trajectory stills (`gym_boxman.viz`)

```bash
uv run python -m gym_boxman.viz episode.npz out.mp4                      # isometric video with sound
uv run python -m gym_boxman.viz episode.npz out.png --frame 3            # one frame
uv run python -m gym_boxman.viz episode.npz path.png --trajectory        # the whole path in one image
uv run python -m gym_boxman.viz episode.npz path.png --trajectory --no-sky --no-decorations --task --ghosts 2
```

From Python:

```python
from gym_boxman import env as bx, viz

episode = bx.load_episode("episode.npz")
viz.write_video(episode, "out.mp4", audio=True)
viz.trajectory(episode, "path.png", sky=False, decorations=False, task=True, ghosts=2, zoom=2)
```

Trajectory options:
- `sky=False`: a transparent background, cropped to the contents.
- `decorations=False`: no clouds or small islands.
- `task=True`: show the task bar. It's off by default; `label` overrides its text.
- `ghosts`: a faded alien every N cells.
- `zoom`: resolution.

## Value-function figures (`gym_boxman.plots`)

Each value function is a (10, 10) array with one value per cell, the max over actions of Q with the agent placed there. Walls are ignored.

```python
from gym_boxman import plots

plots.value_surface(values, objects, "value.png", label="Value function for blue objects")
plots.value_stack([(v_blue, "Blue"), (v_purple, "Purple"), (v_or, "Blue OR purple")], objects, "stack.png")
plots.value_animation([(v_blue, "Blue"), (v_purple, "Purple")], objects, "cycle.gif")   # or .mp4
```

What each one does:
- `value_surface`: one surface floating over the board.
- `value_stack`: several surfaces, bottom up, on a shared scale.
- `value_animation`: shows one surface at a time, morphing into the next, and loops.

Options:
- `sky`
- `decorations`
- `posts`: corner posts from the board up to the surface.
- `label_side`
- `opacity`
- `cmap`
- `limits`: a shared colour and height scale.
- `font`
- `zoom`: 2 gives about 1920 pixels across.

To try them without trained agents, the command line uses mock value functions:

```bash
uv run python -m gym_boxman.plots value.png --task "blue | purple" --label "Blue OR purple"
uv run python -m gym_boxman.plots stack.png --task blue --task purple --label Blue --label Purple
uv run python -m gym_boxman.plots cycle.gif --animate --task blue --task purple --no-decorations
```

## Tests

```bash
uv run pytest -q
```

The tests:
- Compare `BoxMan-v0` with the original code: positions, rewards, episode ends, observations, and the start and slip distributions.
- Check the Gymnasium wrappers and the visualiser.
- Print a steps-per-second figure.

They take about two minutes.

## Layout

- `gym_boxman/env.py`: the game in JAX.
- `gym_boxman/gym.py`: the Gymnasium wrappers.
- `gym_boxman/viz.py`: videos and stills.
- `gym_boxman/plots.py`: value-function figures.
- `assets/`: sprites, sounds and observation tables. The Kenney art is CC0; see `assets/LICENSE.txt`.
- `reference/`: the original code, unchanged, used by the tests.

The original repository has no licence. Don't publish `reference/` or `assets/boxman_tables.npz`, which is drawn from the original sprites, without checking first.
