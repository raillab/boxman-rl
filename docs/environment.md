# The environment

[README](../README.md) · **The environment** · [Videos and figures](visualisation.md) · [Training agents](training.md)

- [The rules](#the-rules): [versions](#versions), [tasks](#tasks), [options](#options)
- [Gymnasium](#gymnasium), and [many environments](#many-environments) at once
- [gymnax](#gymnax)
- [Plain JAX functions](#plain-jax-functions)
- [Several pick-ups per episode](#several-pick-ups-per-episode)

## The rules

![What the agent sees during an episode](media/agent_view.gif)

- **Observations** are 84×84×3 `uint8` images of the board (enlarged here). After a pick-up, the image shows only the object picked up, filling the frame.
- **Actions** are 0 north, 1 east, 2 south, 3 west, 4 stay. Staying on an object picks it up. Moving into a wall leaves the agent where it is.
- **Rewards** are -0.1 on every step, except that picking up an object that satisfies the task gives 2.
- **Ends:** picking up any object ends the episode, right or wrong. There is no time limit unless you set one.
- **Starts** are random. The objects go on distinct free cells, and the agent on a free cell chosen independently, so it can start on top of an object.

### Versions

![The observations of BoxMan-v0 (left) and BoxMan-v1 (right)](media/observations.png)

- **`BoxMan-v1`** (right) is the current version, and the one to use for new work. It has new sprites, and the episode ends on the pick-up itself.
- **`BoxMan-v0`** (left) matches the original. It has the original sprites, and after a pick-up the agent is drawn over the object, so that only the object's edges show. The pick-up itself gives -0.1. The next step, whatever the action, ends the episode with the final reward. Use it to compare with the published results.

The IDs are versioned separately from the package. Any change to the dynamics, rewards or observations gets a new ID, so `BoxMan-v0` and `BoxMan-v1` always mean the same game. For a paper, pin the package version as well (`boxman-rl==0.1.0`).

### Tasks

A task is a mask over the six objects that says which of them count as a success. Build one from `bx.PURPLE`, `bx.BEIGE`, `bx.BLUE`, `bx.SQUARE`, `bx.CIRCLE` and `bx.ANY`, combined with `&`, `|` and `~`:

```python
from boxman import env as bx

bx.BLUE                    # either blue object
bx.BLUE & ~bx.SQUARE       # the blue circle
bx.PURPLE | bx.CIRCLE      # anything purple, or any circle
```

A mask is a boolean array of length 6, in the order of `bx.OBJECTS`: `square_purple`, `circle_purple`, `square_beige`, `circle_beige`, `square_blue`, `circle_blue`. The observation does not show the task.

### Options

These work in `gymnasium.make`, `gymnasium.make_vec` and `gymnax_env.make`:

| Argument | Default | Meaning |
| --- | --- | --- |
| `task` | `bx.ANY` | the task mask |
| `slip_prob` | `0.0` | the probability that a move is replaced by one of the other three directions, chosen uniformly; stay never slips |
| `max_steps` | `None` | a time limit, after which the episode is truncated |
| `objects` | random | fixed object cells: a dict from each name in `bx.OBJECTS` to `(row, column)`, or a (6, 2) array in that order |
| `player` | random | a fixed start cell for the agent, `(row, column)` |
| `start_positions` | `None` | every start cell in one dict (`"player"` and the six objects), instead of `objects` and `player` |
| `random_player` | `True` | with `start_positions`, still place the agent at random; set it to `False` to use the `"player"` cell |

Rows count from the top and columns from the left, both from 0. The edge of the board is wall, so free cells run from 1 to 8, apart from the walls in the middle (`bx.FREE_CELLS` lists them all). `bx.PAPER_OBJECTS` holds where the objects were in the papers' experiments, which is the layout in the pictures here:

```python
import gymnasium, boxman
from boxman import env as bx

env = gymnasium.make("BoxMan-v1", task=bx.BLUE, objects=bx.PAPER_OBJECTS, player=(4, 6),
                     slip_prob=0.1, max_steps=100)
```

## Gymnasium

This needs the `gym` extra. Import `boxman` so that the environments are registered.

```python
import gymnasium, boxman
from boxman import env as bx

env = gymnasium.make("BoxMan-v1", task=bx.BLUE, render_mode="rgb_array")
obs, info = env.reset(seed=0)
obs, reward, terminated, truncated, info = env.step(4)
info["collected"]     # the object picked up on this step (an index into bx.OBJECTS), or -1
image = env.render()  # the current observation
```

`render` gives the agent's view. For the isometric view, record the episode and [make a video of it](visualisation.md).

### Many environments

`make_vec` steps a whole batch in one compiled call, which is much faster than separate environments:

```python
import gymnasium, boxman
import numpy as np
from boxman import env as bx

envs = gymnasium.make_vec("BoxMan-v1", num_envs=256, task=bx.BLUE, max_steps=100)
obs, info = envs.reset(seed=0)  # (256, 84, 84, 3)
obs, rewards, terminated, truncated, info = envs.step(envs.action_space.sample())

# a different task in each environment: one mask per row
tasks = np.stack([bx.BLUE, bx.PURPLE, bx.SQUARE, bx.CIRCLE])
envs = gymnasium.make_vec("BoxMan-v1", num_envs=4, task=tasks)
```

When an episode ends, that environment resets itself, following Gymnasium's `autoreset_mode`:

- `NEXT_STEP` (the default) resets it on the following step, and ignores that step's action.
- `SAME_STEP` resets it straight away. The last observation of the old episode is in `info["final_obs"]`.

```python
import gymnasium, boxman
from gymnasium.vector import AutoresetMode

envs = gymnasium.make_vec("BoxMan-v1", num_envs=8, autoreset_mode=AutoresetMode.SAME_STEP)
```

## gymnax

This is for training code that is itself compiled with JAX, such as PureJaxRL. It follows gymnax's interface without depending on it, because gymnax pins older versions of JAX and Gymnasium. It needs no extras.

```python
import jax
from boxman import env as bx, gymnax_env

env, params = gymnax_env.make("BoxMan-v1", task=bx.BLUE & ~bx.SQUARE, max_steps=100)
obs, state = env.reset(jax.random.key(0), params)
obs, state, reward, done, info = env.step(jax.random.key(1), state, 4, params)
```

- `step` starts a new episode as soon as one ends, and returns the new episode's first observation.
- `done` is `terminated | truncated`.
- `info` holds `terminated`, `truncated`, `collected` and `final_observation` (the observation before any reset).
- `env.step_env` is the same step without the automatic reset or the time limit. Use it to record episodes.
- `gymnax_env.LogWrapper(env)` is gymnax's wrapper that logs episode returns and lengths.

Here is a batch of 1,000 environments taking 100 random actions each, all in one compiled call:

```python
import jax
from boxman import env as bx, gymnax_env

env, params = gymnax_env.make("BoxMan-v1", task=bx.BLUE)
n = 1000

def one_step(carry, key):
    obs, state = carry
    key_action, key_step = jax.random.split(key)
    actions = jax.random.randint(key_action, (n,), 0, env.num_actions)
    obs, state, reward, done, info = jax.vmap(env.step, in_axes=(0, 0, 0, None))(
        jax.random.split(key_step, n), state, actions, params)
    return (obs, state), reward

@jax.jit
def rollout(key):
    key_reset, key_steps = jax.random.split(key)
    carry = jax.vmap(env.reset, in_axes=(0, None))(jax.random.split(key_reset, n), params)
    return jax.lax.scan(one_step, carry, jax.random.split(key_steps, 100))

_, rewards = rollout(jax.random.key(0))  # (100, 1000)
```

The task, the slip probability and the time limit are in `params`, so they can differ within a batch. This runs a different task in each environment:

```python
import dataclasses

import jax
import jax.numpy as jnp
from boxman import env as bx, gymnax_env

env, params = gymnax_env.make("BoxMan-v1")
params = dataclasses.replace(params, task=jnp.stack([bx.BLUE, bx.PURPLE, bx.SQUARE]))
axes = gymnax_env.EnvParams(task=0, slip_prob=None, max_steps_in_episode=None)
obs, state = jax.vmap(env.reset, in_axes=(0, axes))(jax.random.split(jax.random.key(0), 3), params)
```

## Plain JAX functions

Everything above is built on three pure functions in `boxman.env`, which work under `jit` and `vmap`:

```python
import jax
from boxman import env as bx

state = bx.reset(jax.random.key(0), bx.BLUE)
state, reward, terminated = bx.step(jax.random.key(1), state, 4, slip_prob=0.1)
obs = bx.observe(state)
```

| Function | What it does |
| --- | --- |
| `bx.reset(key, task, objects=None, player=None)` | starts an episode; `objects` is a (6, 2) array here |
| `bx.step(key, state, action, slip_prob=0.0, end_on_pickup=True)` | takes one step; `end_on_pickup=False` gives the rules of `BoxMan-v0` |
| `bx.observe(state, sprites="kenney")` | draws the 84×84 image; `sprites="original"` gives that of `BoxMan-v0` |
| `bx.start_positions(positions)` | turns a dict of all the start cells by name into `(player, objects)` arrays |
| `bx.all_player_positions(state)` | one copy of a state for each free cell, with the agent moved there |
| `bx.save_episode(path, states)`, `bx.load_episode(path)` | save and load a [recorded episode](visualisation.md#recording-an-episode) |

`step` never resets and has no time limit, so stop or reset when `terminated` is true. `observe` is separate, so you can skip it if you don't need images.

The state is a small dataclass:

| Field | Contents |
| --- | --- |
| `player` | the agent's (row, column) |
| `objects` | the objects' cells, (6, 2) |
| `task` | the task mask |
| `collected` | the object picked up, or -1 |
| `action` | the action actually taken on the last step, after any slip |

## Several pick-ups per episode

![First a purple object, then a blue one](media/multi.gif)

`boxman.multi` is the same game, but an episode can need several pick-ups, in an order given by a specification. A specification is a small automaton over the objects (a DFA, or reward machine), as used for LTL tasks. Build one with:

- `multi.sequence(m1, m2, ..., avoid=m)`: an object satisfying `m1`, then one satisfying `m2`, and so on. An object in `avoid` fails at once. Any other object changes nothing.
- `multi.all_of(m1, m2, ..., avoid=m)`: objects satisfying every mask, in any order.
- `multi.task(m)`: the original game, where the first pick-up decides.

The episode above follows `multi.sequence(bx.PURPLE, bx.BLUE)`.

```python
import jax
from boxman import env as bx, multi

spec = multi.sequence(bx.BLUE, bx.SQUARE, avoid=bx.PURPLE)  # a blue object, then a square, never purple

# plain functions, as in boxman.env
state = multi.reset(jax.random.key(0), spec)
state, reward, terminated = multi.step(jax.random.key(1), state, 4, respawn=True)
obs = multi.observe(state)

# or the gymnax interface
env, params = multi.make("BoxMan-v1", spec=spec, respawn=True, max_steps=200)
obs, state = env.reset(jax.random.key(0), params)
obs, state, reward, done, info = env.step(jax.random.key(1), state, 4, params)
```

- The episode ends with 2 when the specification is met and -0.1 when it fails.
- Any other pick-up gives -0.1. The next step, whatever the action, clears the picture of the object, and play goes on.
- The object picked up leaves the board. With `respawn=True` it reappears on a random free cell instead. Without it, a specification can become impossible to finish, so set `max_steps`.

To `vmap` over specifications of different sizes, give them the same number of states with `multi.pad(spec, states)`. There is no Gymnasium version of this game.
