# Training agents

[README](../README.md) · [The environment](environment.md) · [Videos and figures](visualisation.md) · **Training agents**

![A trained agent from four different starts](media/training/episodes.gif)

`baselines/` holds single-file training scripts: DQN and PPO (from PureJaxRL) and PQN (from purejaxql). They show how to use the environment and confirm that it can be learned. To train in your own code instead, with only the pip package, see [Training in your own code](#training-in-your-own-code).

The scripts are not part of the package, so run them from a clone of the repository, after `uv sync` (or `uv sync --extra cuda`). They are meant for a GPU, and are slow on a CPU.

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

## Training in your own code

These two examples are complete and need only the pip package, not a clone of the repository. Each one makes the environment, sets up the training, trains, saves and reloads the result, and makes a video of the trained agent. Both learn to pick up a blue object. For other tasks and options, see [the environment](environment.md).

| | Learns with | Environment | Time on an RTX 2080 Ti |
| --- | --- | --- | --- |
| [JAX](#in-jax) | a small PQN, written out in full | `gymnax_env`, 128 copies at once | about 30 seconds |
| [PyTorch](#in-pytorch) | Stable-Baselines3's DQN | `gymnasium.make` | about 6 minutes |

### In JAX

```bash
pip install "boxman-rl[all]" flax optax          # on an NVIDIA GPU: "boxman-rl[all,cuda]"
```

The environment is written in JAX too, so the whole training run is one compiled call. This is a shorter version of `baselines/pqn.py`:

```python
import flax.linen as nn
import jax
import jax.numpy as jnp
import numpy as np
import optax
from flax import serialization

from boxman import env as bx, gymnax_env, viz

# The environment: many copies, stepped together
env, params = gymnax_env.make("BoxMan-v1", task=bx.BLUE, objects=bx.PAPER_OBJECTS, max_steps=100)
reset = jax.vmap(env.reset, in_axes=(0, None))
step = jax.vmap(env.step, in_axes=(0, 0, 0, None))

# The settings
NUM_ENVS, NUM_STEPS, NUM_UPDATES = 128, 32, 100  # 128 * 32 * 100 = about 400,000 steps
EPOCHS, MINIBATCHES, GAMMA, LAMBDA = 2, 32, 0.99, 0.65


# The network and the optimiser
class QNetwork(nn.Module):
    @nn.compact
    def __call__(self, x):
        x = x / 255.0
        for features, kernel, stride in [(32, 8, 4), (64, 4, 2), (64, 3, 1)]:
            x = nn.relu(nn.LayerNorm()(nn.Conv(features, (kernel, kernel), stride, padding="VALID")(x)))
        x = nn.relu(nn.LayerNorm()(nn.Dense(512)(x.reshape(len(x), -1))))
        return nn.Dense(env.num_actions)(x)


network = QNetwork()
optimiser = optax.chain(optax.clip_by_global_norm(10.0), optax.radam(2.5e-4))


def loss_fn(weights, batch):
    obs, actions, targets = batch
    q = jnp.take_along_axis(network.apply(weights, obs), actions[:, None], axis=1)[:, 0]
    return 0.5 * jnp.mean((q - targets) ** 2)


def update(carry, epsilon):
    """Play NUM_STEPS steps in every environment, then train on them."""
    weights, opt_state, obs, state, key = carry
    key, key_play, key_learn = jax.random.split(key, 3)

    def play(carry, key):
        obs, state = carry
        key_random, key_explore, key_step = jax.random.split(key, 3)
        q = network.apply(weights, obs)
        actions = jnp.where(jax.random.uniform(key_explore, (NUM_ENVS,)) < epsilon,
                            jax.random.randint(key_random, (NUM_ENVS,), 0, env.num_actions), q.argmax(-1))
        next_obs, state, reward, done, info = step(jax.random.split(key_step, NUM_ENVS), state, actions, params)
        next_value = network.apply(weights, info["final_observation"]).max(-1) * ~info["terminated"]
        return (next_obs, state), (obs, actions, reward, done, next_value)

    (obs, state), (seen, actions, rewards, dones, next_values) = jax.lax.scan(
        play, (obs, state), jax.random.split(key_play, NUM_STEPS))

    def target(following, x):  # Q(lambda), from the last step back to the first
        reward, done, next_value = x
        mixed = jnp.where(done, next_value, (1 - LAMBDA) * next_value + LAMBDA * following)
        return (reward + GAMMA * mixed,) * 2

    _, targets = jax.lax.scan(target, next_values[-1], (rewards, dones, next_values), reverse=True)
    data = jax.tree.map(lambda x: x.reshape(-1, *x.shape[2:]), (seen, actions, targets))

    def learn(carry, indices):
        weights, opt_state = carry
        loss, grads = jax.value_and_grad(loss_fn)(weights, jax.tree.map(lambda x: x[indices], data))
        updates, opt_state = optimiser.update(grads, opt_state, weights)
        return (optax.apply_updates(weights, updates), opt_state), loss

    order = jax.vmap(lambda key: jax.random.permutation(key, NUM_ENVS * NUM_STEPS))(
        jax.random.split(key_learn, EPOCHS)).reshape(EPOCHS * MINIBATCHES, -1)
    (weights, opt_state), _ = jax.lax.scan(learn, (weights, opt_state), order)
    success = (dones & (rewards > 0)).sum() / jnp.maximum(dones.sum(), 1)
    return (weights, opt_state, obs, state, key), success


# Train: the whole run is one compiled call
key, key_network, key_reset = jax.random.split(jax.random.key(0), 3)
obs, state = reset(jax.random.split(key_reset, NUM_ENVS), params)
weights = network.init(key_network, obs)
epsilons = jnp.maximum(1 - jnp.arange(NUM_UPDATES) / (0.2 * NUM_UPDATES), 0.05)  # less exploration over time
carry, success = jax.jit(lambda carry: jax.lax.scan(update, carry, epsilons))(
    (weights, optimiser.init(weights), obs, state, key))
weights = carry[0]
print("Success rate over training:", np.round(success[::10], 2))

# Save the weights, and load them again
with open("boxman_jax.msgpack", "wb") as file:
    file.write(serialization.to_bytes(weights))
with open("boxman_jax.msgpack", "rb") as file:
    weights = serialization.from_bytes(weights, file.read())

# Use it: play a greedy episode, and make a video
@jax.jit
def play_one(carry, key):
    obs, state = carry
    action = network.apply(weights, obs[None])[0].argmax()
    obs, state, reward, done, info = env.step_env(key, state, action, params)
    return (obs, state), (state.boxman, done)


carry = env.reset(jax.random.key(1), params)
states, done = [carry[1].boxman], False
while not done and len(states) <= 100:
    carry, (state, done) = play_one(carry, jax.random.key(len(states)))
    states.append(state)
viz.write_video(jax.tree.map(lambda *x: np.stack(x), *states), "trained_jax.mp4")
```

### In PyTorch

```bash
pip install "boxman-rl[all]" stable-baselines3
```

```python
import gymnasium
import jax
import numpy as np
from stable_baselines3 import DQN

import boxman  # registers the environments
from boxman import env as bx, viz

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

# Use it: play a greedy episode, and make a video
obs, info = env.reset(seed=1)
states, done = [env.unwrapped.state], False
while not done:
    action, _ = model.predict(obs, deterministic=True)
    obs, reward, terminated, truncated, info = env.step(int(action))
    states.append(env.unwrapped.state)
    done = terminated or truncated
viz.write_video(jax.tree.map(lambda *x: np.stack(x), *states), "trained_pytorch.mp4")
```

The environment is an ordinary Gymnasium one, so any PyTorch code that works with Gymnasium can use it in the same way.

## The baselines from Python

From a clone, the training scripts can also be called from Python:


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
