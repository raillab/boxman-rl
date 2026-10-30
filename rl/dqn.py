"""DQN for BoxMan in JAX: the whole training loop (environments, exploration, replay buffer and updates) runs on
the device as one compiled `lax.scan`.

Adapted from PureJaxRL's dqn.py (github.com/luchris429/purejaxrl, Apache 2.0), itself a version of CleanRL's
dqn_jax.py, with CleanRL's Atari Q-network (dqn_atari_jax.py, MIT) and the training settings of the original BoxMan
code (github.com/geraudnt/boolean_composition, boxman_sts/dqn.py): Huber loss, gradients clipped element-wise,
one update every 4 environment steps.

    python -m rl.dqn --task blue --out runs/blue                       # 2M steps, as the original
    python -m rl.dqn --task "blue & square" --total-steps 500000 --out runs/blue_square

The run directory gets the network's weights, the settings, the learning curve, an evaluation, a recorded greedy
episode (for `gym_boxman.viz`) and the value of each cell (for `gym_boxman.plots`).
"""
import argparse
import dataclasses
import json
import time
from dataclasses import dataclass
from functools import partial
from pathlib import Path

import flashbax as fbx
import flax
import flax.linen as nn
import jax
import jax.numpy as jnp
import numpy as np
import optax
from flax.training.train_state import TrainState

from gym_boxman import env as bx

# Where the original training put the objects (the player starts at random), in the order of `env.OBJECTS`.
TRAINING_OBJECTS = np.array([bx.PAPER_OBJECTS[name] for name in bx.OBJECTS])
VERSIONS = {'v0': ('original', False), 'v1': ('kenney', True)}  # sprites, end_on_pickup


@dataclass(frozen=True)
class Config:
    task: str = 'blue'              # a task over purple, beige, blue, square, circle and any, e.g. "blue & ~square"
    version: str = 'v1'             # 'v1' (Kenney sprites, ends on the pick-up) or 'v0' (as the reference)
    fixed_objects: bool = True      # objects where the original training put them (the player random), or random
    slip_prob: float = 0.0
    total_steps: int = 2_000_000    # environment steps, over all environments
    num_envs: int = 8
    buffer_size: int = 100_000      # transitions; each 84x84x3 image is ~21 kB on the GPU (the original: 300k)
    batch_size: int = 128
    learning_starts: int = 10_000   # environment steps of pure exploration before learning
    train_freq: int = 4             # environment steps per gradient update, however many environments
    target_update: int = 1_000      # environment steps between copies of the network to the target network
    lr: float = 1e-4
    gamma: float = 0.99
    eps_start: float = 1.0
    eps_end: float = 0.01
    eps_steps: int = 1_000_000      # environment steps over which epsilon falls from eps_start to eps_end
    grad_clip: float = 1.0          # each element of the gradient is clipped to [-grad_clip, grad_clip]
    seed: int = 0
    log_every: int = 20_000         # environment steps between progress lines


class QNetwork(nn.Module):
    """CleanRL's Atari Q-network (the DQN Nature network): 84x84x3 uint8 images in, one value per action out."""
    action_dim: int

    @nn.compact
    def __call__(self, x):
        x = x.astype(jnp.float32) / 255.0
        x = nn.relu(nn.Conv(32, kernel_size=(8, 8), strides=(4, 4), padding='VALID')(x))
        x = nn.relu(nn.Conv(64, kernel_size=(4, 4), strides=(2, 2), padding='VALID')(x))
        x = nn.relu(nn.Conv(64, kernel_size=(3, 3), strides=(1, 1), padding='VALID')(x))
        x = x.reshape((*x.shape[:-3], -1))
        x = nn.relu(nn.Dense(512)(x))
        return nn.Dense(self.action_dim)(x)


@flax.struct.dataclass
class TimeStep:
    obs: jax.Array     # the image the action was taken in
    action: jax.Array
    reward: jax.Array
    done: jax.Array    # the step ended the episode (the next image in the buffer is then from a new one)


class DQNTrainState(TrainState):
    target_params: flax.core.FrozenDict
    timesteps: int


def parse_task(text):
    """A task mask from an expression over purple, beige, blue, square, circle and any, e.g. 'blue & ~square'."""
    names = {name: getattr(bx, name.upper()) for name in ['purple', 'beige', 'blue', 'square', 'circle', 'any']}
    return np.asarray(eval(text, {'__builtins__': {}}, names), bool)  # a local command line, not a service


def environment(cfg):
    """(reset(key), observe(states), step(key, states, actions)) for `cfg.num_envs` environments; `step` starts a
    new episode wherever one ends, and returns (states, rewards, dones)."""
    task = jnp.asarray(parse_task(cfg.task))
    sprites, end_on_pickup = VERSIONS[cfg.version]
    objects = TRAINING_OBJECTS if cfg.fixed_objects else None
    reset_one = partial(bx.reset, task=task, objects=objects)
    step_one = partial(bx.step, slip_prob=cfg.slip_prob, end_on_pickup=end_on_pickup)
    n = cfg.num_envs

    def reset(key):
        return jax.vmap(reset_one)(jax.random.split(key, n))

    def step(key, states, actions):
        key_step, key_reset = jax.random.split(key)
        stepped, rewards, dones = jax.vmap(step_one)(jax.random.split(key_step, n), states, actions)
        fresh = reset(key_reset)
        states = jax.tree.map(lambda f, s: jnp.where(dones.reshape((-1,) + (1,) * (s.ndim - 1)), f, s),
                              fresh, stepped)
        return states, rewards, dones

    return reset, jax.vmap(partial(bx.observe, sprites=sprites)), step


def make_train(cfg, log=print):
    """`train(key)`, which runs the whole of training and returns (final train state, final buffer state).
    Every `cfg.log_every` environment steps it calls `log` with a dict of progress figures."""
    reset, observe, env_step = environment(cfg)
    n = cfg.num_envs
    iterations = cfg.total_steps // n

    buffer = fbx.make_flat_buffer(max_length=cfg.buffer_size, min_length=cfg.batch_size,
                                  sample_batch_size=cfg.batch_size, add_sequences=False, add_batch_size=n)
    network = QNetwork(action_dim=bx.MOVES.shape[0])

    def epsilon(t):
        return jnp.clip(cfg.eps_start + (cfg.eps_end - cfg.eps_start) * t / cfg.eps_steps, cfg.eps_end,
                        cfg.eps_start)

    def crossed(t, every):
        """Whether the last iteration (n steps, ending at step t) passed a multiple of `every`."""
        return t // every - (t - n) // every

    last = {'time': None, 'timesteps': 0}

    def report(stats):
        stats = {name: float(value) for name, value in stats.items()}
        now = time.perf_counter()
        elapsed = now - last['time'] if last['time'] else float('nan')  # the first line includes compiling
        stats['steps_per_second'] = (stats['timesteps'] - last['timesteps']) / elapsed
        last.update(time=now, timesteps=stats['timesteps'])
        log(stats)

    def train(key):
        key, key_reset, key_init = jax.random.split(key, 3)
        states = reset(key_reset)
        obs = observe(states)
        example = TimeStep(obs=obs[0], action=jnp.int32(0), reward=jnp.float32(0), done=jnp.bool_(False))
        buffer_state = buffer.init(example)
        params = network.init(key_init, obs[:1])
        tx = optax.chain(optax.clip(cfg.grad_clip), optax.adam(cfg.lr))
        train_state = DQNTrainState.create(apply_fn=network.apply, params=params, tx=tx,
                                           target_params=jax.tree.map(jnp.copy, params), timesteps=jnp.int32(0))
        # Episode statistics since the last progress line: returns, episodes ended, successes, losses, updates.
        stats = dict(returns=0.0, episodes=0, successes=0, loss=0.0, updates=0)
        stats = {k: jnp.asarray(v, jnp.float32) for k, v in stats.items()}
        episode_returns = jnp.zeros(n)

        def learn(buffer_state, _, carry):
            train_state, key, loss_total = carry
            key, key_sample = jax.random.split(key)
            batch = buffer.sample(buffer_state, key_sample).experience
            next_q = network.apply(train_state.target_params, batch.second.obs).max(-1)
            target = batch.first.reward + (1.0 - batch.first.done) * cfg.gamma * next_q

            def loss_fn(params):
                q = network.apply(params, batch.first.obs)
                chosen = jnp.take_along_axis(q, batch.first.action[:, None], axis=-1)[:, 0]
                return optax.huber_loss(chosen, target).mean()

            loss, grads = jax.value_and_grad(loss_fn)(train_state.params)
            return train_state.apply_gradients(grads=grads), key, loss_total + loss

        def iteration(carry, _):
            train_state, buffer_state, states, obs, episode_returns, stats, key = carry
            key, key_explore, key_random, key_step, key_learn = jax.random.split(key, 5)

            # Act epsilon-greedily in every environment, and store the transitions.
            q = network.apply(train_state.params, obs)
            explore = jax.random.uniform(key_explore, (n,)) < epsilon(train_state.timesteps)
            actions = jnp.where(explore, jax.random.randint(key_random, (n,), 0, q.shape[-1]), q.argmax(-1))
            states, rewards, dones = env_step(key_step, states, actions)
            buffer_state = buffer.add(buffer_state, TimeStep(obs=obs, action=actions, reward=rewards, done=dones))
            obs = observe(states)
            t = train_state.timesteps + n
            train_state = train_state.replace(timesteps=t)

            episode_returns = episode_returns + rewards
            stats = dict(stats, returns=stats['returns'] + jnp.where(dones, episode_returns, 0).sum(),
                         episodes=stats['episodes'] + dones.sum(),
                         successes=stats['successes'] + (dones & (rewards > 0)).sum())
            episode_returns = jnp.where(dones, 0.0, episode_returns)

            # Gradient updates: one per train_freq environment steps, once learning has started.
            updates = jnp.where((t > cfg.learning_starts) & buffer.can_sample(buffer_state),
                                crossed(t, cfg.train_freq), 0)
            train_state, _, loss = jax.lax.fori_loop(0, updates, partial(learn, buffer_state),
                                                     (train_state, key_learn, jnp.float32(0)))
            stats = dict(stats, loss=stats['loss'] + loss, updates=stats['updates'] + updates)

            train_state = jax.lax.cond(crossed(t, cfg.target_update) > 0,
                                       lambda s: s.replace(target_params=s.params), lambda s: s, train_state)

            def log_and_clear(stats):
                jax.debug.callback(report, dict(
                    timesteps=t, epsilon=epsilon(t), episodes=stats['episodes'],
                    mean_return=stats['returns'] / jnp.maximum(stats['episodes'], 1),
                    success_rate=stats['successes'] / jnp.maximum(stats['episodes'], 1),
                    loss=stats['loss'] / jnp.maximum(stats['updates'], 1)))
                return jax.tree.map(jnp.zeros_like, stats)

            stats = jax.lax.cond(crossed(t, cfg.log_every) > 0, log_and_clear, lambda s: s, stats)
            return (train_state, buffer_state, states, obs, episode_returns, stats, key), None

        carry = (train_state, buffer_state, states, obs, episode_returns, stats, key)
        carry, _ = jax.lax.scan(iteration, carry, None, iterations)
        return carry[0], carry[1]

    return train


# ---------------------------------------------------------------------------
# After training
# ---------------------------------------------------------------------------

def greedy_rollouts(cfg, params, key, episodes=1000, max_steps=100):
    """Run the greedy policy from `episodes` fresh starts for at most `max_steps` steps each: (mean return,
    success rate, mean length of the episodes that ended, fraction that ended)."""
    task = jnp.asarray(parse_task(cfg.task))
    sprites, end_on_pickup = VERSIONS[cfg.version]
    objects = TRAINING_OBJECTS if cfg.fixed_objects else None
    network = QNetwork(action_dim=bx.MOVES.shape[0])

    @jax.jit
    def run(key):
        key_reset, key_steps = jax.random.split(key)
        states = jax.vmap(partial(bx.reset, task=task, objects=objects))(jax.random.split(key_reset, episodes))

        def one(carry, key):
            states, done, total, length, success = carry
            obs = jax.vmap(partial(bx.observe, sprites=sprites))(states)
            actions = network.apply(params, obs).argmax(-1)
            stepped, rewards, ended = jax.vmap(partial(bx.step, slip_prob=cfg.slip_prob, end_on_pickup=end_on_pickup))(
                jax.random.split(key, episodes), states, actions)
            live = ~done
            return (stepped, done | ended, total + jnp.where(live, rewards, 0), length + live,
                    success | (live & ended & (rewards > 0))), None

        carry = (states, jnp.zeros(episodes, bool), jnp.zeros(episodes), jnp.zeros(episodes), jnp.zeros(episodes, bool))
        (_, done, total, length, success), _ = jax.lax.scan(one, carry, jax.random.split(key_steps, max_steps))
        return total.mean(), success.mean(), (length * done).sum() / jnp.maximum(done.sum(), 1), done.mean()

    return dict(zip(['mean_return', 'success_rate', 'mean_length', 'ended'], map(float, run(key))))


def record_episode(cfg, params, key, max_steps=100):
    """One greedy episode as stacked states (up to and including its end), for `env.save_episode` and the viz."""
    task = jnp.asarray(parse_task(cfg.task))
    sprites, end_on_pickup = VERSIONS[cfg.version]
    objects = TRAINING_OBJECTS if cfg.fixed_objects else None
    network = QNetwork(action_dim=bx.MOVES.shape[0])
    key_reset, key_steps = jax.random.split(key)
    state = bx.reset(key_reset, task, objects=objects)

    @jax.jit
    def one(state, key):
        action = network.apply(params, bx.observe(state, sprites)[None])[0].argmax()
        state, _, done = bx.step(key, state, action, cfg.slip_prob, end_on_pickup)
        return state, (state, done)

    _, (states, dones) = jax.lax.scan(one, state, jax.random.split(key_steps, max_steps))
    states = jax.tree.map(lambda first, rest: jnp.concatenate([first[None], rest]), state, states)
    end = int(np.argmax(dones)) + 2 if dones.any() else max_steps + 1
    return jax.tree.map(lambda x: np.asarray(x[:end]), states)


def cell_values(cfg, params, objects):
    """V(s) = max_a Q(s, a) with the player on each free cell and the objects at `objects` ((10, 10), NaN on
    walls), for `gym_boxman.plots`."""
    task = jnp.asarray(parse_task(cfg.task))
    sprites, _ = VERSIONS[cfg.version]
    cells = bx.FREE_CELLS
    states = jax.vmap(lambda cell: bx.reset(jax.random.key(0), task, objects=objects, player=cell))(cells)
    q = QNetwork(action_dim=bx.MOVES.shape[0]).apply(params, jax.vmap(partial(bx.observe, sprites=sprites))(states))
    values = np.full(bx.BOARD.shape, np.nan)
    values[cells[:, 0], cells[:, 1]] = np.asarray(q.max(-1))
    return values


def duration(seconds):
    """Seconds as e.g. '1h 02m 03s'."""
    minutes, seconds = divmod(round(seconds), 60)
    hours, minutes = divmod(minutes, 60)
    return f'{hours}h {minutes:02d}m {seconds:02d}s' if hours else f'{minutes}m {seconds:02d}s'


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--out', default='runs/dqn', help='directory for the results')
    parser.add_argument('--no-figures', action='store_true', help='skip the trajectory and value images')
    for field in dataclasses.fields(Config):
        flag = '--' + field.name.replace('_', '-')
        if field.type in (bool, 'bool'):
            parser.add_argument(flag, type=lambda s: s.lower() in ('1', 'true', 'yes'), default=field.default,
                                help=f'true or false (default {field.default})')
        else:
            kind = {'int': int, 'float': float, 'str': str}.get(field.type, field.type)
            parser.add_argument(flag, type=kind, default=field.default, help=f'default {field.default}')
    args = parser.parse_args()
    cfg = Config(**{f.name: getattr(args, f.name) for f in dataclasses.fields(Config)})
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / 'config.json').write_text(json.dumps(dataclasses.asdict(cfg), indent=2))
    print(f'Training on {jax.devices()[0].platform}: {cfg}')

    history = []

    def log(stats):
        history.append(stats)
        print(f"{stats['timesteps']:>10,.0f} steps  eps {stats['epsilon']:.2f}  episodes {stats['episodes']:>6,.0f}  "
              f"return {stats['mean_return']:6.2f}  success {stats['success_rate']:5.1%}  loss {stats['loss']:.2e}  "
              f"{stats['steps_per_second']:,.0f} steps/s", flush=True)

    started = time.perf_counter()
    train = jax.jit(make_train(cfg, log))
    train_state, _ = jax.block_until_ready(train(jax.random.key(cfg.seed)))
    print(f'Training took {duration(time.perf_counter() - started)} (including compiling)')
    params = train_state.params
    (out / 'params.msgpack').write_bytes(flax.serialization.to_bytes(params))
    np.savez(out / 'history.npz', **{k: np.array([h[k] for h in history]) for k in (history[0] if history else {})})

    results = greedy_rollouts(cfg, params, jax.random.key(cfg.seed + 1))
    (out / 'eval.json').write_text(json.dumps(results, indent=2))
    print('Greedy evaluation:', results)
    episode = record_episode(cfg, params, jax.random.key(cfg.seed + 2))
    bx.save_episode(out / 'episode.npz', episode)
    values = cell_values(cfg, params, episode.objects[0])
    np.savez(out / 'values.npz', values=values, objects=episode.objects[0])
    if not args.no_figures:
        from gym_boxman import plots, viz
        viz.trajectory(episode, out / 'trajectory.png', task=True)
        plots.value_surface(values, episode.objects[0], out / 'values.png', label=f'V for {cfg.task}')
    print(f'Saved to {out}. Everything took {duration(time.perf_counter() - started)}.')


if __name__ == '__main__':
    main()
