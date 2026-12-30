"""What the training scripts (`dqn.py`, `pqn.py`, `ppo.py`, `sb3_dqn.py`) share that is not the algorithm: the BoxMan environment
from the settings, the command line, progress lines, and the evaluation, recorded episode and values saved after
training. Each works with any policy given as a function from a batch of observations to actions or Q-values."""
import argparse
import json
import time
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

from boxman import env as bx, gymnax_env


def parse_task(text):
    """A task mask from an expression over purple, beige, blue, square, circle and any, e.g. 'blue & ~square'."""
    names = {name: getattr(bx, name.upper()) for name in ['purple', 'beige', 'blue', 'square', 'circle', 'any']}
    return np.asarray(eval(text, {'__builtins__': {}}, names), bool)  # a local command line, not a service


def make_env(config):
    """(environment, params) for the settings: `ENV_NAME`, `TASK`, `SLIP_PROB` and `FIXED_OBJECTS` (the objects
    where the original training put them, the player at random; otherwise all at random)."""
    return gymnax_env.make(config['ENV_NAME'], task=parse_task(config['TASK']), slip_prob=config['SLIP_PROB'],
                           objects=bx.PAPER_OBJECTS if config['FIXED_OBJECTS'] else None)


def parse_config(defaults, description):
    """The settings: `defaults` with any given on the command line (e.g. --num-envs 8 for NUM_ENVS), and the
    other options (--out, --no-figures)."""
    parser = argparse.ArgumentParser(description=description, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--out', default='runs/' + defaults['ALG'], help='directory for the results')
    parser.add_argument('--no-figures', action='store_true', help='skip the trajectory and value images')
    for name, default in defaults.items():
        kind = (lambda s: s.lower() in ('1', 'true', 'yes')) if isinstance(default, bool) else type(default)
        parser.add_argument('--' + name.lower().replace('_', '-'), type=kind, default=default,
                            help=f'default {default}')
    args = parser.parse_args()
    return {name: getattr(args, name.lower()) for name in defaults}, args


class Progress:
    """Prints a progress line every `every` environment steps from the running totals in the metrics, for each of
    `seeds` runs trained together (their callbacks come in turn). `clock` maps the environment steps at each line to
    the seconds since this was made, for the learning curve against time."""

    def __init__(self, every, seeds=1):
        self.every, self.seeds, self.calls, self.last = every, seeds, 0, {}
        self.started, self.clock = time.perf_counter(), {}

    def __call__(self, metrics):
        seed = self.calls % self.seeds
        self.calls += 1
        m = {name: float(value) for name, value in metrics.items()}
        now = time.perf_counter()
        self.clock[m['timesteps']] = now - self.started
        last = self.last.get(seed, dict(time=None, timesteps=0, episodes=0, successes=0, returns=0, loss=0,
                                        updates=0))
        self.last[seed] = dict(m, time=now)
        episodes, updates = m['episodes'] - last['episodes'], m['updates'] - last['updates']
        rate = (m['timesteps'] - last['timesteps']) * self.seeds / (now - last['time']) if last['time'] else np.nan
        print((f'seed {seed}  ' if self.seeds > 1 else '')
              + f"{m['timesteps']:>10,.0f} steps  "
              + (f"eps {m['epsilon']:.2f}  " if 'epsilon' in m else f"entropy {m['entropy']:.2f}  ")
              + f"episodes {episodes:>6,.0f}  return {(m['returns'] - last['returns']) / max(episodes, 1):6.2f}  "
              f"success {(m['successes'] - last['successes']) / max(episodes, 1):5.1%}  "
              f"loss {(m['loss'] - last['loss']) / max(updates, 1):.2e}  {rate:,.0f} steps/s", flush=True)


def history(metrics, every, clock=None):
    """The learning curve from the metrics of every step (running totals): success rate, mean return and mean
    loss over each `every` environment steps, and with `clock` (from `Progress`) the training time so far in seconds."""
    t = np.asarray(metrics['timesteps'])
    ends = np.flatnonzero(np.diff(t // every, prepend=0) > 0)  # where the steps pass a multiple of `every`
    totals = {name: np.concatenate([[0], np.asarray(metrics[name])[ends]])
              for name in ['episodes', 'successes', 'returns', 'loss', 'updates']}
    d = {name: np.diff(value) for name, value in totals.items()}
    seconds = dict(seconds=np.interp(t[ends], *zip(*sorted(clock.items())))) if clock else {}
    return dict(timesteps=t[ends], **seconds, success_rate=d['successes'] / np.maximum(d['episodes'], 1),
                mean_return=d['returns'] / np.maximum(d['episodes'], 1), loss=d['loss'] / np.maximum(d['updates'], 1))


def greedy_rollouts(env, env_params, act, key, episodes=1000, max_steps=100):
    """Run the policy `act` (a batch of observations to actions) from `episodes` fresh starts for at most
    `max_steps` steps each: (mean return, success rate, mean length of the episodes that ended (NaN if none did),
    fraction ended)."""

    @jax.jit
    def run(key):
        key_reset, key_steps = jax.random.split(key)
        obs, states = jax.vmap(env.reset_env, in_axes=(0, None))(jax.random.split(key_reset, episodes), env_params)

        def one(carry, key):
            obs, states, done, total, length, success = carry
            obs, states, rewards, ended, _ = jax.vmap(env.step_env, in_axes=(0, 0, 0, None))(
                jax.random.split(key, episodes), states, act(obs), env_params)
            live = ~done
            return (obs, states, done | ended, total + jnp.where(live, rewards, 0), length + live,
                    success | (live & ended & (rewards > 0))), None

        carry = (obs, states, jnp.zeros(episodes, bool), jnp.zeros(episodes), jnp.zeros(episodes),
                 jnp.zeros(episodes, bool))
        (_, _, done, total, length, success), _ = jax.lax.scan(one, carry, jax.random.split(key_steps, max_steps))
        return total.mean(), success.mean(), (length * done).sum() / done.sum(), done.mean()

    return dict(zip(['mean_return', 'success_rate', 'mean_length', 'ended'], map(float, run(key))))


def record_episode(env, env_params, act, key, max_steps=100):
    """One episode of the policy `act` as stacked BoxMan states (up to and including its end), for
    `env.save_episode` and the visualiser."""
    key_reset, key_steps = jax.random.split(key)
    obs, state = env.reset_env(key_reset, env_params)

    @jax.jit
    def one(carry, key):
        obs, state = carry
        obs, state, _, done, _ = env.step_env(key, state, act(obs[None])[0], env_params)
        return (obs, state), (state.boxman, done)

    _, (states, dones) = jax.lax.scan(one, (obs, state), jax.random.split(key_steps, max_steps))
    states = jax.tree.map(lambda first, rest: jnp.concatenate([first[None], rest]), state.boxman, states)
    end = int(np.argmax(dones)) + 2 if dones.any() else max_steps + 1
    return jax.tree.map(lambda x: np.asarray(x[:end]), states)


def cell_values(env, env_params, q, objects):
    """max over actions of `q` (a batch of observations to Q-values) with the player on each free cell and the
    objects at `objects`: (10, 10), NaN on walls, for `boxman.plots`."""
    cells = bx.FREE_CELLS
    boxman = bx.all_player_positions(bx.reset(jax.random.key(0), env_params.task, objects=objects))
    states = gymnax_env.EnvState(boxman, jnp.zeros(len(cells), jnp.int32))
    values = np.full(bx.BOARD.shape, np.nan)
    values[cells[:, 0], cells[:, 1]] = np.asarray(q(jax.vmap(env.get_obs)(states)).max(-1))
    return values


def duration(seconds):
    """Seconds as e.g. '1h 02m 03s'."""
    minutes, seconds = divmod(round(seconds), 60)
    hours, minutes = divmod(minutes, 60)
    return f'{hours}h {minutes:02d}m {seconds:02d}s' if hours else f'{minutes}m {seconds:02d}s'


def save_run(out, config, params, metrics, env, env_params, act, q, figures=True, extra=None, seconds=None,
             clock=None):
    """Write a trained run to `out`: the settings, the network weights, the learning curve, a greedy evaluation,
    a recorded greedy episode and the value of each cell (with its image unless not `figures`). `extra` maps
    file names to arrays to save as well, `seconds` is the training time, saved with the evaluation, and `clock` is
    `Progress`'s, saved with the learning curve. Without `params` or `metrics` those are left out. Returns the recorded episode."""
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    (out / 'config.json').write_text(json.dumps(config, indent=2))
    if params is not None:
        import flax
        (out / 'params.msgpack').write_bytes(flax.serialization.to_bytes(params))
    if metrics is not None:
        np.savez(out / 'history.npz', **history(metrics, config['LOG_EVERY'], clock))
    for name, arrays in (extra or {}).items():
        np.savez(out / name, **arrays)
    results = greedy_rollouts(env, env_params, act, jax.random.key(config['SEED'] + 1))
    if metrics is not None:  # a little under TOTAL_TIMESTEPS if that is not a whole number of updates
        results['training_steps'] = int(np.asarray(metrics['timesteps'])[-1])
    if seconds is not None:
        results['training_seconds'] = seconds
    results = {name: None if value != value else value for name, value in results.items()}  # JSON has no NaN
    (out / 'eval.json').write_text(json.dumps(results, indent=2))
    print(f'{out}: greedy evaluation {results}')
    episode = record_episode(env, env_params, act, jax.random.key(config['SEED'] + 2))
    bx.save_episode(out / 'episode.npz', episode)
    values = cell_values(env, env_params, q, episode.objects[0])
    np.savez(out / 'values.npz', values=values, objects=episode.objects[0])
    if figures:
        from boxman import plots, viz
        viz.trajectory(episode, out / 'trajectory.png', task=True)
        plots.value_surface(values, episode.objects[0], out / 'values.png',
                            label=config['TASK'][0].upper() + config['TASK'][1:])
    return episode
