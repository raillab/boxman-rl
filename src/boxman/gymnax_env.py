"""BoxMan with the gymnax interface (github.com/RobertTLange/gymnax, version 1.0), the interface that pure-JAX RL
code such as PureJaxRL is written for:

    from boxman import gymnax_env
    env, env_params = gymnax_env.make('BoxMan-v1', objects=env.PAPER_OBJECTS)
    obs, state = env.reset(key, env_params)
    obs, state, reward, done, info = env.step(key, state, action, env_params)

`step` starts a new episode wherever one ends; `done` is `info['terminated'] | info['truncated']`, and the
observation the episode ended on is in `info['final_observation']`. `info['collected']` is the object picked up
on the step (whose collected frame the observation shows; an index into `env.OBJECTS`), or -1, so that experience
can be relabelled for other tasks. The settings that may differ between environments in a batch (the task, the slip
probability and the time limit) are in `env_params`, so they can be vmapped; the sprites, the rule for ending an
episode and fixed start cells are fixed when the environment is made.

It follows gymnax without importing it, as gymnax pins older versions of JAX and Gymnasium than this package uses.
`LogWrapper` is a copy of gymnax's (Apache 2.0), which PureJaxRL uses to log episode returns.
"""
from dataclasses import dataclass, field
from functools import partial

import jax
import jax.numpy as jnp
import numpy as np

from boxman import env as bx

VERSIONS = {'BoxMan-v0': ('original', False), 'BoxMan-v1': ('kenney', True)}  # sprites, end_on_pickup


class Discrete:
    """gymnax's discrete space: the integers 0 to n - 1."""

    def __init__(self, n):
        self.n, self.shape, self.dtype = n, (), jnp.int32

    def sample(self, key):
        return jax.random.randint(key, self.shape, 0, self.n, self.dtype)


class Box:
    """gymnax's box space: arrays of `shape` with values from `low` to `high`."""

    def __init__(self, low, high, shape, dtype):
        self.low, self.high, self.shape, self.dtype = low, high, shape, dtype

    def sample(self, key):
        return jax.random.randint(key, self.shape, self.low, self.high + 1).astype(self.dtype)


@jax.tree_util.register_dataclass
@dataclass(frozen=True)
class EnvParams:
    task: jax.Array = field(default_factory=lambda: jnp.asarray(bx.ANY))  # (6,) bool mask over env.OBJECTS
    slip_prob: float = 0.0
    max_steps_in_episode: int = int(jnp.iinfo(jnp.int32).max)  # no time limit, as in training


@jax.tree_util.register_dataclass
@dataclass(frozen=True)
class EnvState:
    boxman: bx.State
    time: jax.Array  # steps since the episode started


class BoxMan:
    """BoxMan as a gymnax environment, with the arguments of `gym.BoxManEnv` that are fixed when it is made."""

    def __init__(self, sprites=bx.DEFAULT_SPRITES, end_on_pickup=True, objects=None, player=None,
                 start_positions=None, random_player=True):
        bx._load_tables(sprites)  # fails early on an unknown name
        self.sprites, self.end_on_pickup = sprites, bool(end_on_pickup)
        self.objects, self.player = bx.fixed_start(objects, player, start_positions, random_player)

    @property
    def default_params(self):
        return EnvParams()

    @partial(jax.jit, static_argnums=0)
    def step(self, key, state, action, params=None):
        """One step in every way like gymnax's: a new episode starts wherever one ends."""
        params = self.default_params if params is None else params
        key_step, key_reset = jax.random.split(key)
        obs_st, state_st, reward, terminated, info = self.step_env(key_step, state, action, params)
        truncated = (state_st.time >= params.max_steps_in_episode) & ~terminated
        done = terminated | truncated
        obs_re, state_re = self.reset_env(key_reset, params)
        state = jax.tree.map(lambda x, y: jax.lax.select(done, x, y), state_re, state_st)
        obs = jax.lax.select(done, obs_re, obs_st)
        info = {**info, 'terminated': terminated, 'truncated': truncated, 'final_observation': obs_st}
        return obs, state, reward, done, info

    @partial(jax.jit, static_argnums=0)
    def reset(self, key, params=None):
        return self.reset_env(key, self.default_params if params is None else params)

    def step_env(self, key, state, action, params):
        """One step without starting a new episode: (obs, state, reward, terminated, info)."""
        boxman, reward, terminated = bx.step(key, state.boxman, action, params.slip_prob, self.end_on_pickup)
        state = EnvState(boxman, state.time + 1)
        return self.get_obs(state), state, reward, terminated, {'discount': 1.0 - terminated,
                                                                'collected': boxman.collected}

    def reset_env(self, key, params):
        state = EnvState(bx.reset(key, params.task, objects=self.objects, player=self.player), jnp.int32(0))
        return self.get_obs(state), state

    def get_obs(self, state, params=None, key=None):
        return bx.observe(state.boxman, self.sprites)

    @property
    def name(self):
        return 'BoxMan'

    @property
    def num_actions(self):
        return len(bx.MOVES)

    def action_space(self, params=None):
        return Discrete(len(bx.MOVES))

    def observation_space(self, params=None):
        return Box(0, 255, bx.OBS_SHAPE, jnp.uint8)


def make(name='BoxMan-v1', task=bx.ANY, slip_prob=0.0, max_steps=None, **kwargs):
    """(environment, its params), as `gymnax.make` gives. `name` is 'BoxMan-v1' or 'BoxMan-v0' (as for
    `gymnasium.make`); `task`, `slip_prob` and `max_steps` go into the params, and the other arguments (`objects`,
    `player`, `start_positions`, `random_player`) are as for `gym.BoxManEnv`."""
    sprites, end_on_pickup = VERSIONS[name]
    params = EnvParams(task=jnp.asarray(np.asarray(task, bool)), slip_prob=float(slip_prob),
                       **({} if max_steps is None else {'max_steps_in_episode': int(max_steps)}))
    return BoxMan(sprites, end_on_pickup, **kwargs), params


class GymnaxWrapper:
    """Base class for gymnax wrappers."""

    def __init__(self, env):
        self._env = env

    def __getattr__(self, name):  # proxy access to the attributes of the wrapped environment
        return getattr(self._env, name)


@jax.tree_util.register_dataclass
@dataclass(frozen=True)
class LogEnvState:
    env_state: EnvState
    episode_returns: jax.Array
    episode_lengths: jax.Array
    returned_episode_returns: jax.Array
    returned_episode_lengths: jax.Array
    returned_episode_valid: jax.Array


class LogWrapper(GymnaxWrapper):
    """Log episode returns and lengths (gymnax's): `info['returned_episode']` marks a step that ended an episode,
    and `info['returned_episode_returns']` and `['returned_episode_lengths']` hold the last finished episode's."""

    @partial(jax.jit, static_argnums=0)
    def reset(self, key, params=None):
        obs, env_state = self._env.reset(key, params)
        state = LogEnvState(env_state, jnp.float32(0), jnp.int32(0), jnp.float32(0), jnp.int32(0), jnp.bool_(False))
        return obs, state

    @partial(jax.jit, static_argnums=0)
    def step(self, key, state, action, params=None):
        obs, env_state, reward, done, info = self._env.step(key, state.env_state, action, params)
        new_episode_return = state.episode_returns + reward
        new_episode_length = state.episode_lengths + 1
        state = LogEnvState(
            env_state=env_state,
            episode_returns=new_episode_return * (1 - done),
            episode_lengths=new_episode_length * (1 - done),
            returned_episode_returns=state.returned_episode_returns * (1 - done) + new_episode_return * done,
            returned_episode_lengths=state.returned_episode_lengths * (1 - done) + new_episode_length * done,
            returned_episode_valid=state.returned_episode_valid | done,
        )
        info = {**info, 'returned_episode_returns': state.returned_episode_returns,
                'returned_episode_lengths': state.returned_episode_lengths, 'returned_episode': done,
                'returned_episode_valid': state.returned_episode_valid}
        return obs, state, reward, done, info
