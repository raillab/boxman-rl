"""Gymnasium interface to the JAX BoxMan in `env.py`: a single environment and a vmapped vector environment."""
from functools import partial

import gymnasium
import jax
import jax.numpy as jnp
import numpy as np
from gymnasium.spaces import Box, Discrete
from gymnasium.vector import AutoresetMode
from gymnasium.vector.utils import batch_space

from gym_boxman import env as bx

OBSERVATION_SPACE = Box(0, 255, bx.OBS_SHAPE, np.uint8)
ACTION_SPACE = Discrete(5)


def _fixed_start(objects, player, start_positions, random_player):
    """(objects, player) to pass to `reset` (None where they are random), from either `objects` and `player`
    given by name, or start positions given as one dict (see `env.start_positions`)."""
    if start_positions is not None:
        if objects is not None or player is not None:
            raise ValueError('give either objects and player, or start_positions, not both')
        player, objects = bx.start_positions(start_positions)
        return objects, None if random_player else player
    if isinstance(objects, dict):
        if sorted(objects) != sorted(bx.OBJECTS):
            raise ValueError(f'objects must give a cell for each of {bx.OBJECTS}')
        objects = [objects[name] for name in bx.OBJECTS]
    cells = ([] if objects is None else [tuple(cell) for cell in np.asarray(objects).reshape(6, 2)]) + \
            ([] if player is None else [tuple(np.asarray(player).reshape(2))])
    if any(bx.BOARD[cell] for cell in cells):
        raise ValueError('objects and the player must start on free cells, not walls')
    if objects is not None and len(set(cells[:6])) < 6:
        raise ValueError('objects must start on distinct cells')
    return (None if objects is None else np.asarray(objects).reshape(6, 2),
            None if player is None else np.asarray(player).reshape(2))


@partial(jax.jit, static_argnames=('sprites', 'end_on_pickup'))
def _step_one(key, state, action, slip_prob, sprites, end_on_pickup):
    state, reward, terminated = bx.step(key, state, action, slip_prob, end_on_pickup)
    return state, bx.observe(state, sprites), reward, terminated


_observe = jax.jit(bx.observe, static_argnames='sprites')


class BoxManEnv(gymnasium.Env):
    """BoxMan with 84x84 RGB observations and actions 0 north, 1 east, 2 south, 3 west, 4 stay / pick up.

    Args:
        task: boolean mask over `env.OBJECTS` (e.g. `env.BLUE & ~env.SQUARE`).
        slip_prob: probability that a move is replaced by one of the other three directions.
        max_steps: optional time limit; episodes past it are truncated. There is none in training.
        objects: optional fixed start cells for the objects, as a dict from each name in `env.OBJECTS` to (row,
            column), or a (6, 2) array in that order. By default they go on distinct random free cells.
        player: optional fixed start cell for the player, (row, column). By default it goes on a random free
            cell, chosen independently of the objects, so it can start on one.
        start_positions: optional fixed start positions, a dict from 'player' and each object to its cell, in
            any order ('crate' may stand for 'square'; see `env.start_positions`). Use instead of `objects` and
            `player`.
        random_player: with `start_positions`, still place the player at random (the reference's default,
            `changePlayerPos=True`).
        sprites: 'kenney' (the default: the board drawn with the Kenney sprites the visualiser uses) or
            'original' (observations as in the reference, for comparison with the published results).
        end_on_pickup: True (the default, BoxMan-v1) ends the episode on the pick-up step, with the final reward;
            False (BoxMan-v0, as in the reference) ends it one step later, whatever the action.
    """

    metadata = {'render_modes': ['rgb_array'], 'render_fps': 5}

    def __init__(self, task=bx.ANY, slip_prob=0.0, max_steps=None, objects=None, player=None, start_positions=None,
                 random_player=True, render_mode=None, sprites=bx.DEFAULT_SPRITES, end_on_pickup=True):
        bx._load_tables(sprites)  # fails early on an unknown name
        self.sprites = sprites
        self.end_on_pickup = bool(end_on_pickup)
        self.task = np.asarray(task, bool)
        self.slip_prob = float(slip_prob)
        self.max_steps = max_steps
        self.render_mode = render_mode
        self.observation_space = OBSERVATION_SPACE
        self.action_space = ACTION_SPACE
        objects, player = _fixed_start(objects, player, start_positions, random_player)
        self._reset = jax.jit(partial(bx.reset, objects=objects, player=player))
        self.state = None
        self._observation = None

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        self._key = jax.random.key(self.np_random.integers(2 ** 32))
        self._key, key = jax.random.split(self._key)
        self.state = self._reset(key, self.task)
        self._steps = 0
        self._observation = np.asarray(_observe(self.state, sprites=self.sprites))
        return self._observation, {}

    def step(self, action):
        self._key, key = jax.random.split(self._key)
        self.state, observation, reward, terminated = _step_one(key, self.state, int(action), self.slip_prob,
                                                                self.sprites, self.end_on_pickup)
        self._steps += 1
        terminated = bool(terminated)
        truncated = self.max_steps is not None and self._steps >= self.max_steps and not terminated
        self._observation = np.asarray(observation)
        return self._observation, float(reward), terminated, truncated, {}

    def render(self):
        if self.render_mode == 'rgb_array':
            return self._observation


class BoxManVectorEnv(gymnasium.vector.VectorEnv):
    """`num_envs` copies of BoxMan stepped together with `vmap`.

    `task` is one mask for all environments or one per environment, shape (num_envs, 6). `autoreset_mode` is
    Gymnasium's NEXT_STEP (the default: the step after an episode ends resets that environment and ignores its
    action) or SAME_STEP (the reset happens in the same step; the last observation is in `info['final_obs']`).
    The other arguments are as for `BoxManEnv`.
    """

    def __init__(self, num_envs, task=bx.ANY, slip_prob=0.0, max_steps=None, objects=None, player=None,
                 start_positions=None, random_player=True, autoreset_mode=AutoresetMode.NEXT_STEP,
                 sprites=bx.DEFAULT_SPRITES, end_on_pickup=True):
        bx._load_tables(sprites)  # fails early on an unknown name
        observe = jax.vmap(partial(bx.observe, sprites=sprites))
        autoreset_mode = AutoresetMode(autoreset_mode)
        if autoreset_mode == AutoresetMode.DISABLED:
            raise ValueError('autoreset_mode must be NEXT_STEP or SAME_STEP')
        self.metadata = {'autoreset_mode': autoreset_mode}
        self.num_envs = num_envs
        self.tasks = np.broadcast_to(np.asarray(task, bool), (num_envs, 6))
        self.slip_prob = float(slip_prob)
        self.max_steps = max_steps
        self.end_on_pickup = end_on_pickup = bool(end_on_pickup)
        self.single_observation_space = OBSERVATION_SPACE
        self.single_action_space = ACTION_SPACE
        self.observation_space = batch_space(OBSERVATION_SPACE, num_envs)
        self.action_space = batch_space(ACTION_SPACE, num_envs)

        objects, player = _fixed_start(objects, player, start_positions, random_player)
        reset_one = partial(bx.reset, objects=objects, player=player)
        same_step = autoreset_mode == AutoresetMode.SAME_STEP
        limit = jnp.iinfo(jnp.int32).max if max_steps is None else max_steps

        def reset_all(key, tasks):
            states = jax.vmap(reset_one)(jax.random.split(key, num_envs), tasks)
            return states, observe(states)

        def where(mask, a, b):
            return jax.tree.map(lambda x, y: jnp.where(mask.reshape((-1,) + (1,) * (x.ndim - 1)), x, y), a, b)

        def step_all(key, states, steps, needs_reset, actions, tasks, slip_prob):
            key_step, key_reset = jax.random.split(key)
            stepped, rewards, terminated = jax.vmap(partial(bx.step, end_on_pickup=end_on_pickup),
                                                    in_axes=(0, 0, 0, None))(
                jax.random.split(key_step, num_envs), states, actions, slip_prob)
            fresh = jax.vmap(reset_one)(jax.random.split(key_reset, num_envs), tasks)
            steps = steps + 1
            truncated = (steps >= limit) & ~terminated
            if same_step:
                done = terminated | truncated
                final_observations = observe(stepped)
                states = where(done, fresh, stepped)
                steps = jnp.where(done, 0, steps)
                return states, observe(states), rewards, terminated, truncated, steps, final_observations
            states = where(needs_reset, fresh, stepped)
            rewards = jnp.where(needs_reset, 0.0, rewards)
            terminated = terminated & ~needs_reset
            truncated = truncated & ~needs_reset
            steps = jnp.where(needs_reset, 0, steps)
            return states, observe(states), rewards, terminated, truncated, steps, None

        self._reset_all = jax.jit(reset_all)
        self._step_all = jax.jit(step_all)
        self.states = None

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        self._key = jax.random.key(self.np_random.integers(2 ** 32))
        self._key, key = jax.random.split(self._key)
        self.states, observations = self._reset_all(key, self.tasks)
        self._steps = jnp.zeros(self.num_envs, jnp.int32)
        self._needs_reset = jnp.zeros(self.num_envs, bool)
        return np.asarray(observations), {}

    def step(self, actions):
        self._key, key = jax.random.split(self._key)
        (self.states, observations, rewards, terminated, truncated, self._steps, final_observations) = \
            self._step_all(key, self.states, self._steps, self._needs_reset, jnp.asarray(actions, jnp.int32),
                           self.tasks, self.slip_prob)
        self._needs_reset = terminated | truncated
        terminated, truncated = np.asarray(terminated), np.asarray(truncated)
        info = {}
        if final_observations is not None:
            done = terminated | truncated
            info = {'final_obs': np.asarray(final_observations), '_final_obs': done}
        return np.asarray(observations), np.asarray(rewards), terminated, truncated, info

