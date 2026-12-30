"""Gymnasium interface to the JAX BoxMan in `env.py`: a single environment and a vmapped vector environment."""
from functools import partial

import gymnasium
import jax
import jax.numpy as jnp
import numpy as np
from gymnasium.spaces import Box, Discrete
from gymnasium.vector import AutoresetMode
from gymnasium.vector.utils import batch_space

from boxman import env as bx


def spaces():
    """New (observation, action) spaces: each environment has its own, as a space holds its random state."""
    return Box(0, 255, bx.OBS_SHAPE, np.uint8), Discrete(len(bx.MOVES))


@partial(jax.jit, static_argnames=('sprites', 'end_on_pickup'))
def _step_one(key, state, action, slip_prob, sprites, end_on_pickup):
    state, reward, terminated = bx.step(key, state, action, slip_prob, end_on_pickup)
    return state, bx.observe(state, sprites), reward, terminated


_observe = jax.jit(bx.observe, static_argnames='sprites')


class BoxManEnv(gymnasium.Env):
    """BoxMan with 84x84 RGB observations and actions 0 north, 1 east, 2 south, 3 west, 4 stay / pick up.

    Args:
        task: boolean mask over `env.OBJECTS` (e.g. `env.BLUE & ~env.SQUARE`).
        slip_prob: probability that a move (actions 0-3) is replaced by one of the other three directions, chosen
            uniformly; stay (4) never slips. 0 by default. This is `SlipAction` from the extension code.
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
        self.observation_space, self.action_space = spaces()
        objects, player = bx.fixed_start(objects, player, start_positions, random_player)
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
        return self._observation, float(reward), terminated, truncated, {'collected': int(self.state.collected)}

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
        task = np.asarray(task, bool)
        if task.shape not in [(len(bx.OBJECTS),), (num_envs, len(bx.OBJECTS))]:
            raise ValueError(f'task must be one mask over the {len(bx.OBJECTS)} objects, or one per environment, not an '
                             f'array of shape {task.shape}')
        self.tasks = np.broadcast_to(task, (num_envs, len(bx.OBJECTS)))
        self.slip_prob = float(slip_prob)
        self.max_steps = max_steps
        self.end_on_pickup = end_on_pickup = bool(end_on_pickup)
        self.single_observation_space, self.single_action_space = spaces()
        self.observation_space = batch_space(self.single_observation_space, num_envs)
        self.action_space = batch_space(self.single_action_space, num_envs)

        objects, player = bx.fixed_start(objects, player, start_positions, random_player)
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
                return (states, observe(states), rewards, terminated, truncated, steps, final_observations,
                        stepped.collected)
            states = where(needs_reset, fresh, stepped)
            rewards = jnp.where(needs_reset, 0.0, rewards)
            terminated = terminated & ~needs_reset
            truncated = truncated & ~needs_reset
            steps = jnp.where(needs_reset, 0, steps)
            collected = jnp.where(needs_reset, -1, stepped.collected)
            return states, observe(states), rewards, terminated, truncated, steps, None, collected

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
        (self.states, observations, rewards, terminated, truncated, self._steps, final_observations, collected) = \
            self._step_all(key, self.states, self._steps, self._needs_reset, jnp.asarray(actions, jnp.int32),
                           self.tasks, self.slip_prob)
        self._needs_reset = terminated | truncated
        terminated, truncated = np.asarray(terminated), np.asarray(truncated)
        info = {'collected': np.asarray(collected), '_collected': np.ones(self.num_envs, bool)}
        if final_observations is not None:
            done = terminated | truncated
            info.update(final_obs=np.asarray(final_observations), _final_obs=done)
        return np.asarray(observations), np.asarray(rewards), terminated, truncated, info

