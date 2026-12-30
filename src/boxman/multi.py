"""BoxMan with several pick-ups per episode, following a specification (as for LTL tasks): the game of `env.py`
with the objects picked up in turn, and a small automaton (a DFA, or reward machine) over the objects saying which
orders succeed and which fail.

    from boxman import env as bx, multi
    spec = multi.sequence(bx.BLUE, bx.SQUARE, avoid=bx.PURPLE)  # a blue object, then a square, never purple
    state = multi.reset(key, spec)
    state, reward, terminated = multi.step(key, state, action, respawn=True)
    obs = multi.observe(state)

A specification is arrays: `delta` (states x 6), the automaton state after picking up each object; `accepting` and
`rejecting` (states,), the states that end the episode in success or failure. It starts in state 0. Build one with
`task`, `sequence` or `all_of`, or give the arrays yourself; `pad` gives specifications the same number of states,
so that they can be vmapped together.

The rules are those of `env.py` (BoxMan-v1), except:
- Picking up an object moves the automaton and shows the collected frame. If the automaton then accepts (RMAX) or
  rejects (RMIN), the episode ends there. Otherwise the step gives RMIN and the next step, whatever the action,
  clears the frame (the player stays where it is) and play goes on.
- The object picked up leaves the board, or with `respawn` goes to a random free cell that no other object and not
  the player is on (unless the pick-up ends the episode).
`task(mask)` is the original game: the first pick-up ends the episode, exactly as in `env.step`.

`BoxMan` below is the gymnax version, made with `make`; the specification and `respawn` are in its params.
"""
from dataclasses import dataclass, field

import jax
import jax.numpy as jnp
import numpy as np

from boxman import env as bx, gymnax_env


@jax.tree_util.register_dataclass
@dataclass(frozen=True)
class Spec:
    delta: jax.Array      # (states, 6) int32: the automaton state after picking up each object
    accepting: jax.Array  # (states,) bool: success, the episode ends with RMAX
    rejecting: jax.Array  # (states,) bool: failure, the episode ends with RMIN


def _spec(delta, accepting, rejecting):
    return Spec(jnp.asarray(delta, jnp.int32), jnp.asarray(accepting, bool), jnp.asarray(rejecting, bool))


def _masks(masks, avoid):
    """The task masks and `avoid` (none by default) as arrays, checked."""
    masks = [np.asarray(mask, bool) for mask in [*masks, np.zeros(6, bool) if avoid is None else avoid]]
    if any(mask.shape != (6,) for mask in masks):
        raise ValueError(f'each task is a mask over the 6 objects, not of shapes {[mask.shape for mask in masks]}')
    return masks[:-1], masks[-1]


def sequence(*masks, avoid=None):
    """Pick up an object satisfying each task mask in turn. Objects in `avoid` fail at once; other objects that
    do not satisfy the next mask are allowed and change nothing."""
    masks, avoid = _masks(masks, avoid)
    n = len(masks)
    delta = np.tile(np.arange(n + 2)[:, None], (1, 6))  # states 0..n-1 in progress, n success, n+1 failure
    for i, mask in enumerate(masks):
        delta[i] = np.where(avoid, n + 1, np.where(mask, i + 1, i))
    return _spec(delta, np.arange(n + 2) == n, np.arange(n + 2) == n + 1)


def task(mask):
    """The original game: the first object picked up succeeds if it satisfies `mask` and fails if not."""
    return sequence(mask, avoid=~np.asarray(mask, bool))


def all_of(*masks, avoid=None):
    """Pick up objects satisfying every task mask, in any order (one object may satisfy several). Objects in `avoid`
    fail at once; the others change nothing."""
    masks, avoid = _masks(masks, avoid)
    n = len(masks)
    satisfies = np.array([[bool(mask[o]) for mask in masks] for o in range(6)])  # (6, n)
    bits = (satisfies * (1 << np.arange(n))).sum(axis=1)  # the masks each object satisfies, as a bit set
    done, fail = (1 << n) - 1, 1 << n  # states: the set of masks satisfied so far, and failure
    delta = np.array([[fail if s == fail or avoid[o] else s | bits[o] for o in range(6)] for s in range(fail + 1)])
    delta[done] = done  # success is final
    return _spec(delta, np.arange(fail + 1) == done, np.arange(fail + 1) == fail)


def pad(spec, states):
    """`spec` with unused states added, up to `states`, so that specifications of different sizes can be stacked
    and vmapped."""
    extra = states - spec.delta.shape[0]
    rows = jnp.tile(jnp.arange(spec.delta.shape[0], states, dtype=jnp.int32)[:, None], (1, 6))
    return Spec(jnp.concatenate([spec.delta, rows]), jnp.pad(spec.accepting, (0, extra)),
                jnp.pad(spec.rejecting, (0, extra)))


@jax.tree_util.register_dataclass
@dataclass(frozen=True)
class State:
    player: jax.Array     # (2,) int32, row and column
    objects: jax.Array    # (6, 2) int32, in the order of env.OBJECTS
    present: jax.Array    # (6,) bool, which objects are on the board
    task: jax.Array       # (6,) bool, the objects that would make progress now (for the visualiser's task panel)
    collected: jax.Array  # () int32, the object just picked up (the collected frame shows), or -1
    held: jax.Array       # () int32, the last object picked up (in the inventory), or -1
    action: jax.Array     # () int32, the action actually taken on the last step (after slipping), 4 after reset
    q: jax.Array          # () int32, the automaton state
    delta: jax.Array      # the specification (see `Spec`), kept in the state so that a recorded episode has it
    accepting: jax.Array
    rejecting: jax.Array


def wanted(delta, rejecting, q):
    """The objects whose pick-up from automaton state `q` makes progress without failing."""
    return (delta[q] != q) & ~rejecting[delta[q]]


def reset(key, spec, objects=None, player=None):
    """Start an episode as `env.reset` does (objects on distinct random free cells, the player on an independent
    one, unless fixed), with automaton state 0 and nothing in the inventory."""
    s = bx.reset(key, bx.ANY, objects, player)
    q = jnp.int32(0)
    return State(player=s.player, objects=s.objects, present=jnp.ones(6, bool),
                 task=wanted(spec.delta, spec.rejecting, q), collected=s.collected, held=jnp.int32(-1),
                 action=s.action, q=q, delta=spec.delta, accepting=spec.accepting, rejecting=spec.rejecting)


def step(key, state, action, slip_prob=0.0, respawn=False):
    """Take one step. Returns (state, reward, terminated). See the top of this file for the rules."""
    key_slip, key_direction = jax.random.split(key)  # as in env.step, so that the same key slips the same way
    key_spawn = jax.random.fold_in(key, 1)
    action = jnp.asarray(action, jnp.int32)
    slips = (action != bx.STAY) & (jax.random.uniform(key_slip) < slip_prob)
    action = jnp.where(slips, (action + jax.random.randint(key_direction, (), 1, 4, jnp.int32)) % 4, action)

    showing = state.collected >= 0  # the collected frame: this step only clears it
    on_object = jnp.all(state.objects == state.player, axis=1) & state.present
    picks_up = (action == bx.STAY) & on_object.any() & ~showing
    picked = jnp.argmax(on_object).astype(jnp.int32)
    target = state.player + jnp.asarray(bx.MOVES)[action]
    blocked = jnp.asarray(bx.BOARD)[target[0], target[1]] | showing

    q = jnp.where(picks_up, state.delta[state.q, picked], state.q)
    terminated = picks_up & (state.accepting[q] | state.rejecting[q])
    reward = jnp.where(picks_up & state.accepting[q], bx.RMAX, bx.RMIN).astype(jnp.float32)

    # The object picked up leaves the board, or respawns on a free cell no other object and not the player is on
    # (unless the episode is over).
    cells = jnp.asarray(bx.FREE_CELLS, jnp.int32)
    taken = jnp.any(jnp.all(cells[:, None] == state.objects[None], axis=2) & state.present, axis=1)
    taken |= jnp.all(cells == state.player, axis=1)
    cell = cells[jax.random.choice(key_spawn, len(cells), p=~taken / jnp.maximum((~taken).sum(), 1))]
    respawn = respawn & ~terminated
    moves = picks_up & respawn
    state = State(
        player=jnp.where(blocked, state.player, target),
        objects=jnp.where(moves, state.objects.at[picked].set(cell), state.objects),
        present=jnp.where(picks_up, state.present.at[picked].set(respawn), state.present),
        task=wanted(state.delta, state.rejecting, q),
        collected=jnp.where(picks_up, picked, -1),
        held=jnp.where(picks_up, picked, state.held),
        action=action,
        q=q,
        delta=state.delta,
        accepting=state.accepting,
        rejecting=state.rejecting,
    )
    return state, reward, terminated


def observe(state, sprites=bx.DEFAULT_SPRITES):
    """The 84x84x3 uint8 observation, as `env.observe` draws it, without the objects that have left the board."""
    return bx.observe(state, sprites, state.present)


# ---------------------------------------------------------------------------
# gymnax interface
# ---------------------------------------------------------------------------

@jax.tree_util.register_dataclass
@dataclass(frozen=True)
class EnvParams:
    spec: Spec = field(default_factory=lambda: task(bx.ANY))
    respawn: bool = False
    slip_prob: float = 0.0
    max_steps_in_episode: int = int(jnp.iinfo(jnp.int32).max)  # no time limit, as in training


class BoxMan(gymnax_env.BoxMan):
    """The multi-object game as a gymnax environment: `gymnax_env.BoxMan` with this file's rules. (Without
    `respawn`, a specification that needs more objects than are left never ends; set a time limit with
    `max_steps`.)"""

    @property
    def default_params(self):
        return EnvParams()

    def step_env(self, key, state, action, params):
        boxman, reward, terminated = step(key, state.boxman, action, params.slip_prob, params.respawn)
        state = gymnax_env.EnvState(boxman, state.time + 1)
        return self.get_obs(state), state, reward, terminated, {'discount': 1.0 - terminated,
                                                                'collected': boxman.collected}

    def reset_env(self, key, params):
        boxman = reset(key, params.spec, objects=self.objects, player=self.player)
        state = gymnax_env.EnvState(boxman, jnp.int32(0))
        return self.get_obs(state), state

    def get_obs(self, state, params=None, key=None):
        return observe(state.boxman, self.sprites)

    @property
    def name(self):
        return 'BoxManMulti'


def make(name='BoxMan-v1', spec=None, respawn=False, slip_prob=0.0, max_steps=None, **kwargs):
    """(environment, its params), as `gymnax_env.make` gives, with a specification (`task(env.ANY)` by default)
    and `respawn` in place of the task. `name` chooses the sprites; the other arguments (`objects`, `player`,
    `start_positions`, `random_player`) are as for `gym.BoxManEnv`."""
    sprites, _ = gymnax_env.VERSIONS[name]
    params = EnvParams(spec=task(bx.ANY) if spec is None else spec, respawn=bool(respawn), slip_prob=float(slip_prob),
                       **({} if max_steps is None else {'max_steps_in_episode': int(max_steps)}))
    return BoxMan(sprites, True, **kwargs), params
