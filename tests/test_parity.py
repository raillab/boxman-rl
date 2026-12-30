import dataclasses
import json
import random
import time
from collections import deque
from functools import partial

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from scipy.stats import chi2_contingency

from boxman import env as bx

ref = bx.import_reference()
CollectEnv, SlipAction = ref.CollectEnv, ref.SlipAction
# gym 0.26's ObservationWrapper expects the new reset API, so apply WarpFrame's resize directly.
warp = ref.WarpFrame(CollectEnv()).observation

# The start positions used throughout the extension code (e.g. extension/exp_convergence.py).
EXTENSION_START_POSITIONS = {
    "crate_beige": (3, 4),
    "player": (6, 3),
    "circle_purple": (7, 7),
    "circle_beige": (1, 7),
    "crate_blue": (1, 1),
    "crate_purple": (8, 1),
    "circle_blue": (1, 8),
}
# Where the reference really puts things with those positions (see the quirk test), by name, for the JAX version.
PAPER_START = {"player": (3, 4), **bx.PAPER_OBJECTS}

step = jax.jit(partial(bx.step, end_on_pickup=False))  # the reference's rules (BoxMan-v0)
observe = jax.jit(partial(bx.observe, sprites="original"))  # the reference's sprites


def ref_positions(env):
    """Player and object positions of a reference env, objects in the original order."""
    env = env.unwrapped
    by_name = {sprite.name: tuple(int(c) for c in sprite.position) for sprite in env.collectibles}
    return tuple(int(c) for c in env.player.position), [by_name[name] for name in bx.OBJECTS]


def ref_place(env, player, objects):
    """Put the player and objects of a freshly reset reference env on the given cells."""
    env = env.unwrapped
    env.player.reset(tuple(player))
    by_name = {sprite.name: sprite for sprite in env.collectibles}
    for name, position in zip(bx.OBJECTS, objects):
        by_name[name].reset(tuple(position))


def ref_observation(env):
    """The 400x400 frame the reference draws."""
    env = env.unwrapped
    return env._draw_screen(env._surface)


def ref_env_with_task():
    """A reference env whose goal condition follows a mask that can be changed between episodes."""
    task = {"mask": bx.ANY}
    env = CollectEnv(goal_condition=lambda x: bool(task["mask"][bx.OBJECTS.index(x.name)]))
    return env, task


def path_to(start, goal):
    """Shortest list of moves from start to goal, avoiding walls."""
    previous = {tuple(start): None}
    queue = deque([tuple(start)])
    while queue:
        cell = queue.popleft()
        if cell == tuple(goal):
            break
        for action, (dr, dc) in enumerate(bx.MOVES[:4]):
            nxt = (cell[0] + dr, cell[1] + dc)
            if not bx.BOARD[nxt] and nxt not in previous:
                previous[nxt] = (cell, action)
                queue.append(nxt)
    actions, cell = [], tuple(goal)
    while previous[cell] is not None:
        cell, action = previous[cell]
        actions.append(action)
    return actions[::-1]


# ---------------------------------------------------------------------------
# The reference runs, and behaves as expected
# ---------------------------------------------------------------------------

def test_reference_runs():
    env = CollectEnv()
    random.seed(0)
    raw = env.reset()
    assert raw.shape == (400, 400, 3)
    assert (raw == ref_observation(env)).all()
    obs = warp(raw)
    assert obs.shape == (84, 84, 3) and obs.dtype == np.uint8
    for _ in range(200):
        raw, reward, done, info = env.step(random.randrange(5))
        assert warp(raw).shape == (84, 84, 3)
        if done:
            env.reset()


def test_reference_board_and_walls():
    env = CollectEnv()
    board = env.board
    assert ((board == "#") == bx.BOARD).all()
    assert (board[0] == "#").all() and (board[-1] == "#").all()
    assert (board[:, 0] == "#").all() and (board[:, -1] == "#").all()
    inner = {tuple(int(c) for c in p) for p in np.argwhere(board[1:-1, 1:-1] == "#") + 1}
    assert inner == {(3, 5), (4, 4), (4, 5), (5, 3), (5, 4), (6, 4)}
    assert [tuple(map(int, p)) for p in env.free_spaces] == [tuple(map(int, p)) for p in bx.FREE_CELLS]

    # Moving into a wall leaves the agent where it is; stay off an object does nothing.
    env.reset()
    ref_place(env, (1, 1), [(8, 8), (8, 7), (8, 6), (7, 8), (7, 7), (7, 6)])
    for action, expected in [(0, (1, 1)), (3, (1, 1)), (4, (1, 1)), (1, (1, 2)), (2, (2, 2))]:
        _, reward, done, _ = env.step(action)
        assert ref_positions(env)[0] == expected
        assert reward == -0.1 and not done
    ref_place(env, (4, 3), [(8, 8), (8, 7), (8, 6), (7, 8), (7, 7), (7, 6)])
    env.step(1)  # (4, 4) is wall
    assert ref_positions(env)[0] == (4, 3)


@pytest.mark.parametrize("index", range(6))
@pytest.mark.parametrize("satisfied", [True, False])
def test_reference_pickup(index, satisfied):
    name = bx.OBJECTS[index]
    env = CollectEnv(goal_condition=lambda x: (x.name == name) == satisfied)
    env.reset()
    objects = [(8, 8), (8, 7), (8, 6), (7, 8), (7, 7), (7, 6)]
    ref_place(env, (1, 1), objects)
    env.step(4)
    for action in path_to((1, 1), objects[index]):
        _, reward, done, _ = env.step(action)
        assert (reward, done) == (-0.1, False)
    assert ref_positions(env)[0] == objects[index]
    obs, reward, done, _ = env.step(4)
    assert (reward, done) == (-0.1, False)
    # The "collected" frame is one fixed full-screen image per object.
    collected_frame = obs
    obs, reward, done, _ = env.step(random.randrange(5))
    assert done and reward == (2 if satisfied else -0.1)
    assert (obs == collected_frame).all()


def test_reference_fixed_start_positions_quirk():
    """Fixed start positions go to sprites by sorted key against sorted sprite name, not by name.

    Sorted keys:    circle_beige circle_blue circle_purple crate_beige crate_blue   crate_purple  player
    Sorted sprites: circle_beige circle_blue circle_purple player      square_beige square_blue   square_purple
    """
    landed = {
        "square_purple": (6, 3),  # the 'player' entry
        "circle_purple": (7, 7),
        "square_beige": (1, 1),   # the 'crate_blue' entry
        "circle_beige": (1, 7),
        "square_blue": (8, 1),    # the 'crate_purple' entry
        "circle_blue": (1, 8),
    }
    env = CollectEnv(start_positions=EXTENSION_START_POSITIONS, changePlayerPos=False)
    raw = env.reset()
    player, objects = ref_positions(env)
    assert player == (3, 4)  # the 'crate_beige' entry
    assert dict(zip(bx.OBJECTS, objects)) == landed

    # That is the papers' layout; given it by name, the JAX version draws the same picture.
    assert landed == bx.PAPER_OBJECTS
    jax_player, jax_objects = bx.start_positions(PAPER_START)
    assert tuple(jax_player) == player and [tuple(o) for o in jax_objects] == objects
    state = bx.reset(jax.random.key(0), bx.ANY, objects=jax_objects, player=jax_player)
    assert np.abs(np.asarray(observe(state), int) - warp(raw)).max() <= 1

    # The JAX version matches by name, whatever the order of the keys, with 'crate' standing for 'square'.
    jax_player, jax_objects = bx.start_positions(EXTENSION_START_POSITIONS)
    named = {key.replace("crate_", "square_"): cell for key, cell in EXTENSION_START_POSITIONS.items()}
    assert tuple(jax_player) == named["player"] == (6, 3)
    assert [tuple(o) for o in jax_objects] == [named[name] for name in bx.OBJECTS]
    shuffled = dict(reversed(list(EXTENSION_START_POSITIONS.items())))
    assert all((a == b).all() for a, b in zip(bx.start_positions(shuffled), bx.start_positions(EXTENSION_START_POSITIONS)))
    for bad in [{**PAPER_START, "square_blue": (8, 1), "crate_blue": (8, 1)}, {"player": (1, 1)},
                {**PAPER_START, "triangle_red": (2, 2)}]:
        with pytest.raises(ValueError):
            bx.start_positions(bad)

    # With the default changePlayerPos=True (as in the extension's training code) the player is random.
    env = CollectEnv(start_positions=EXTENSION_START_POSITIONS)
    random.seed(1)
    players = set()
    for _ in range(50):
        env.reset()
        player, new_objects = ref_positions(env)
        players.add(player)
        assert new_objects == objects
    assert len(players) > 10


def test_reference_slip():
    """SlipAction: with prob slip_prob a move becomes one of the other three directions; stay never slips."""
    env = SlipAction(CollectEnv(), slip_prob=0.3)
    np.random.seed(0)
    n = 20000
    for action in range(4):
        counts = np.bincount([env.perturb_action(action) for _ in range(n)], minlength=5) / n
        expected = np.full(5, 0.1)
        expected[action] = 0.7
        expected[4] = 0.0
        assert np.abs(counts - expected).max() < 0.015
    assert all(env.perturb_action(4) == 4 for _ in range(1000))


# ---------------------------------------------------------------------------
# The JAX version agrees with the reference
# ---------------------------------------------------------------------------

def check_same(env, state, raw, reward=None, done=None, jax_reward=None, terminated=None):
    if env.goal is None:  # after a pick-up the reference moves its sprites to (0, 0)
        player, objects = ref_positions(env)
        assert tuple(np.asarray(state.player)) == player
        assert [tuple(o) for o in np.asarray(state.objects)] == objects
    assert np.abs(np.asarray(observe(state), int) - warp(raw)).max() <= 1
    if reward is not None:
        assert float(jax_reward) == pytest.approx(reward)
        assert bool(terminated) == done


def run_both(env, task, mask, seed, actions):
    """Reset both environments to the same start and feed them the same actions until the episode ends."""
    task["mask"] = mask
    random.seed(seed)
    raw = env.reset()
    player, objects = ref_positions(env)
    state = bx.reset(jax.random.key(seed), mask, objects=np.array(objects), player=np.array(player))
    check_same(env, state, raw)
    key = jax.random.key(seed)
    for t, action in enumerate(actions):
        raw, reward, done, _ = env.step(int(action))
        state, jax_reward, terminated = step(jax.random.fold_in(key, t), state, action)
        check_same(env, state, raw, reward, done, jax_reward, terminated)
        if done:
            return reward
    return None


def test_parity_random_actions():
    env, task = ref_env_with_task()
    rng = np.random.default_rng(0)
    endings = []
    for seed in range(40):
        mask = rng.random(6) < 0.5
        endings.append(run_both(env, task, mask, seed, rng.integers(5, size=60)))
    print(f"\nrandom-action episodes ending in 2 / -0.1 / not ended: "
          f"{endings.count(2)} / {endings.count(-0.1)} / {endings.count(None)}")


@pytest.mark.parametrize("index", range(6))
def test_parity_scripted_pickups(index):
    """Walk to each object and pick it up, for a task it satisfies and one it does not."""
    env, task = ref_env_with_task()
    rng = np.random.default_rng(index)
    for seed in range(100 * index, 100 * index + 6):
        random.seed(seed)
        env.reset()
        player, objects = ref_positions(env)
        # Walk there, sometimes staying on an empty cell on the way, which does nothing.
        actions, cell = [], player
        for move in path_to(player, objects[index]):
            if rng.random() < 0.3 and cell not in objects:
                actions.append(4)
            actions.append(move)
            cell = (cell[0] + bx.MOVES[move][0], cell[1] + bx.MOVES[move][1])
        actions += [4, rng.integers(5)]
        for satisfied in (True, False):
            mask = np.zeros(6, bool)
            mask[index] = True
            mask = mask if satisfied else ~mask
            assert run_both(env, task, mask, seed, actions) == (2 if satisfied else -0.1)


def test_start_position_distribution():
    n = 3000
    env = CollectEnv()
    random.seed(0)
    ref_objects, ref_players = [], []
    for _ in range(n):
        env.reset()
        player, objects = ref_positions(env)
        ref_players.append(player)
        ref_objects.append(objects)
    ref_players, ref_objects = np.array(ref_players), np.array(ref_objects)

    keys = jax.random.split(jax.random.key(0), n)
    states = jax.vmap(bx.reset, in_axes=(0, None))(keys, bx.ANY)
    jax_players, jax_objects = np.asarray(states.player), np.asarray(states.objects)

    def cell_index(positions):
        return positions[..., 0] * 10 + positions[..., 1]

    # Objects are always on distinct free cells; the player is on a free cell.
    for objects in (ref_objects, jax_objects):
        cells = cell_index(objects)
        assert all(len(set(row)) == 6 for row in cells)
        assert not bx.BOARD[objects[..., 0], objects[..., 1]].any()
    assert not bx.BOARD[jax_players[:, 0], jax_players[:, 1]].any()

    # Each object's cell, and the player's, follow the same distribution in both.
    for which in range(7):
        a = cell_index(ref_objects[:, which] if which < 6 else ref_players)
        b = cell_index(jax_objects[:, which] if which < 6 else jax_players)
        cells = np.union1d(a, b)
        table = np.array([[np.sum(a == c) for c in cells], [np.sum(b == c) for c in cells]])
        assert chi2_contingency(table).pvalue > 1e-3
        assert len(cells) == 58

    # The player starts on an object about 6/58 of the time in both.
    on_object = [np.mean((objects == players[:, None]).all(-1).any(-1))
                 for objects, players in ((ref_objects, ref_players), (jax_objects, jax_players))]
    print(f"\nplayer starts on an object: reference {on_object[0]:.3f}, jax {on_object[1]:.3f}, "
          f"expected {6 / 58:.3f}")
    for p in on_object:
        assert abs(p - 6 / 58) < 0.02


@pytest.mark.parametrize("slip_prob", [0.0, 0.2, 0.6])
def test_slip_distribution(slip_prob):
    n = 6000
    env = SlipAction(CollectEnv(), slip_prob=slip_prob)
    np.random.seed(1)
    state = bx.reset(jax.random.key(0), bx.ANY, objects=bx.FREE_CELLS[-6:], player=(2, 2))
    keys = jax.random.split(jax.random.key(1), n)
    for action in range(5):
        ref_actions = np.array([env.perturb_action(action) for _ in range(n)])
        new_states, _, _ = jax.vmap(bx.step, in_axes=(0, None, None, None))(keys, state, action, slip_prob)
        moved = np.asarray(new_states.player) - np.array([2, 2])
        jax_actions = np.array([next(a for a, m in enumerate(bx.MOVES) if (m == d).all()) for d in moved])
        assert (jax_actions == np.asarray(new_states.action)).all()
        ref_counts = np.bincount(ref_actions, minlength=5)
        jax_counts = np.bincount(jax_actions, minlength=5)
        if action == 4 or slip_prob == 0:
            assert ref_counts[action] == jax_counts[action] == n
            continue
        assert ref_counts[4] == jax_counts[4] == 0
        assert chi2_contingency(np.stack([ref_counts[:4], jax_counts[:4]])).pvalue > 1e-3


# ---------------------------------------------------------------------------
# JAX-specific checks
# ---------------------------------------------------------------------------

def test_vmap_over_tasks():
    """One environment, many tasks: picking up the blue square pays only for tasks that want it."""
    tasks = jnp.stack([bx.BLUE, bx.SQUARE & ~bx.BLUE, bx.BLUE & bx.SQUARE, ~bx.BLUE, bx.ANY, bx.BLUE ^ bx.SQUARE])
    objects = np.array([(1, 1), (1, 2), (1, 3), (1, 4), (2, 2), (1, 6)])  # square_blue at (2, 2)

    def episode(task):
        state = bx.reset(jax.random.key(0), task, objects=objects, player=(2, 1))
        state, r1, t1 = step(jax.random.key(1), state, 1)
        state, r2, t2 = step(jax.random.key(2), state, 4)
        state, r3, t3 = step(jax.random.key(3), state, 0)
        return jnp.stack([r1, r2, r3]), jnp.stack([t1, t2, t3])

    rewards, terminated = jax.jit(jax.vmap(episode))(tasks)
    np.testing.assert_allclose(rewards[:, :2], -0.1)
    np.testing.assert_allclose(rewards[:, 2], [2, -0.1, 2, -0.1, 2, -0.1])
    assert (np.asarray(terminated) == [False, False, True]).all()


def test_end_on_pickup():
    """BoxMan-v1: the pick-up step itself ends the episode with the final reward and shows the collected frame."""
    objects = np.array([(1, 1), (1, 2), (1, 3), (1, 4), (2, 2), (1, 6)])  # square_blue at (2, 2)
    v1_step = jax.jit(bx.step)  # the default
    for task, final_reward in [(bx.BLUE, 2.0), (bx.CIRCLE, -0.1)]:
        state = bx.reset(jax.random.key(0), task, objects=objects, player=(2, 1))
        state, reward, terminated = v1_step(jax.random.key(1), state, 4)  # stay off an object: nothing happens
        assert reward == pytest.approx(-0.1) and not terminated and state.collected == -1
        state, reward, terminated = v1_step(jax.random.key(2), state, 1)
        assert reward == pytest.approx(-0.1) and not terminated
        state, reward, terminated = v1_step(jax.random.key(3), state, 4)
        assert reward == pytest.approx(final_reward) and terminated and state.collected == 4

    # Through the wrappers, as registered: v1 ends on the pick-up, v0 one step later.
    import gymnasium
    player, _ = bx.start_positions(PAPER_START)
    actions = path_to(player, (1, 1)) + [4]  # to the beige square, and pick it up
    for name, extra in [("BoxMan-v1", 0), ("BoxMan-v0", 1)]:
        env = gymnasium.make(name, task=bx.BEIGE, start_positions=PAPER_START, random_player=False)
        env.reset(seed=0)
        ends = [env.step(a)[1:3] for a in actions + [0] * extra]
        assert [t for _, t in ends] == [False] * (len(ends) - 1) + [True] and ends[-1][0] == pytest.approx(2.0)
        envs = gymnasium.make_vec(name, num_envs=2, task=bx.BEIGE, start_positions=PAPER_START,
                                  random_player=False)
        envs.reset(seed=0)
        ends = [envs.step(np.full(2, a))[2] for a in actions + [0] * extra]
        assert not np.any(ends[:-1]) and np.all(ends[-1])


def test_save_and_load_episode(tmp_path):
    def body(state, key):
        key_action, key_step = jax.random.split(key)
        state, reward, terminated = bx.step(key_step, state, jax.random.randint(key_action, (), 0, 5), 0.1)
        return state, state

    state = bx.reset(jax.random.key(0), bx.BLUE & ~bx.SQUARE)
    _, states = jax.lax.scan(body, state, jax.random.split(jax.random.key(1), 30))
    bx.save_episode(tmp_path / "episode.npz", states)
    loaded = bx.load_episode(tmp_path / "episode.npz")
    for name in ("player", "objects", "task", "collected", "action"):
        np.testing.assert_array_equal(getattr(loaded, name), getattr(states, name))
    assert loaded.player.shape == (30, 2) and loaded.objects.shape == (30, 6, 2)


def test_steps_per_second():
    batch, steps = 4096, 100

    @jax.jit
    def run(key):
        keys = jax.random.split(key, batch)
        tasks = jax.random.bernoulli(key, shape=(batch, 6))
        states = jax.vmap(bx.reset)(keys, tasks)

        def body(states, key):
            key_actions, key_reset, key_step = jax.random.split(key, 3)
            actions = jax.random.randint(key_actions, (batch,), 0, 5)
            states, rewards, terminated = jax.vmap(bx.step, in_axes=(0, 0, 0, None))(
                jax.random.split(key_step, batch), states, actions, 0.1)
            # Start a new episode where one ended.
            states = jax.tree.map(lambda new, old: jnp.where(
                terminated.reshape((-1,) + (1,) * (old.ndim - 1)), new, old), jax.vmap(bx.reset)(jax.random.split(key_reset, batch), tasks), states)
            observations = jax.vmap(bx.observe)(states)
            return states, observations[:, 42, 42, 0].sum()

        return jax.lax.scan(body, states, jax.random.split(key, steps))[1]

    run(jax.random.key(0)).block_until_ready()
    start = time.perf_counter()
    run(jax.random.key(1)).block_until_ready()
    elapsed = time.perf_counter() - start
    print(f"\n{batch * steps / elapsed:,.0f} steps per second with observations "
          f"({batch} environments on {jax.devices()[0].platform})")


# ---------------------------------------------------------------------------
# Gymnasium wrapper
# ---------------------------------------------------------------------------

from gymnasium.utils.env_checker import check_env  # noqa: E402
from gymnasium.vector import AutoresetMode  # noqa: E402

from boxman.gym import BoxManEnv, BoxManVectorEnv  # noqa: E402


def test_gym_check_env():
    check_env(BoxManEnv(task=bx.BLUE & ~bx.SQUARE, slip_prob=0.1, max_steps=20, render_mode="rgb_array"))
    check_env(BoxManEnv(start_positions=PAPER_START), skip_render_check=True)


def test_gym_episode():
    """Walk from the extension start to the beige square at (1, 1) and pick it up."""
    player, objects = bx.start_positions(PAPER_START)
    actions = path_to(player, (1, 1)) + [4, 0]
    for task, final_reward in [(bx.BEIGE, 2.0), (bx.BLUE, -0.1)]:
        env = BoxManEnv(task=task, start_positions=PAPER_START, random_player=False,
                        render_mode="rgb_array", sprites="original", end_on_pickup=False)
        obs, info = env.reset(seed=0)
        state = bx.reset(jax.random.key(0), task, objects=objects, player=player)
        assert (obs == np.asarray(observe(state))).all() and (env.render() == obs).all()
        for t, action in enumerate(actions):
            obs, reward, terminated, truncated, info = env.step(action)
            state, jax_reward, _ = step(jax.random.key(0), state, action)
            assert (obs == np.asarray(observe(state))).all()
            assert terminated == (t == len(actions) - 1) and not truncated
            assert reward == pytest.approx(final_reward if terminated else -0.1)

    # The time limit truncates; the player is random with random_player=True (the default).
    env = BoxManEnv(max_steps=3, start_positions=PAPER_START)
    players = set()
    for seed in range(20):
        env.reset(seed=seed)
        players.add(tuple(np.asarray(env.state.player)))
        assert [tuple(o) for o in np.asarray(env.state.objects)] == [tuple(o) for o in objects]
        ends = [env.step(0)[2:4] for _ in range(3)]
        assert ends == [(False, False), (False, False), (False, True)]
    assert len(players) > 5


@pytest.mark.parametrize("mode", [AutoresetMode.NEXT_STEP, AutoresetMode.SAME_STEP])
def test_gym_vector_env(mode):
    tasks = np.stack([bx.BEIGE, bx.BLUE, bx.SQUARE, bx.ANY])
    envs = BoxManVectorEnv(4, task=tasks, start_positions=PAPER_START, random_player=False,
                           max_steps=50, autoreset_mode=mode, sprites="original", end_on_pickup=False)
    assert envs.metadata["autoreset_mode"] == mode
    obs, info = envs.reset(seed=0)
    assert obs.shape == (4, 84, 84, 3) and obs.dtype == np.uint8 and envs.observation_space.contains(obs)
    assert (obs == envs.reset(seed=0)[0]).all() and (obs[0] == obs[1]).all()

    player, objects = bx.start_positions(PAPER_START)
    actions = path_to(player, (1, 1)) + [4, 0]
    for t, action in enumerate(actions):
        obs, rewards, terminated, truncated, info = envs.step(np.full(4, action))
        assert not truncated.any()
    np.testing.assert_allclose(rewards, [2, -0.1, 2, 2], rtol=1e-6)
    assert terminated.all()
    collected = np.load(bx.tables_path("original"))["collected"][2]  # square_beige
    if mode == AutoresetMode.SAME_STEP:
        assert info["_final_obs"].all() and (info["final_obs"] == collected).all()
        assert (obs[0] != collected).any()  # already the first frame of the next episode
        assert (envs.states.collected == -1).all()
    else:
        assert (obs == collected).all()
        obs, rewards, terminated, truncated, info = envs.step(np.full(4, 2))
        assert (rewards == 0).all() and not terminated.any() and not truncated.any()
        assert (envs.states.collected == -1).all()
        assert tuple(np.asarray(envs.states.player[0])) == tuple(player)  # reset, and the action was ignored

    # The time limit truncates each environment independently of the others.
    envs = BoxManVectorEnv(3, max_steps=2, autoreset_mode=mode)
    envs.reset(seed=1)
    assert [tuple(envs.step(np.zeros(3, int))[3]) for _ in range(2)] == [(False,) * 3, (True,) * 3]


def test_kenney_sprites():
    """The optional Kenney observations match a direct drawing of the board, and the wrappers accept them."""
    import cv2

    draw, draw_collected = bx.kenney_drawing()
    player, objects = bx.start_positions(PAPER_START)
    states = [bx.reset(jax.random.key(0), bx.ANY, objects=objects, player=player),
              bx.reset(jax.random.key(0), bx.ANY, objects=objects, player=objects[3])]  # on an object
    for state in states:
        expected = cv2.resize(draw(np.asarray(state.player), objects).astype(np.float32), (84, 84),
                              interpolation=cv2.INTER_AREA)
        obs = np.asarray(bx.observe(state, "kenney"))
        assert obs.dtype == np.uint8 and np.abs(obs.astype(int) - expected).max() <= 1
        assert (obs != np.asarray(observe(state))).any()
    collected, _, _ = step(jax.random.key(0), states[1], 4)
    expected = cv2.resize(draw_collected(objects, 3).astype(np.float32), (84, 84), interpolation=cv2.INTER_AREA)
    assert np.abs(np.asarray(bx.observe(collected, "kenney")).astype(int) - expected).max() <= 1

    check_env(BoxManEnv(sprites="kenney"), skip_render_check=True)
    envs = BoxManVectorEnv(2, sprites="kenney")
    obs, _ = envs.reset(seed=0)
    assert (obs[0] == np.asarray(bx.observe(jax.tree.map(lambda x: x[0], envs.states), "kenney"))).all()
    with pytest.raises(ValueError):
        BoxManEnv(sprites="pixel")


def test_registered_names():
    """BoxMan-v1 has the Kenney sprites and BoxMan-v0 the original ones, both as single and vector environments."""
    import gymnasium

    for name, sprites in [("BoxMan-v0", "original"), ("BoxMan-v1", "kenney")]:
        env = gymnasium.make(name, task=bx.BLUE, slip_prob=0.1)
        obs, _ = env.reset(seed=0)
        assert env.unwrapped.sprites == sprites and (env.unwrapped.task == bx.BLUE).all()
        assert (obs == np.asarray(bx.observe(env.unwrapped.state, sprites))).all()
        envs = gymnasium.make_vec(name, num_envs=3, task=bx.BLUE)
        obs, _ = envs.reset(seed=0)
        assert isinstance(envs, BoxManVectorEnv) and obs.shape == (3, 84, 84, 3)
        assert (obs[0] == np.asarray(bx.observe(jax.tree.map(lambda x: x[0], envs.states), sprites))).all()


def test_fixed_positions():
    """Objects and the player can be given fixed start cells by name; whatever is left out stays random."""
    import gymnasium

    cells = {"square_purple": (1, 1), "circle_purple": (1, 2), "square_beige": (2, 1), "circle_beige": (8, 8),
             "square_blue": (7, 7), "circle_blue": (6, 6)}
    in_order = [cells[name] for name in bx.OBJECTS]

    def starts(env, seeds=range(15)):
        out = []
        for seed in seeds:
            env.reset(seed=seed)
            out.append((tuple(map(tuple, np.asarray(env.unwrapped.state.objects))),
                        tuple(np.asarray(env.unwrapped.state.player))))
        return out

    fixed = starts(gymnasium.make("BoxMan-v1", objects=cells, player=(8, 1)))
    assert set(fixed) == {(tuple(in_order), (8, 1))}
    assert set(starts(BoxManEnv(objects=np.array(in_order), player=(8, 1)))) == set(fixed)  # as an array
    random_player = starts(BoxManEnv(objects=cells))
    assert {objects for objects, _ in random_player} == {tuple(in_order)}
    assert len({player for _, player in random_player}) > 5
    random_objects = starts(BoxManEnv(player=(8, 1)))
    assert {player for _, player in random_objects} == {(8, 1)} and len({o for o, _ in random_objects}) > 5
    assert len(set(starts(BoxManEnv()))) > 10  # nothing given: all random, as in the original

    envs = gymnasium.make_vec("BoxMan-v1", num_envs=3, objects=cells)
    envs.reset(seed=0)
    assert (np.asarray(envs.states.objects) == np.array(in_order)).all()
    for _ in range(3):  # resets keep them fixed
        envs.step(np.full(3, 4))
    assert (np.asarray(envs.states.objects) == np.array(in_order)).all()

    for bad in [dict(cells, square_blue=(4, 4)),  # a wall
                dict(cells, square_blue=(1, 1)),  # the same cell twice
                {name: cell for name, cell in cells.items() if name != "circle_blue"}]:  # one missing
        with pytest.raises(ValueError):
            BoxManEnv(objects=bad)
    with pytest.raises(ValueError):
        BoxManEnv(player=(0, 3))
    with pytest.raises(ValueError):
        BoxManEnv(objects=cells, start_positions=PAPER_START)


# ---------------------------------------------------------------------------
# Visualiser
# ---------------------------------------------------------------------------

def test_viz(tmp_path):
    from boxman import viz

    assert viz.describe(bx.BLUE & ~bx.SQUARE) == "blue AND circle"
    assert viz.describe(bx.PURPLE | bx.BLUE) == "NOT beige"
    assert viz.describe(bx.PURPLE & bx.SQUARE | bx.BLUE & bx.CIRCLE) == "purple square OR blue circle"
    assert viz.describe(bx.ANY) == "anything"
    for i in range(64):  # every mask gets a description
        mask = np.array([(i >> j) & 1 for j in range(6)], bool)
        assert viz.describe(mask)

    # Record a BoxMan-v1 episode with lax.scan: walk to the blue circle and pick it up, which ends it.
    player, objects = bx.start_positions(PAPER_START)
    actions = jnp.array(path_to(player, (1, 8)) + [4])
    state = bx.reset(jax.random.key(0), bx.BLUE & ~bx.SQUARE, objects=objects, player=player)
    _, states = jax.lax.scan(lambda s, a: (bx.step(jax.random.key(0), s, a)[0],) * 2, state, actions)
    states = jax.tree.map(lambda first, rest: jnp.concatenate([first[None], rest]), state, states)
    bx.save_episode(tmp_path / "episode.npz", states)
    episode = bx.load_episode(tmp_path / "episode.npz")

    viz.write_frame(episode, len(actions), tmp_path / "still.png")
    from PIL import Image
    assert Image.open(tmp_path / "still.png").size == viz.SIZE
    viz.write_video(episode, tmp_path / "episode.mp4")
    expected = viz.START_HOLD + viz.FRAMES_PER_STEP * (len(actions) - 1) + viz.PICKUP_FRAMES + viz.END_HOLD
    assert sum(1 for _ in viz.frames(episode)) == expected
    assert (tmp_path / "episode.mp4").stat().st_size > 10_000

    # The sounds: two footsteps per move (none for a move into a wall), then the pick-up's pop, the click as the
    # object lands, and the happy jingle; the soundtrack lasts as long as the video, which carries it.
    events, length = viz.sound_events(episode)
    assert length == expected
    moves = int(np.any(episode.player[1:] != episode.player[:-1], axis=1).sum())
    sounds = [path for _, path, _ in events]
    assert sum(path in viz.FOOTSTEPS for path in sounds) == 2 * moves
    assert sounds[-3:] == [viz.POP_SOUND, viz.ARRIVE_SOUND, viz.GOOD_SOUND]
    pickup_start = viz.START_HOLD + viz.FRAMES_PER_STEP * moves
    assert [frame for frame, _, _ in events[-3:]] == [pickup_start + viz.POP[0], pickup_start + viz.ARRIVE[0],
                                                      pickup_start + viz.VERDICT]
    wrong = bx.State(**{**vars(episode), "task": np.broadcast_to(bx.SQUARE, episode.task.shape)})
    assert viz.sound_events(wrong)[0][-1][1] == viz.BAD_SOUND
    viz.write_soundtrack(episode, tmp_path / "sound.wav")
    import wave
    with wave.open(str(tmp_path / "sound.wav")) as soundtrack:
        assert soundtrack.getnframes() == round(expected / viz.FPS * viz.SAMPLE_RATE)
    import subprocess
    probe = subprocess.run([viz.ffmpeg(), "-i", str(tmp_path / "episode.mp4")], capture_output=True, text=True)
    assert "Audio:" in probe.stderr and "Video:" in probe.stderr
    viz.write_video(episode, tmp_path / "silent.mp4", audio=False)
    probe = subprocess.run([viz.ffmpeg(), "-i", str(tmp_path / "silent.mp4")], capture_output=True, text=True)
    assert "Audio:" not in probe.stderr


# ---------------------------------------------------------------------------
# The multi-object game (boxman/multi.py)
# ---------------------------------------------------------------------------

def test_multi_task_is_the_original():
    """With `multi.task(mask)` the multi-object game is BoxMan-v1: the same positions, rewards, episode ends and
    observations from the same keys and actions."""
    from boxman import multi

    multi_step, original_step = jax.jit(multi.step), jax.jit(bx.step)
    rng = np.random.default_rng(0)
    for episode in range(6):
        mask = rng.integers(0, 2, 6).astype(bool)
        key = jax.random.key(episode)
        s, b = multi.reset(key, multi.task(mask)), bx.reset(key, mask)
        for t in range(300):
            action = int(rng.choice(5, p=[0.15, 0.15, 0.15, 0.15, 0.4]))
            key = jax.random.key(1000 * episode + t)
            s, reward, terminated = multi_step(key, s, action, 0.1, True)
            b, expected_reward, expected_terminated = original_step(key, b, action, 0.1)
            assert (s.player == b.player).all() and int(s.collected) == int(b.collected)
            assert float(reward) == float(expected_reward) and bool(terminated) == bool(expected_terminated)
            assert (multi.observe(s) == bx.observe(b)).all()
            if terminated:
                break
        assert terminated, "every episode should reach a pick-up"


def test_multi_rules():
    """A blue object, then a square, never purple: each pick-up shows the collected frame and the next step clears
    it; the object leaves the board, or respawns on a free cell; success ends the episode with RMAX."""
    from boxman import multi

    spec = multi.sequence(bx.BLUE, bx.SQUARE, avoid=bx.PURPLE)
    assert spec.delta.tolist() == [[3, 3, 0, 0, 1, 1], [3, 3, 2, 1, 2, 1], [2] * 6, [3] * 6]
    step_ = jax.jit(multi.step)
    for respawn in (False, True):
        s = multi.reset(jax.random.key(0), spec, objects=PAPER_ARRAY, player=(8, 2))
        assert s.task.tolist() == list(bx.BLUE)
        s, reward, terminated = step_(jax.random.key(1), s, 3, 0.0, respawn)  # onto the blue square at (8, 1)
        s, reward, terminated = step_(jax.random.key(2), s, 4, 0.0, respawn)  # pick it up
        assert int(s.collected) == int(s.held) == 4 and int(s.q) == 1 and not terminated
        assert float(reward) == pytest.approx(bx.RMIN) and s.task.tolist() == list(bx.SQUARE & ~bx.PURPLE)
        assert (multi.observe(s) == bx.observe(dataclasses.replace(bx.reset(jax.random.key(0), bx.ANY), collected=jnp.int32(4)))).all()
        if respawn:  # on a free cell that no other object and not the player is on
            cell = tuple(s.objects[4].tolist())
            assert s.present.all() and not bx.BOARD[cell] and cell != (8, 1)
            assert cell not in {tuple(c) for c in np.delete(PAPER_ARRAY, 4, axis=0).tolist()}
        else:
            assert s.present.tolist() == [True] * 4 + [False, True]
        s, _, terminated = step_(jax.random.key(3), s, 0, 0.0, respawn)  # clears the frame; the move is ignored
        assert int(s.collected) == -1 and int(s.held) == 4 and s.player.tolist() == [8, 1] and not terminated
        s, _, _ = step_(jax.random.key(4), s, 4, 0.0, respawn)  # nothing left to pick up here (or respawned away)
        assert int(s.collected) == -1 and int(s.q) == 1
        for t in range(7):  # north to the beige square at (1, 1)
            s, _, _ = step_(jax.random.key(5 + t), s, 0, 0.0, respawn)
        s, reward, terminated = step_(jax.random.key(20), s, 4, 0.0, respawn)
        assert terminated and float(reward) == pytest.approx(bx.RMAX) and int(s.held) == 2
        assert not s.present[2]  # no respawn on the step that ends the episode

    # A purple object fails at once.
    s = multi.reset(jax.random.key(0), spec, objects=PAPER_ARRAY, player=(6, 3))
    s, reward, terminated = step_(jax.random.key(1), s, 4, 0.0, False)
    assert terminated and float(reward) == pytest.approx(bx.RMIN) and bool(s.rejecting[s.q])


def test_multi_specs():
    """`all_of` in any order (one object may satisfy several masks), `avoid`, and specifications of different sizes
    padded and vmapped together in the gymnax version."""
    from boxman import gymnax_env, multi

    def run(spec, objects):
        q = 0
        for o in objects:
            q = int(spec.delta[q, o])
        return bool(spec.accepting[q]), bool(spec.rejecting[q])

    both = multi.all_of(bx.BLUE, bx.SQUARE, avoid=bx.BEIGE & bx.CIRCLE)
    blue_circle, purple_square, blue_square, beige_square, beige_circle = 5, 0, 4, 2, 3
    assert run(both, [blue_circle, purple_square]) == (True, False)
    assert run(both, [purple_square, blue_circle]) == (True, False)
    assert run(both, [blue_square]) == (True, False)  # satisfies both at once
    assert run(both, [beige_square]) == (False, False)  # a square, but not yet blue
    assert run(both, [beige_square, beige_circle]) == (False, True)
    assert run(multi.task(bx.BLUE), [purple_square]) == (False, True)

    specs = [multi.task(bx.BLUE), multi.sequence(bx.PURPLE, bx.BLUE, bx.CIRCLE)]
    size = max(spec.delta.shape[0] for spec in specs)
    stacked = jax.tree.map(lambda *x: jnp.stack(x), *[multi.pad(spec, size) for spec in specs])
    assert run(jax.tree.map(lambda x: x[0], stacked), [blue_square]) == (True, False)
    env, params = multi.make("BoxMan-v1", objects=bx.PAPER_OBJECTS, player=(8, 2))
    batch = jax.vmap(lambda spec: dataclasses.replace(params, spec=spec))(stacked)
    obs, states = jax.vmap(env.reset)(jax.random.split(jax.random.key(0), 2), batch)
    for t, action in enumerate([3, 4]):  # pick up the blue square: right for the first, wrong for the second
        obs, states, rewards, terminated, info = jax.vmap(env.step, in_axes=(0, 0, None, 0))(
            jax.random.split(jax.random.key(t + 1), 2), states, action, batch)
    assert terminated.tolist() == [True, False] and rewards.tolist() == pytest.approx([bx.RMAX, bx.RMIN])
    assert obs.shape == (2, *bx.OBS_SHAPE) and int(states.boxman.held[1]) == 4
    assert isinstance(env, gymnax_env.BoxMan)


def test_multi_viz(tmp_path):
    """The visualiser plays a multi-object episode: the collected frame clearing takes no time, a pick-up that
    neither makes progress nor fails gets no tick, cross or jingle, and the inventory holds the last object."""
    from boxman import multi, viz

    # From (1, 6): the beige circle at (1, 7) (no progress), the blue circle at (1, 8), then west along the top
    # row to the beige square at (1, 1). Each pick-up's next step only clears the collected frame.
    spec = multi.sequence(bx.BLUE, bx.SQUARE)
    s = multi.reset(jax.random.key(0), spec, objects=PAPER_ARRAY, player=(1, 6))
    states = [s]
    for t, action in enumerate([1, 4, 0, 1, 4, 0] + [3] * 7 + [4]):
        s, _, _ = multi.step(jax.random.key(t), s, action, 0.0, True)
        states.append(s)
    episode = jax.tree.map(lambda *x: np.stack(x), *states)
    bx.save_episode(tmp_path / "multi.npz", episode)
    episode = bx.load_episode(tmp_path / "multi.npz")
    assert viz.is_multi(episode)
    pickups = [t for t in range(1, len(episode.player)) if viz.kind(episode, t) == "pickup"]
    assert [int(episode.collected[t]) for t in pickups] == [3, 5, 2]
    assert [viz.kind(episode, t + 1) for t in pickups[:2]] == ["end", "end"]
    assert [viz.verdict(episode, t) for t in pickups] == [0, 1, 1]
    assert [viz.held(episode, t) for t in (0, pickups[0], pickups[1] + 1, pickups[2])] == [-1, 3, 5, 2]
    assert viz.task_label(episode, 0) == "blue" and viz.task_label(episode, pickups[2]) == "square"
    assert not viz.presence(episode, pickups[2])[2] and viz.presence(episode, pickups[1])[5]  # respawned

    # Jingles only for the two pick-ups with a verdict; the frame clearing takes no time in the video.
    events, length = viz.sound_events(episode)
    assert [path for _, path, _ in events if path in (viz.GOOD_SOUND, viz.BAD_SOUND)] == [viz.GOOD_SOUND] * 2
    moves = int(np.any(episode.player[1:] != episode.player[:-1], axis=1).sum())
    assert length == viz.START_HOLD + viz.FRAMES_PER_STEP * (len(episode.player) - 1 - 3 - 2) \
        + 3 * viz.PICKUP_FRAMES + viz.END_HOLD and moves == 9
    for t, k in [(pickups[1], 35), (pickups[1], None), (pickups[2], None)]:  # mid-swap in the inventory, etc.
        assert viz.draw(episode, t, k).size == viz.SIZE


# ---------------------------------------------------------------------------
# The gymnax interface and training (baselines/dqn.py)
# ---------------------------------------------------------------------------

PAPER_ARRAY = np.array([bx.PAPER_OBJECTS[name] for name in bx.OBJECTS])  # in the order of env.OBJECTS


def test_gymnax_env():
    """The gymnax interface steps like env.py, starts a new episode where one ends with the last observation in
    info['final_observation'], vmaps over environments and over params (tasks), and applies a time limit."""
    from boxman import gymnax_env

    env, params = gymnax_env.make("BoxMan-v1", task=bx.BLUE, objects=bx.PAPER_OBJECTS, player=(8, 2))
    obs, state = env.reset(jax.random.key(0), params)
    assert obs.shape == bx.OBS_SHAPE and obs.dtype == np.uint8 and (state.boxman.player == np.array([8, 2])).all()
    assert env.action_space(params).n == 5 and env.observation_space(params).shape == bx.OBS_SHAPE

    # West onto the blue square at (8, 1), then pick it up: the episode ends there and a new one starts.
    obs, state, reward, done, info = env.step(jax.random.key(1), state, 3, params)
    assert (state.boxman.player == np.array([8, 1])).all() and not done and int(state.time) == 1
    assert int(info["collected"]) == -1
    expected, _, _ = bx.step(jax.random.key(0), bx.reset(jax.random.key(0), bx.BLUE, PAPER_ARRAY, (8, 1)), 4)
    obs, state, reward, done, info = env.step(jax.random.key(2), state, 4, params)
    assert done and info["terminated"] and not info["truncated"] and float(reward) == pytest.approx(bx.RMAX)
    assert int(info["collected"]) == bx.OBJECTS.index("square_blue")
    assert (np.asarray(info["final_observation"]) == np.asarray(bx.observe(expected))).all()  # the collected frame
    assert int(state.time) == 0 and int(state.boxman.collected) == -1 and (state.boxman.player == np.array([8, 2])).all()

    # vmap over tasks: the same pick-up is right for blue and wrong for purple.
    tasks = jnp.stack([jnp.asarray(bx.BLUE), jnp.asarray(bx.PURPLE)])
    batch = jax.vmap(lambda task: gymnax_env.EnvParams(task=task))(tasks)
    _, states = jax.vmap(env.reset)(jax.random.split(jax.random.key(3), 2), batch)
    states = jax.vmap(lambda s: gymnax_env.EnvState(dataclasses.replace(s.boxman, player=jnp.array([8, 1])), s.time))(states)
    _, _, rewards, terminated, _ = jax.vmap(env.step, in_axes=(0, 0, None, 0))(
        jax.random.split(jax.random.key(4), 2), states, 4, batch)
    assert terminated.all() and rewards.tolist() == pytest.approx([bx.RMAX, bx.RMIN])

    # A time limit truncates.
    env, params = gymnax_env.make("BoxMan-v1", max_steps=2, objects=bx.PAPER_OBJECTS, player=(2, 2))
    _, state = env.reset(jax.random.key(5), params)
    for t in range(2):  # north twice: to (1, 2), then into the wall
        _, state, _, done, info = env.step(jax.random.key(6 + t), state, 0, params)
        assert not info["terminated"] and bool(info["truncated"]) == bool(done) == (t == 1)


TINY = dict(TOTAL_TIMESTEPS=480, NUM_ENVS=4, BUFFER_SIZE=480, BUFFER_BATCH_SIZE=8, LEARNING_STARTS=96,
            LOG_EVERY=240, TARGET_UPDATE_INTERVAL=96, EPSILON_ANNEAL_TIME=240)


def test_dqn_smoke(tmp_path):
    """A few hundred steps of DQN, for two seeds at once, run end to end: training logs progress and learns, and
    the run is saved with its evaluation, recorded episode and value map. (Tiny, as XLA's CPU convolutions are
    slow inside the compiled loop; real runs belong on a GPU.)"""
    from baselines import common, dqn

    progress = []
    config = {**dqn.CONFIG, **TINY, "NUM_SEEDS": 2, "PROGRESS": progress.append}
    outs = jax.jit(jax.vmap(dqn.make_train(config)))(jax.random.split(jax.random.key(0), 2))
    assert [int(m["timesteps"]) for m in progress] == [240, 240, 480, 480]  # each seed in turn
    train_state = outs["runner_state"][0]
    assert train_state.timesteps.tolist() == [480, 480] and train_state.n_updates.tolist() == [96, 96]  # 1 per 4 steps
    assert float(progress[-1]["epsilon"]) == pytest.approx(config["EPSILON_FINISH"]) and float(progress[-1]["loss"]) > 0
    params = jax.tree.map(lambda x: x[0], train_state.params)
    assert all(np.isfinite(x).all() for x in jax.tree.leaves(params))
    assert not np.allclose(*[jax.tree.leaves(train_state.params)[0][i] for i in range(2)])  # the seeds differ

    del config["PROGRESS"]
    env, env_params = common.make_env(config)
    q = lambda obs: dqn.QNetwork(action_dim=5).apply(params, obs)
    metrics = jax.tree.map(lambda x: x[0], outs["metrics"])
    episode = common.save_run(tmp_path, config, params, metrics, env, env_params, lambda obs: q(obs).argmax(-1), q,
                              figures=False)
    assert (episode.objects[0] == PAPER_ARRAY).all()
    assert set(json.loads((tmp_path / "eval.json").read_text())) == {"mean_return", "success_rate", "mean_length", "ended",
                                                                    "training_steps"}
    assert np.load(tmp_path / "history.npz")["timesteps"].tolist() == [240, 480]
    values = np.load(tmp_path / "values.npz")["values"]
    assert values.shape == (10, 10) and np.isnan(values[bx.BOARD]).all() and np.isfinite(values[~bx.BOARD]).all()

