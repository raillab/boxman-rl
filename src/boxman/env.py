"""BoxMan in JAX: game logic, observations, task masks and episode saving.

A faithful port of `CollectEnv` in `reference/gym_repoman/envs/collect_env.py`, observed through the
`WarpFrame` resize to 84x84 used in training. `reset` and `step` are pure functions of an explicit key
and work under `jit` and `vmap` (over environments and over tasks).
"""
import os
import sys
import types
from dataclasses import dataclass, replace
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

BOARD = np.array([list(row) for row in [
    '##########',
    '#        #',
    '#        #',
    '#    #   #',
    '#   ##   #',
    '#  ##    #',
    '#   #    #',
    '#        #',
    '#        #',
    '##########',
]]) == '#'
FREE_CELLS = np.argwhere(~BOARD)  # (58, 2), in the reference's order

OBJECTS = ['square_purple', 'circle_purple', 'square_beige', 'circle_beige', 'square_blue', 'circle_blue']

# Actions: 0 north, 1 east, 2 south, 3 west, 4 stay (picks up when on an object).
MOVES = np.array([(-1, 0), (0, 1), (1, 0), (0, -1), (0, 0)], np.int32)
STAY = 4

RMIN, RMAX = -0.1, 2.0

# Tasks are boolean masks over OBJECTS; combine them with &, | and ~.
SQUARE = np.array([True, False, True, False, True, False])
CIRCLE = ~SQUARE
PURPLE = np.array([True, True, False, False, False, False])
BEIGE = np.array([False, False, True, True, False, False])
BLUE = np.array([False, False, False, False, True, True])
ANY = np.ones(6, bool)

OBS_SHAPE = (84, 84, 3)
REFERENCE_DIR = Path(__file__).resolve().parents[2] / 'reference'  # in the repository only, for building the tables
ASSETS = Path(__file__).resolve().parent / 'assets'
# Observations are drawn with the Kenney sprites the visualiser uses (the default, BoxMan-v1) or, for comparison
# with the published results, with the original sprites, matching the reference (BoxMan-v0).
SPRITES = ('original', 'kenney')
DEFAULT_SPRITES = 'kenney'
# The colours of the objects in the Kenney sprites: the original ones, except beige, whose (236, 227, 206) makes
# them look grey.
COLOURS = {'purple': (163, 73, 164), 'beige': (235, 200, 135), 'blue': (30, 167, 225)}


@jax.tree_util.register_dataclass
@dataclass(frozen=True)
class State:
    player: jax.Array     # (2,) int32, row and column
    objects: jax.Array    # (6, 2) int32, in the order of OBJECTS
    task: jax.Array       # (6,) bool
    collected: jax.Array  # () int32, the object picked up, or -1
    action: jax.Array     # () int32, the action actually taken on the last step (after slipping), 4 after reset


def reset(key, task, objects=None, player=None):
    """Start an episode. Objects go on distinct random free cells and the player on an independent one.

    Pass `objects` and/or `player` (row, column arrays) to fix them, e.g. from `start_positions`.
    """
    task = jnp.asarray(task, bool)
    if task.shape != (len(OBJECTS),):
        raise ValueError(f'a task is a mask over the {len(OBJECTS)} objects, not an array of shape {task.shape}')
    key_objects, key_player = jax.random.split(key)
    if objects is None:
        objects = jnp.asarray(FREE_CELLS)[jax.random.choice(key_objects, len(FREE_CELLS), (6,), replace=False)]
    if player is None:
        player = jnp.asarray(FREE_CELLS)[jax.random.randint(key_player, (), 0, len(FREE_CELLS))]
    return State(
        player=jnp.asarray(player, jnp.int32),
        objects=jnp.asarray(objects, jnp.int32),
        task=task,
        collected=jnp.int32(-1),
        action=jnp.int32(STAY),
    )


def step(key, state, action, slip_prob=0.0, end_on_pickup=True):
    """Take one step. Returns (state, reward, terminated).

    With probability `slip_prob` a move is replaced by one of the other three directions; stay never slips.
    Staying on an object picks it up and shows the collected frame. With `end_on_pickup` (the default, BoxMan-v1;
    static under jit) that step ends the episode with RMAX if the object satisfies the task and RMIN if not.
    Without it (BoxMan-v0, as in the reference) the pick-up step gives RMIN, and the next step, whatever the
    action, ends the episode with that reward. Every other step gives RMIN.
    """
    key_slip, key_direction = jax.random.split(key)
    action = jnp.asarray(action, jnp.int32)
    slips = (action != STAY) & (jax.random.uniform(key_slip) < slip_prob)
    action = jnp.where(slips, (action + jax.random.randint(key_direction, (), 1, 4, jnp.int32)) % 4, action)

    over = state.collected >= 0
    on_object = jnp.all(state.objects == state.player, axis=1)
    picks_up = (action == STAY) & on_object.any() & ~over
    target = state.player + jnp.asarray(MOVES)[action]
    blocked = jnp.asarray(BOARD)[target[0], target[1]] | over
    collected = jnp.where(picks_up, jnp.argmax(on_object).astype(jnp.int32), state.collected)

    terminated = collected >= 0 if end_on_pickup else over
    satisfied = state.task[jnp.maximum(collected, 0)]
    reward = jnp.where(terminated & satisfied, RMAX, RMIN).astype(jnp.float32)
    state = State(
        player=jnp.where(blocked, state.player, target),
        objects=state.objects,
        task=state.task,
        collected=collected,
        action=action,
    )
    return state, reward, terminated


def start_positions(positions):
    """Fixed start positions given by name, in any order: (player, objects in the order of OBJECTS).

    `positions` maps 'player' and each object to its (row, column). Objects are named as in OBJECTS, or with
    'crate' for 'square' as in the extension code (e.g. 'crate_blue'). (The reference instead matches its keys to
    its sprites in sorted order, so with the extension's 'crate' names its objects do not land where the names
    say; PAPER_OBJECTS records where they really were.)
    """
    named = {key.replace('crate_', 'square_'): tuple(cell) for key, cell in positions.items()}
    expected = set(OBJECTS) | {'player'}
    if len(named) != len(positions) or set(named) != expected:
        raise ValueError(f'start positions must name the player and each object once: {sorted(expected)} '
                         f"(or 'crate' for 'square'), not {sorted(positions)}")
    return np.array(named['player']), np.array([named[name] for name in OBJECTS])


def fixed_start(objects, player, positions, random_player):
    """(objects, player) to pass to `reset` (None where they are random), from either `objects` and `player`
    given by name, or `positions`, all start positions as one dict (see `start_positions`)."""
    if positions is not None:
        if objects is not None or player is not None:
            raise ValueError('give either objects and player, or start_positions, not both')
        player, objects = start_positions(positions)
    if isinstance(objects, dict):
        if sorted(objects) != sorted(OBJECTS):
            raise ValueError(f'objects must give a cell for each of {OBJECTS}')
        objects = [objects[name] for name in OBJECTS]
    cells = ([] if objects is None else [tuple(cell) for cell in np.asarray(objects).reshape(6, 2)]) + \
            ([] if player is None else [tuple(np.asarray(player).reshape(2))])
    free = set(map(tuple, FREE_CELLS))
    if any(cell not in free for cell in cells):
        raise ValueError('objects and the player must start on free cells of the board, not walls')
    if objects is not None and len(set(cells[:6])) < 6:
        raise ValueError('objects must start on distinct cells')
    return (None if objects is None else np.asarray(objects).reshape(6, 2),
            None if player is None or (positions is not None and random_player) else np.asarray(player).reshape(2))


# Where the objects were in the papers' experiments. The extension code fixes them with 'crate' names, which the
# reference's sorted matching places differently from what the names say (its 'player' entry lands on the purple
# square, for example); these are the cells the objects really had. The player started at random.
PAPER_OBJECTS = {'square_purple': (6, 3), 'circle_purple': (7, 7), 'square_beige': (1, 1), 'circle_beige': (1, 7),
                 'square_blue': (8, 1), 'circle_blue': (1, 8)}


def all_player_positions(state):
    """Copies of `state`, one per free cell (in the order of FREE_CELLS), with the player moved there and nothing
    collected: for drawing a value per cell, e.g. `jax.vmap(observe)(all_player_positions(state))`."""
    n = len(FREE_CELLS)
    copies = jax.tree.map(lambda x: jnp.broadcast_to(x, (n, *jnp.shape(x))), state)
    return replace(copies, player=jnp.asarray(FREE_CELLS, jnp.int32),
                   collected=jnp.full(n, -1, jnp.int32), action=jnp.full(n, STAY, jnp.int32))


# ---------------------------------------------------------------------------
# Observations
# ---------------------------------------------------------------------------
# The reference draws a 400x400 image and training shrinks it to 84x84 with INTER_AREA. Area resizing is
# linear, so the small frame is the resized empty board plus, for each object and for the player, the
# resized change its sprite makes to its 40x40 cell. Each change touches at most a PATCH x PATCH window.

PATCH = 10
_tables = {}


def tables_path(sprites):
    return ASSETS / ('boxman_tables.npz' if sprites == 'original' else f'boxman_tables_{sprites}.npz')


def _load_tables(sprites):
    if sprites not in SPRITES:
        raise ValueError(f'sprites must be one of {SPRITES}')
    if sprites not in _tables:
        if not tables_path(sprites).exists():
            build_tables(sprites)
        with np.load(tables_path(sprites)) as data:
            _tables[sprites] = {name: data[name] for name in data.files}
    return _tables[sprites]


def observe(state, sprites=DEFAULT_SPRITES, present=None):
    """The 84x84x3 uint8 observation: the board drawn with the Kenney sprites the visualiser uses, or with
    sprites='original' the one the reference gives (after `WarpFrame`), to within 1 per pixel. After a
    pick-up the frame shows the collected object, full screen; the original sprites also have the player drawn over
    it, as in the reference.
    `present` ((6,) bool, all by default) leaves out the objects that are not on the board (see `multi.py`).
    """
    present = jnp.ones(6, bool) if present is None else present
    tables = {name: jnp.asarray(table) for name, table in _load_tables(sprites).items()}

    def add(frame, patch, cell):
        start = (tables['starts'][cell, 0], tables['starts'][cell, 1], jnp.int32(0))
        window = jax.lax.dynamic_slice(frame, start, patch.shape)
        return jax.lax.dynamic_update_slice(frame, window + patch, start)

    frame = tables['background']
    cells = state.objects[:, 0] * 10 + state.objects[:, 1]
    for i in range(6):
        frame = add(frame, tables['objects'][i, cells[i]] * present[i], cells[i])
    on_object = jnp.all(state.objects == state.player, axis=1) & present
    under = jnp.where(on_object.any(), jnp.argmax(on_object) + 1, 0)
    player_cell = state.player[0] * 10 + state.player[1]
    frame = add(frame, tables['player'][under, player_cell], player_cell)
    frame = jnp.clip(jnp.round(frame), 0, 255).astype(jnp.uint8)
    collected_frame = tables['collected'][jnp.maximum(state.collected, 0)]
    return jnp.where(state.collected >= 0, collected_frame, frame)


def import_reference():
    """Import the unchanged reference code, papering over what modern packages no longer provide."""
    os.environ.setdefault('SDL_VIDEODRIVER', 'dummy')
    os.environ.setdefault('PYGAME_HIDE_SUPPORT_PROMPT', '1')
    import pygame

    # pygame.compat was removed in pygame 2.1.3; collect_env.py only uses geterror() in an error path.
    if 'pygame.compat' not in sys.modules:
        compat = types.ModuleType('pygame.compat')
        compat.geterror = lambda: sys.exc_info()[1]
        sys.modules['pygame.compat'] = pygame.compat = compat
    # mdp_utils.py imports torch and the training code at the top, but SlipAction needs neither.
    sys.modules.setdefault('torch', types.ModuleType('torch'))
    sys.modules.setdefault('dqn', types.SimpleNamespace(FloatTensor=None))
    for path in (REFERENCE_DIR, REFERENCE_DIR / 'extension'):
        if str(path) not in sys.path:
            sys.path.insert(0, str(path))
    from gym_repoman.envs.collect_env import CollectEnv
    from mdp_utils import SlipAction
    from wrappers import WarpFrame
    return types.SimpleNamespace(CollectEnv=CollectEnv, WarpFrame=WarpFrame, SlipAction=SlipAction)


def build_tables(sprites, path=None):
    """Precompute the observation tables from a drawing of the 400x400 board: the reference drawing code (needs
    pygame) for the original sprites, or `kenney_drawing` (needs Pillow). Needs OpenCV."""
    import cv2

    draw, draw_collected = reference_drawing() if sprites == 'original' else kenney_drawing()
    spread = [(1, 1), (1, 3), (1, 5), (1, 7), (8, 1), (8, 3)]  # six free cells, away from (8, 8)

    def tile(frame, cell):
        return frame[40 * cell[0]:40 * cell[0] + 40, 40 * cell[1]:40 * cell[1] + 40].astype(np.float32)

    def shrink(frame):
        return cv2.resize(frame, OBS_SHAPE[:2], interpolation=cv2.INTER_AREA)

    empty = draw((8, 8), spread)
    ground = tile(empty, (8, 7))
    frame = empty.astype(np.float32)
    for cell in spread + [(8, 8)]:
        frame[40 * cell[0]:40 * cell[0] + 40, 40 * cell[1]:40 * cell[1] + 40] = ground
    background = shrink(frame)

    object_tiles = [tile(empty, cell) for cell in spread]
    player_tiles = [tile(empty, (8, 8))] + [tile(draw(cell, spread), cell) for cell in spread]

    # Window starts: the area of output pixel i is [i * 400/84, (i+1) * 400/84) in input pixels.
    starts = np.array([[min(int(8.4 * r), 84 - PATCH), min(int(8.4 * c), 84 - PATCH)]
                       for r in range(10) for c in range(10)], np.int32)

    def patches(change):
        out = np.zeros((100, PATCH, PATCH, 3), np.float32)
        for cell in range(100):
            r, c = divmod(cell, 10)
            image = np.zeros((400, 400, 3), np.float32)
            image[40 * r:40 * r + 40, 40 * c:40 * c + 40] = change
            small = shrink(image)
            (r0, c0) = starts[cell]
            out[cell] = small[r0:r0 + PATCH, c0:c0 + PATCH]
            small[r0:r0 + PATCH, c0:c0 + PATCH] = 0
            assert not small.any(), 'a cell reaches outside its window'
        return out

    objects = np.stack([patches(t - ground) for t in object_tiles])
    # The player's change is relative to whatever object it stands on (index 0: none).
    player = np.stack([patches(player_tiles[0] - ground)] +
                      [patches(p - o) for p, o in zip(player_tiles[1:], object_tiles)])

    collected = [shrink(draw_collected(spread, i)) for i in range(6)]
    path = path or tables_path(sprites)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, background=background, objects=objects, player=player, starts=starts,
                        collected=np.stack(collected))


def reference_drawing():
    """Functions drawing the 400x400 board with the reference code: the board given the player's and objects'
    cells, and the "collected" frame for object i given the objects' cells."""
    env = import_reference().CollectEnv()
    sprites = {sprite.name: sprite for sprite in env.collectibles}

    def draw(player, objects):
        env.reset()
        env.player.reset(tuple(player))
        for name, cell in zip(OBJECTS, objects):
            sprites[name].reset(tuple(cell))
        return env._draw_screen(env._surface)

    def draw_collected(objects, i):
        # The object picked up, full screen, with the full-screen player over it so that only its edges show.
        draw(objects[i], objects)
        return env.step(STAY)[0]

    return draw, draw_collected


def yellow_alien(image):
    """A Kenney alien sprite (a PIL image) with its green recoloured yellow, which stands out on grass and is not
    an object colour. Its white helmet and dark eyes are left as they are. The visualiser uses this too."""
    from PIL import Image

    image = image.convert('RGBA')
    hsv = np.asarray(image.convert('RGB').convert('HSV')).astype(np.float32)
    green = hsv[..., 1] > 40
    # Move the green (hue 114, saturation 83, value 207 on Pillow's 0-255 scales) to the yellow alien's colour.
    hsv[..., 0] = np.where(green, 33, hsv[..., 0])
    hsv[..., 1] = np.where(green, np.minimum(hsv[..., 1] * 204 / 83, 255), hsv[..., 1])
    hsv[..., 2] = np.where(green, np.minimum(hsv[..., 2] * 255 / 207, 255), hsv[..., 2])
    out = Image.fromarray(hsv.astype(np.uint8), 'HSV').convert('RGB').convert('RGBA')
    out.putalpha(image.getchannel('A'))
    return out


def kenney_drawing():
    """Functions drawing the 400x400 board with the Kenney sprites, as `reference_drawing` does: grass floor with
    thin grid lines, mud-topped blocks for the inner wall, sky around the edge, flat crates and coins, and the
    alien. (Every floor cell must look the same for the tables to work, so there is no checkerboard.)"""
    from PIL import Image, ImageDraw

    sky = (150, 215, 245)

    def top_face(path, size=40, inset=4):
        """The top face of an isometric block, unwarped into a square (inset to skip its edges)."""
        image = Image.open(path).convert('RGB')
        quad = (inset, 32, 55.5, 64 - inset * 0.58, 111 - inset, 32, 55.5, inset * 0.58)
        return image.transform((size, size), Image.QUAD, quad, Image.BICUBIC)

    def object_sprite(i, size):
        """A flat crate or coin, recoloured with its shading kept."""
        shape, colour = OBJECTS[i].split('_')
        image = Image.open(ASSETS / 'box.png' if shape == 'square' else
                           ASSETS / 'coinGold.png').convert('RGBA')
        image = image.crop(image.getbbox()).resize((size, size), Image.LANCZOS)
        grey = np.asarray(image.convert('L'), np.float32)
        white = np.percentile(grey[np.asarray(image.getchannel('A')) > 128], 90)
        rgb = np.clip(grey[..., None] / white * np.array(COLOURS[colour], np.float32), 0, 255).astype(np.uint8)
        out = Image.fromarray(rgb, 'RGB').convert('RGBA')
        out.putalpha(image.getchannel('A'))
        return out

    grass = top_face(ASSETS / 'platformerTile_48.png')
    ImageDraw.Draw(grass).rectangle((0, 0, 39, 39), outline=(105, 160, 45))
    mud = top_face(ASSETS / 'platformerTile_16.png')
    things = [object_sprite(i, 30) for i in range(6)]
    alien = yellow_alien(Image.open(ASSETS / 'p1_front.png'))
    alien = alien.resize((round(alien.width * 36 / alien.height), 36), Image.LANCZOS)

    def draw(player, objects):
        image = Image.new('RGB', (400, 400), sky)
        for r, c in np.ndindex(BOARD.shape):
            if 0 < r < 9 and 0 < c < 9:
                image.paste(mud if BOARD[r, c] else grass, (40 * c, 40 * r))
        for thing, (r, c) in zip(things, objects):
            image.paste(thing, (40 * c + 5, 40 * r + 5), thing)
        r, c = player
        image.paste(alien, (40 * c + (40 - alien.width) // 2, 40 * r + 2), alien)
        return np.asarray(image)

    def draw_collected(objects, i):
        image = Image.new('RGB', (400, 400))
        for r, c in np.ndindex(BOARD.shape):
            image.paste(grass, (40 * c, 40 * r))
        big = object_sprite(i, 300)
        image.paste(big, (50, 50), big)
        return np.asarray(image)

    return draw, draw_collected


# ---------------------------------------------------------------------------
# Recorded episodes
# ---------------------------------------------------------------------------

def save_episode(path, states):
    """Save the stacked states of an episode (e.g. as returned by `jax.lax.scan`)."""
    np.savez_compressed(path, **{name: np.asarray(value) for name, value in vars(states).items()})


def load_episode(path):
    """A saved episode: stacked `State`s, or `multi.State`s for a multi-object episode."""
    with np.load(path) as data:
        if 'present' in data.files:
            from boxman.multi import State as MultiState
            return MultiState(**{name: data[name] for name in data.files})
        return State(**{name: data[name] for name in data.files})


if __name__ == '__main__':
    for sprites in SPRITES:
        build_tables(sprites)
        print('wrote', tables_path(sprites))
