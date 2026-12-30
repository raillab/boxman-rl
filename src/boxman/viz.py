"""Turn a recorded BoxMan episode (see `env.save_episode`) into an isometric MP4, or one still frame.

    python -m boxman.viz episode.npz out.mp4
    python -m boxman.viz episode.npz out.png --frame 7
    python -m boxman.viz episode.npz out.png --trajectory      # the whole path in one still

Plain Python with Pillow; slow, and never used during training.
"""
import argparse
import itertools
import math
import subprocess
import tempfile
import wave
from functools import lru_cache
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont, ImageOps

from boxman import env as bx

ASSETS = Path(__file__).resolve().parent / 'assets'  # all Kenney (CC0); see assets/LICENSE.txt
GRASS = ASSETS / 'platformerTile_48.png'   # the top of the island
WALL_SIDES = GRASS                         # the inner wall cells: grass blocks...
WALL_TOP = ASSETS / 'platformerTile_16.png'  # ...with the top of this mud block
DIRT = ASSETS / 'platformerTile_01.png'    # the layer under it
CRATE = ASSETS / 'platformerTile_22.png'   # squares
COIN = ASSETS / 'coinGold.png'             # circles
FLAT_CRATE = ASSETS / 'box.png'            # squares, in the inventory
PLAYER = str(ASSETS / 'p1_{}.png')         # front, stand, duck, jump, hurt
WALK = str(ASSETS / 'p1_walk{:02d}.png')
CLOUDS = [ASSETS / f'cloud{i}.png' for i in (1, 2, 3)]
SPARKLE = ASSETS / 'star_06.png'
TWINKLE = ASSETS / 'star_07.png'  # the trail behind a flying object
FLASH_STAR = ASSETS / 'star_09.png'
RING = ASSETS / 'circle_02.png'
TICK = ASSETS / 'icon_checkmark.png'
CROSS = ASSETS / 'icon_cross.png'
PANEL = ASSETS / 'button_rectangle_depth_flat.png'
SLOT = ASSETS / 'button_square_depth_flat.png'
FONT = ASSETS / 'Kenney Future.ttf'

# Sounds, with their volumes: soft footsteps (two per cell, alternating), a pop as the object leaves the ground, a
# click as it lands in the inventory, and a rising or falling jingle with the verdict.
FOOTSTEPS = [ASSETS / 'tap-a.ogg', ASSETS / 'tap-b.ogg']
POP_SOUND = ASSETS / 'pepSound3.ogg'
ARRIVE_SOUND = ASSETS / 'switch-a.ogg'
GOOD_SOUND = ASSETS / 'jingles_NES12.ogg'
BAD_SOUND = ASSETS / 'jingles_NES11.ogg'
VOLUMES = {'footstep': 0.2, 'pop': 0.5, 'arrive': 0.4, 'verdict': 0.7}
SAMPLE_RATE = 44100

# Decoration, all outside the island: small floating islands and clouds. An islet is its screen position, its
# scale, how hazy it is (0 near, 1 the colour of the sky), its blocks as (row, column) offsets, and its plants as
# (block, sprite) pairs.
ISLETS = [
    ((255, 150), 0.26, 0.35, [(0, 0), (0, 1)], []),
    ((665, 140), 0.22, 0.4, [(0, 0)], []),
    ((95, 255), 0.5, 0.1, [(0, 0), (0, 1)], [((0, 0), ASSETS / 'mushroomRed.png')]),
    ((865, 270), 0.45, 0.15, [(0, 0), (1, 0)], [((1, 0), ASSETS / 'plant.png')]),
    ((80, 565), 0.55, 0.0, [(0, 0), (0, 1), (1, 1)], [((0, 0), ASSETS / 'mushroomBrown.png'),
                                                      ((1, 1), ASSETS / 'plant.png')]),
    ((880, 575), 0.55, 0.0, [(0, 0), (1, 0), (1, 1)], [((0, 0), ASSETS / 'cactus.png')]),
]
BACK_CLOUDS = [(70, 120, 0), (850, 170, 1), (520, 120, 2), (110, 690, 1), (860, 705, 2)]  # x, y, which cloud
FRONT_CLOUDS = [(330, 705, 2), (640, 700, 0)]  # in front of the island's base

SIZE = (960, 720)
SKY = ((150, 215, 245), (215, 240, 252))  # top and bottom of the background
SCALE = 0.85                      # of the 111x128 blocks
CUBE_TOP = (55.5, 32)             # centre of a block's top face in those sprites
HALF_W, HALF_H = 55.5 * SCALE, 32 * SCALE
ORIGIN = (SIZE[0] / 2, 375 - 9 * HALF_H)  # screen position of the centre of cell (0, 0)
LEDGE_HEIGHT = HALF_H             # how far the inner wall cells rise above the island
CRATE_SCALE = 0.55 * SCALE
COIN_SCALE = 1.35 * SCALE
COIN_LIFT = 6 * SCALE             # coins float a little above the ground
PLAYER_SCALE = 0.8 * SCALE
CHECKER = 16                      # how much darker every other cell of the island is (0-255)

COLOURS = bx.COLOURS  # shared with the Kenney observations
TEXT_COLOUR, TEXT_OUTLINE = (255, 255, 255), (20, 90, 140)

FRAMES_PER_STEP = 18
FPS = 60
CELLS_PER_CYCLE = 1.0             # the 11-frame walk cycle covers about one cell
# The pick-up, in frames. The alien crouches and springs up; the object pops up above its head (coins spin,
# crates squash and stretch) while a ring ripples out over the ground; a star flashes and sparkles burst; the
# object flies to the inventory trailing twinkles, the slot pops, and the verdict appears (the alien jumps for
# joy or looks hurt).
PICKUP_FRAMES = 60
CROUCH = (0, 8)
POP = (8, 20)
GLOW = (8, 30)
RIPPLE = (8, 30)
FLASH = (14, 26)
SPARKLES = (14, 36)
FLIGHT = (22, 40)
ARRIVE = (40, 48)
REPLACE = (30, 40)                # an object already in the inventory makes way for the one arriving
VERDICT = 44
RISE = 90 * SCALE                 # how high above its cell the object pops
START_HOLD, END_HOLD = 20, 60

# The HUD. UI panels have a darker band DEPTH pixels high along their bottom, so the face of a panel h high is
# centred (h - DEPTH) / 2 from its top. Inside the inventory panel's rim, the whole slot (depth band included) and
# then the verdict sit with the same gap all round.
DEPTH = 8
TASK_PANEL = (14, 60)             # top, height
RIM = 8                           # the panel's outline and lighter rim, which nothing should overlap
SLOT_WIDTH, PAD = 60, 8           # the slot (with its own depth band), and the space around it inside the rim
INVENTORY = (SIZE[0] - 180, 14, 2 * RIM + 3 * PAD + 2 * SLOT_WIDTH, 2 * RIM + 2 * PAD + SLOT_WIDTH + DEPTH)
SLOT_CORNER = (INVENTORY[0] + RIM + PAD, INVENTORY[1] + RIM + PAD)
SLOT_CENTRE = (SLOT_CORNER[0] + SLOT_WIDTH / 2, SLOT_CORNER[1] + (SLOT_WIDTH - DEPTH) / 2)  # of the slot's face
VERDICT_CENTRE = (SLOT_CENTRE[0] + SLOT_WIDTH + PAD, SLOT_CENTRE[1])  # in a square the slot's size beside it
SLOT_SIZE = 0.75                  # of an object, at the end of its flight to the inventory


def screen(cell):
    """Screen position of the centre of a (fractional) cell's top face."""
    r, c = cell
    return ORIGIN[0] + (c - r) * HALF_W, ORIGIN[1] + (c + r) * HALF_H


@lru_cache(maxsize=None)
def sprite(path, scale=SCALE, anchor=CUBE_TOP, flip=False, yellow=False):
    """The image at `path` scaled by `scale` (mirrored if `flip`, and recoloured yellow if `yellow`, for the alien),
    with the offset that puts `anchor` (in unscaled pixels, or 'bottom' for the bottom centre, or 'centre') at the
    position it is pasted at: (image, offset)."""
    image = Image.open(path).convert('RGBA')
    if yellow:
        image = bx.yellow_alien(image)
    if flip:
        image = ImageOps.mirror(image)
    image = image.resize((round(image.width * scale), round(image.height * scale)), Image.LANCZOS)
    if anchor == 'bottom':
        return image, (-image.width / 2, -image.getbbox()[3])
    if anchor == 'centre':
        return image, (-image.width / 2, -image.height / 2)
    return image, (-anchor[0] * scale, -anchor[1] * scale)


def paste(canvas, item, position, alpha=1.0):
    """Draw `item` (image, offset) onto `canvas` with its offset from `position`, at opacity `alpha`."""
    image, (dx, dy) = item
    if alpha < 1:
        image = image.copy()
        image.putalpha(image.getchannel('A').point(lambda a: round(a * alpha)))
    canvas.alpha_composite(image, (round(position[0] + dx), round(position[1] + dy)))


@lru_cache(maxsize=None)
def tinted(path, colour, scale, anchor):
    """The sprite at `path` (scaled by `scale`, with `anchor` as for `sprite`) recoloured to `colour` (RGB) with its
    shading kept: its brighter parts take the colour, its shadows stay dark."""
    image, offset = sprite(path, scale, anchor)
    grey = np.asarray(image.convert('L'), np.float32)
    white = np.percentile(grey[np.asarray(image.getchannel('A')) > 128], 90)
    rgb = np.clip(grey[..., None] / white * np.array(colour, np.float32), 0, 255).astype(np.uint8)
    out = Image.fromarray(rgb, 'RGB').convert('RGBA')
    out.putalpha(image.getchannel('A'))
    return out, offset


@lru_cache(maxsize=None)
def solid(path, colour, scale):
    """The white shape at `path` (an icon or a particle), scaled by `scale`, in `colour` (RGB), centred on its
    position."""
    image, offset = sprite(path, scale, 'centre')
    out = Image.new('RGBA', image.size, colour + (255,))
    out.putalpha(image.getchannel('A'))
    return out, offset


@lru_cache(maxsize=None)
def thing(name, size=1.0):
    """Object `name` (e.g. 'square_blue'), `size` times its usual size: a recoloured crate (square), standing on
    its cell, or coin (circle), floating above it."""
    shape, colour = name.split('_')
    if shape == 'square':
        return tinted(CRATE, COLOURS[colour], size * CRATE_SCALE, (55.5, 96))  # anchored at the middle of its base
    image, (dx, dy) = tinted(COIN, COLOURS[colour], size * COIN_SCALE, 'bottom')
    return image, (dx, dy - size * COIN_LIFT)


@lru_cache(maxsize=None)
def icon(name, size=1.0):
    """Object `name` as a flat, recoloured crate or coin for the inventory, `size` times its usual size, centred on
    its position."""
    shape, colour = name.split('_')
    path, scale = (FLAT_CRATE, 0.5) if shape == 'square' else (COIN, 1.0)
    image, _ = tinted(path, COLOURS[colour], size * scale, 'centre')
    box = image.getbbox()
    return image, (-(box[0] + box[2]) / 2, -(box[1] + box[3]) / 2)


@lru_cache(maxsize=None)
def shadow(width):
    """A soft dark ellipse on the ground, `width` pixels across."""
    pad = 6
    image = Image.new('RGBA', (round(width) + 2 * pad, round(width * HALF_H / HALF_W) + 2 * pad), (0, 40, 30, 0))
    alpha = Image.new('L', image.size, 0)
    ImageDraw.Draw(alpha).ellipse((pad, pad, image.width - pad, image.height - pad), fill=70)
    image.putalpha(alpha.filter(ImageFilter.GaussianBlur(3)))
    return image, (-image.width / 2, -image.height / 2)


@lru_cache(maxsize=None)
def ledge():
    """An inner wall cell: a grass block with a mud top, raised a little above the island and cut off where the
    island hides it."""
    pixels = np.array(Image.open(WALL_SIDES).convert('RGBA'))
    y, x = np.mgrid[:pixels.shape[0], :pixels.shape[1]]
    top = y <= 2 * CUBE_TOP[1] - np.abs(x - CUBE_TOP[0]) * CUBE_TOP[1] / CUBE_TOP[0]
    pixels[top] = np.array(Image.open(WALL_TOP).convert('RGBA'))[top]
    image = Image.fromarray(pixels, 'RGBA')
    image = image.resize((round(image.width * SCALE), round(image.height * SCALE)), Image.LANCZOS)
    dx, dy = -CUBE_TOP[0] * SCALE, -CUBE_TOP[1] * SCALE
    pixels = np.array(image)
    y, x = np.mgrid[:pixels.shape[0], :pixels.shape[1]]
    centre = (-dx, -dy + LEDGE_HEIGHT)  # the cell's centre, with the block's top face LEDGE_HEIGHT above it
    pixels[y - centre[1] > HALF_H - np.abs(x - centre[0]) * HALF_H / HALF_W + 1] = 0
    return Image.fromarray(pixels, 'RGBA'), (dx, dy - LEDGE_HEIGHT)


def panel(width, height, path=PANEL, border=24):
    """The UI panel image at `path` stretched to `width` x `height` pixels, keeping its corners (`border` pixels
    in from each edge) as they are (nine-slice)."""
    image = Image.open(path).convert('RGBA')
    w, h = image.size
    out = Image.new('RGBA', (width, height))
    xs, ys = [0, border, w - border, w], [0, border, h - border, h]
    tx, ty = [0, border, width - border, width], [0, border, height - border, height]
    for i, j in itertools.product(range(3), range(3)):
        piece = image.crop((xs[i], ys[j], xs[i + 1], ys[j + 1]))
        out.paste(piece.resize((tx[i + 1] - tx[i], ty[j + 1] - ty[j])), (tx[i], ty[j]))
    return out


@lru_cache(maxsize=None)
def scenery(decorations=True, sky=True):
    """The sky, the clouds, the small islands and the island itself, with no inner walls. Without `decorations`
    there are no clouds or small islands, and without `sky` the background is transparent."""
    t = np.linspace(0, 1, SIZE[1])[:, None, None]
    colours = (1 - t) * np.array(SKY[0]) + t * np.array(SKY[1])
    back = Image.fromarray(np.broadcast_to(colours, (SIZE[1], SIZE[0], 3)).astype(np.uint8), 'RGB').convert('RGBA')
    if not sky:
        back = Image.new('RGBA', SIZE)
    for x, y, i in BACK_CLOUDS if decorations else []:
        paste(back, sprite(CLOUDS[i], 1.0, 'centre'), (x, y), alpha=0.9)
    for islet in ISLETS if decorations else []:
        back.alpha_composite(draw_islet(*islet))
    cells = sorted(itertools.product(range(1, 9), range(1, 9)), key=sum)
    for cell in cells:  # the layer under the island first, as it sits exactly where the next row's blocks go
        x, y = screen(cell)
        paste(back, sprite(DIRT), (x, y + 2 * HALF_H))
    for cell in cells:
        paste(back, sprite(GRASS), screen(cell))
    checks = Image.new('RGBA', SIZE)
    for r, c in cells:  # a faint checkerboard, so that the cells can be counted
        if (r + c) % 2:
            x, y = screen((r, c))
            ImageDraw.Draw(checks).polygon([(x, y - HALF_H), (x + HALF_W, y), (x, y + HALF_H), (x - HALF_W, y)],
                                           fill=(0, 60, 0, CHECKER))
    back.alpha_composite(checks)
    for x, y, i in FRONT_CLOUDS if decorations else []:
        paste(back, sprite(CLOUDS[i], 1.3, 'centre'), (x, y), alpha=0.85)
    return back


def board(objects, decorations=True, sky=True):
    """The island with its inner walls and the objects on their cells (`objects`, (6, 2) in the order of
    `env.OBJECTS`), but no alien or HUD: the background for plots. `decorations` and `sky` are as for `scenery`."""
    canvas = scenery(decorations, sky).copy()
    for _, _, item, position, alpha in sorted(standing(objects), key=lambda item: item[:2]):
        paste(canvas, item, position, alpha)
    return canvas


def standing(objects):
    """The inner walls and the objects with their shadows, as (depth, layer, item, position, opacity) to draw from
    back to front with anything else that stands on the island."""
    items = [(r + c, 0, ledge(), screen((r, c)), 1.0) for r, c in np.argwhere(bx.BOARD[1:-1, 1:-1]) + 1]
    for name, cell in zip(bx.OBJECTS, np.asarray(objects)):
        items += [(sum(cell), 2, shadow(30 * SCALE), screen(cell), 1.0),
                  (sum(cell), 3, thing(name), screen(cell), 1.0)]
    return items


ON_OBJECT_OPACITY = 0.5  # of the final alien in a trajectory still when it stands on the object it picked up


def trajectory(episode, path=None, decorations=True, sky=True, task=False, label=None, ghosts=1, zoom=2):
    """A still of a whole episode: a faded copy of the alien on each cell it visited (more solid as it goes, and
    solid at the end, jumping for joy or hurt if it picked something up, and then a little see-through so that
    the object shows), over a line along its path with arrows showing the direction. No inventory. The
    arguments are as for `trajectories`, with one episode."""
    return trajectories([episode], path, decorations, sky, task, label, ghosts, zoom)


def trajectories(episodes, path=None, decorations=True, sky=True, task=False, label=None, ghosts=1, zoom=2):
    """A still of several episodes on one board (all with the same objects, e.g. from different starts), each
    drawn as `trajectory` draws one, its path in its own colour (white for a single episode).

    Args:
        episodes: recorded episodes (see `env.load_episode`) with their objects in the same places.
        path: where to save the image (any format Pillow writes, e.g. .png), or None not to save it.
        decorations: draw the clouds and the small floating islands.
        sky: draw the sky; without it the background is transparent and the image is cropped to its contents.
        task: show the task at the top.
        label: how to describe the task there (by default worked out from the mask, e.g. 'blue AND NOT square').
        ghosts: draw a copy of the alien on every `ghosts`-th cell visited (the first and last always); 0 for only
            the last.
        zoom: size relative to the video's frames (2 gives 1920x1440).
    Returns the image (RGBA).
    """
    objects = episodes[0].objects[0]
    if any((episode.objects[0] != objects).any() for episode in episodes):
        raise ValueError('the episodes must have their objects in the same places to share a board')
    size = (SIZE[0] * zoom, SIZE[1] * zoom)
    canvas = scenery(decorations, sky).resize(size, Image.LANCZOS)
    items = standing(objects)
    for i, episode in enumerate(episodes):
        colour = PATH_COLOUR if len(episodes) == 1 else PATH_COLOURS[i % len(PATH_COLOURS)]
        offset = (i - (len(episodes) - 1) / 2) * PATH_SPREAD  # side by side where paths share cells
        cells = ghost_items(episode, items, ghosts)
        canvas.alpha_composite(path_layer(cells, zoom, colour, offset))
    layer = Image.new('RGBA', SIZE)
    for _, _, item, position, alpha in sorted(items, key=lambda item: item[:2]):
        paste(layer, item, position, alpha)
    canvas.alpha_composite(layer.resize(size, Image.LANCZOS))
    if task:
        banner = Image.new('RGBA', SIZE)
        draw_task(banner, label or task_label(episodes[0]))
        canvas.alpha_composite(banner.resize(size, Image.LANCZOS))
    if not sky:
        box, pad = canvas.getbbox(), 20 * zoom
        canvas = canvas.crop((max(box[0] - pad, 0), max(box[1] - pad, 0), min(box[2] + pad, size[0]),
                              min(box[3] + pad, size[1])))
    if path is not None:
        canvas.save(path)
    return canvas


def ghost_items(episode, items, ghosts):
    """Add to `items` (as from `standing`) the copies of the alien along `episode`, one every `ghosts` cells
    visited (the first and last always; 0 for only the last). Returns the cells visited, in order."""
    # The cells visited, in order, without repeats from staying or bumping into walls.
    visits = [0] + [t for t in range(1, len(episode.player))
                    if tuple(episode.player[t]) != tuple(episode.player[t - 1])]
    cells = [tuple(episode.player[t]) for t in visits]
    shown = {0, len(visits) - 1} | (set(range(0, len(visits), ghosts)) if ghosts else set())
    if not ghosts:
        shown = {len(visits) - 1}
    collected = int(episode.collected[-1])
    for n, t in enumerate(visits):
        if n not in shown:
            continue
        final = n == len(visits) - 1
        facing = facing_at(episode, t)
        if final and collected >= 0 and verdict(episode, len(episode.player) - 1) != 0:
            pose = PLAYER.format('jump' if verdict(episode, len(episode.player) - 1) > 0 else 'hurt')
        elif final or facing is None:
            pose = PLAYER.format('front' if facing is None else 'stand')
        else:
            pose = WALK.format(3)  # mid-stride
        alpha = 0.25 + 0.45 * n / max(1, len(visits) - 1)
        if final:  # see-through when on the object it picked up, so that the object shows
            alpha = ON_OBJECT_OPACITY if collected >= 0 else 1.0
        depth = sum(cells[n]) + 0.5
        x, y = screen(cells[n])
        items += [(depth, 2, shadow(34 * SCALE), (x, y), alpha),
                  (depth, 4, sprite(pose, PLAYER_SCALE, 'bottom', facing == 'left', yellow=True), (x, y + 4), alpha)]
    return cells


PATH_COLOUR, PATH_OUTLINE = (255, 255, 255), (40, 90, 30)
PATH_COLOURS = [(255, 255, 255), (255, 214, 40), (255, 120, 190), (110, 220, 255), (255, 150, 60), (190, 150, 255)]
PATH_SPREAD = 6  # pixels between the paths of different episodes, so that they show where they share cells


def path_layer(cells, zoom, colour=PATH_COLOUR, offset=0.0):
    """The line along `cells` (the cells visited, in order), on the ground, in `colour` and shifted `offset`
    pixels sideways, with a ring at the start and an arrow halfway along each move, on a transparent layer the
    size of the frame enlarged by `zoom`."""
    k = 3 * zoom  # drawn larger and shrunk, to smooth it
    layer = Image.new('RGBA', (SIZE[0] * k, SIZE[1] * k))
    draw = ImageDraw.Draw(layer)
    points = [((x + offset) * k, y * k) for x, y in map(screen, cells)]
    if len(points) > 1:
        for colour_, width in [(PATH_OUTLINE + (150,), 9), (colour + (230,), 5)]:
            draw.line(points, fill=colour_, width=round(width * k), joint='curve')
            for x, y in points[:1] + points[-1:]:  # round ends
                r = width * k / 2
                draw.ellipse((x - r, y - r, x + r, y + r), fill=colour_)
        for (x0, y0), (x1, y1) in zip(points, points[1:]):
            mx, my = (x0 + x1) / 2, (y0 + y1) / 2
            length = math.hypot(x1 - x0, y1 - y0)
            ux, uy, a = (x1 - x0) / length, (y1 - y0) / length, 7 * k
            draw.polygon([(mx + ux * a, my + uy * a), (mx - ux * a - uy * a, my - uy * a + ux * a),
                          (mx - ux * a + uy * a, my - uy * a - ux * a)], fill=PATH_OUTLINE + (220,))
    x, y = points[0]
    r = 11 * k
    draw.ellipse((x - r, y - r * HALF_H / HALF_W, x + r, y + r * HALF_H / HALF_W), outline=colour + (230,),
                 width=round(3 * k))
    return layer.resize((SIZE[0] * zoom, SIZE[1] * zoom), Image.LANCZOS)


def draw_islet(position, scale, haze, blocks, plants):
    """A small floating island, on a transparent layer the size of the screen: its top-back block's top face
    centred at `position`, blocks `scale` times the size of the island's, blended `haze` of the way to the sky's
    colour, with `blocks` as (row, column) offsets and `plants` as (block, sprite) pairs. See ISLETS."""
    layer = Image.new('RGBA', SIZE)
    half_w, half_h = 55.5 * scale, 32 * scale

    def place(block):
        return position[0] + (block[1] - block[0]) * half_w, position[1] + sum(block) * half_h

    blocks = sorted(blocks, key=sum)
    for block in blocks:
        x, y = place(block)
        paste(layer, sprite(DIRT, scale), (x, y + 64 * scale))
    for block in blocks:
        paste(layer, sprite(GRASS, scale), place(block))
    for block, plant in sorted(plants, key=lambda plant: sum(plant[0])):
        x, y = place(block)
        paste(layer, sprite(plant, 1.6 * scale, 'bottom'), (x, y + 6 * scale))
    if haze:
        sky = Image.new('RGBA', SIZE, SKY[1] + (255,))
        sky.putalpha(layer.getchannel('A'))
        layer = Image.blend(layer, sky, haze)
    return layer


@lru_cache(maxsize=None)
def font(size):
    """The HUD's font, `size` pixels high."""
    return ImageFont.truetype(str(FONT), size)


def describe(task):
    """A short Boolean description of a task mask, e.g. 'blue AND NOT square'."""
    task = tuple(bool(x) for x in task)
    if all(task):
        return 'anything'
    if not any(task):
        return 'nothing'
    atoms = {'purple': bx.PURPLE, 'beige': bx.BEIGE, 'blue': bx.BLUE, 'square': bx.SQUARE, 'circle': bx.CIRCLE}
    literals = list(atoms.items()) + [('NOT ' + name, ~mask) for name, mask in atoms.items()]
    operators = [('AND', np.logical_and), ('OR', np.logical_or)]
    pairs = [(f'{a} {op} {b}', f(ma, mb)) for (a, ma), (b, mb) in itertools.combinations(literals, 2)
             for op, f in operators]
    triples = ((f'({a}) {op} {b}', f(ma, mb)) for a, ma in pairs for b, mb in literals for op, f in operators)
    for name, mask in itertools.chain(literals, pairs, triples):
        if tuple(mask) == task:
            return name
    return ' OR '.join(' '.join(name.split('_')[::-1]) for name, wanted in zip(bx.OBJECTS, task) if wanted)


def facing_at(episode, t):
    """Which way the alien faces in state t of `episode`: 'left' or 'right' after its last move, or None before
    the first."""
    moves = [int(a) for a in episode.action[1:t + 1] if a < 4]
    if not moves:
        return None
    return 'right' if moves[-1] in (0, 1) else 'left'  # north and east go right on screen


def run_frame(episode, t, a):
    """The walk animation frame a fraction `a` of the way through the move into state t of `episode`.

    The cycle follows the distance walked, so the feet keep pace with the ground and carry on across steps.
    """
    walked = np.any(episode.player[1:t] != episode.player[:t - 1], axis=1).sum() + a
    return int(walked * 11 / CELLS_PER_CYCLE) % 11


def ease(x):
    """`x` from 0 to 1, eased: fast at first, then slowing to a stop."""
    return 1 - (1 - x) ** 3


def progress(k, span):
    """How far through `span` frame `k` is, from 0 to 1."""
    if k is None:
        return 1.0
    return min(max((k - span[0]) / (span[1] - span[0]), 0.0), 1.0)


def is_multi(episode):
    """Whether `episode` is from the multi-object game (`multi.py`)."""
    return hasattr(episode, 'present')


def presence(episode, t):
    """Which objects are on the board in state t of `episode`: (6,) bool. (In the original game, all but the one
    picked up.)"""
    if is_multi(episode):
        return np.asarray(episode.present[t], bool)
    return np.arange(6) != episode.collected[t]


def held(episode, t):
    """The object in the inventory in state t of `episode` (an index), or -1."""
    return int((episode.held if is_multi(episode) else episode.collected)[t])


def verdict(episode, t):
    """How the pick-up into state t of `episode` went: 1 good, -1 bad, or 0 for a pick-up in the multi-object game
    that neither makes progress nor fails."""
    if not is_multi(episode):
        return 1 if episode.task[0][episode.collected[t]] else -1
    if episode.rejecting[t][episode.q[t]]:
        return -1
    return 1 if episode.q[t] != episode.q[t - 1] else 0


def task_label(episode, t=0):
    """The task panel's text in state t of `episode`: its task mask described (see `describe`), or in the
    multi-object game the objects wanted next (those last wanted, once it has ended)."""
    if not is_multi(episode):
        return describe(episode.task[0])
    wanted = [s for s in range(t + 1) if np.any(episode.task[s])]
    return describe(episode.task[wanted[-1] if wanted else t])


def kind(episode, t):
    """What happens in `episode` in the transition into state t: 'move', 'pickup' or 'end' (after a pick-up: the
    episode ends, or in the multi-object game the collected frame clears)."""
    if episode.collected[t - 1] >= 0:
        return 'end'
    return 'pickup' if episode.collected[t] >= 0 else 'move'


def character(episode, t, k, transition, frames_per_step):
    """The alien k frames into `transition` (as from `kind`, or 'start' or 'settled') into state t of `episode`,
    with `frames_per_step` frames per move (k=None: once it has finished): (sprite, cell (fractional while
    walking), depth for drawing order, hop height)."""
    facing = facing_at(episode, t)
    flip = facing == 'left'
    cell, depth, hop = tuple(episode.player[t]), sum(episode.player[t]), 0.0
    pose = PLAYER.format('front' if facing is None else 'stand')
    if transition == 'move' and k is not None and tuple(episode.player[t - 1]) != cell:
        a = (k + 1) / frames_per_step
        start = episode.player[t - 1]
        cell = tuple(start + a * (episode.player[t] - start))
        depth = max(sum(start), sum(episode.player[t]))
        pose = WALK.format(run_frame(episode, t, a) + 1)
    elif transition == 'pickup' and k is not None and k < CROUCH[1]:
        pose = PLAYER.format('duck')
    elif transition == 'pickup' and k is not None and k < POP[1]:
        pose = PLAYER.format('jump')
        hop = 22 * math.sin(math.pi * progress(k, POP))
    elif transition == 'pickup' and k is not None and k < VERDICT:
        pose = PLAYER.format('front')  # watching the object fly off
    elif episode.collected[t] >= 0 and (k is None or k >= VERDICT) and verdict(episode, t) != 0:
        good = verdict(episode, t) > 0
        pose = PLAYER.format('jump' if good else 'hurt')
        if good and k is not None:
            hop = 28 * math.sin(math.pi * progress(k, (VERDICT, PICKUP_FRAMES)))
    return sprite(pose, PLAYER_SCALE, 'bottom', flip, yellow=True), cell, depth, hop


def draw(episode, t, k=None, label=None, frames_per_step=FRAMES_PER_STEP):
    """A frame of the video, as a PIL image.

    Args:
        episode: a recorded episode (see `env.load_episode`).
        t: the state the frame leads to (an index into the recorded states).
        k: how many frames into the transition from state t-1 to state t, or None for once it has finished.
        label: how to describe the task at the top (by default worked out from the mask).
        frames_per_step: frames per move, for the walk.
    """
    canvas = scenery().copy()
    transition = kind(episode, t) if t > 0 else 'start'
    if transition == 'end':
        transition, k = 'settled', None
    picking = transition == 'pickup' and k is not None
    collected = int(episode.collected[t])
    pickup_k = k if picking else None  # progress through the pick-up; None once it is over

    # Everything that stands on the island, drawn from back to front.
    items = []
    for r, c in np.argwhere(bx.BOARD[1:-1, 1:-1]) + 1:
        items.append((r + c, 0, ledge(), screen((r, c)), 1.0))
    present = presence(episode, t)
    for i, name in enumerate(bx.OBJECTS):
        colour = COLOURS[name.split('_')[1]]
        if i == collected:  # picked up from its cell before this step (it may have respawned elsewhere since)
            where, depth = screen(episode.objects[t - 1, i]), sum(episode.objects[t - 1, i])
            if picking and 0 < progress(k, GLOW) < 1:
                items.append((depth, 1, glow(colour, progress(k, GLOW)), where, 1.0))
            if picking and 0 < progress(k, RIPPLE) < 1:
                items.append((depth, 1, ripple(colour, progress(k, RIPPLE)), where, 1.0))
            if progress(pickup_k, POP) == 0:
                items.append((depth, 2, shadow(30 * SCALE), where, 1.0))
                items.append((depth, 3, thing(name), where, 1.0))
        if present[i]:  # a respawned object fades in at its new cell as the old one reaches the inventory
            alpha = progress(pickup_k, ARRIVE) if i == collected else 1.0
            where, depth = screen(episode.objects[t, i]), sum(episode.objects[t, i])
            items.append((depth, 2, shadow(30 * SCALE), where, alpha))
            items.append((depth, 3, thing(name), where, alpha))
    player, cell, depth, hop = character(episode, t, k, transition, frames_per_step)
    x, y = screen(cell)
    items.append((depth + 0.5, 2, shadow(max(14.0, 34 - hop) * SCALE), (x, y), 1.0))
    items.append((depth + 0.5, 4, player, (x, y + 4 - hop), 1.0))
    for _, _, item, position, alpha in sorted(items, key=lambda item: item[:2]):
        if alpha > 0:
            paste(canvas, item, position, alpha)

    # The collected object popping up and flying to the inventory, with its effects, on top of everything; it
    # takes the place of whatever was there.
    in_inventory = collected < 0 or progress(pickup_k, FLIGHT) == 1
    before = held(episode, t - 1) if t > 0 and collected >= 0 else -1
    draw_hud(canvas, episode, held(episode, t) if in_inventory else before, progress(pickup_k, ARRIVE),
             progress(pickup_k, (VERDICT, VERDICT + 8)),
             label or task_label(episode, t - 1 if picking and k < VERDICT else t),  # changes with the verdict
             verdict(episode, t) if collected >= 0 else 0, before if picking and not in_inventory else -1,
             progress(pickup_k, REPLACE))
    if picking and progress(k, POP) > 0 and progress(k, FLIGHT) < 1:
        name = bx.OBJECTS[collected]
        colour = COLOURS[name.split('_')[1]]
        where = screen(episode.objects[t - 1, collected])
        peak = (where[0], where[1] - RISE)
        if 0 < progress(k, FLASH) < 1:
            p = progress(k, FLASH)
            paste(canvas, solid(FLASH_STAR, (255, 250, 220), round(0.25 * math.sin(math.pi * p) + 0.01, 3)), peak,
                  alpha=1 - p)
        if 0 < progress(k, SPARKLES) < 1:
            draw_sparkles(canvas, peak, colour, progress(k, SPARKLES))
        for j in range(1, 6):  # twinkles left behind along the flight
            p = progress(k - 1.5 * j, FLIGHT)
            if 0 < p and progress(k, FLIGHT) > 0:
                paste(canvas, solid(TWINKLE, (255, 255, 255), round(0.04 * (1 - j / 7), 3)), flight(peak, p)[0],
                      alpha=0.8 * (1 - j / 6))
        paste(canvas, *lifted(name, peak, where, k))
    return canvas.convert('RGB')


def flight(peak, p):
    """Position and size of an object a fraction p of the way along its flight from `peak` to the slot."""
    p = 3 * p ** 2 - 2 * p ** 3  # ease in and out
    end = (SLOT_CENTRE[0], SLOT_CENTRE[1] + 14)
    x = peak[0] + p * (end[0] - peak[0])
    y = peak[1] + p * (end[1] - peak[1]) - 70 * math.sin(math.pi * p)
    return (x, y), 1 - p * (1 - SLOT_SIZE)


def lifted(name, peak, where, k):
    """Object `name` k frames into its pick-up, while it pops up from `where` (its cell on screen) to `peak` and
    then flies to the inventory: (item, position)."""
    if k < FLIGHT[0]:
        p = progress(k, POP)
        overshoot = 1 + 2.7 * (p - 1) ** 3 + 1.7 * (p - 1) ** 2  # eases out, past the top and back
        position, size = (where[0], where[1] + overshoot * (peak[1] - where[1])), 1.0
    else:
        position, size = flight(peak, progress(k, FLIGHT))
    image, (dx, dy) = thing(name, round(size, 2))
    if name.startswith('circle'):  # coins spin about their upright axis
        sx, sy = max(0.12, abs(math.cos(math.pi * (k - POP[0]) / 10))), 1.0
    else:  # crates squash as they leave the ground, then stretch and settle
        p = progress(k, POP)
        sy = 1 + 0.25 * math.sin(2.5 * math.pi * p) * (1 - p)
        sx = 1 / sy
    image = image.resize((max(1, round(image.width * sx)), max(1, round(image.height * sy))), Image.LANCZOS)
    return (image, (dx * sx, dy * sy)), position


def ripple(colour, p):
    """A ring in the object's colour spreading over the ground and fading as p goes from 0 to 1."""
    ring, _ = solid(RING, colour, 1.0)
    width = round(2 * HALF_W * (0.4 + 1.6 * ease(p)))
    image = ring.resize((width, max(1, round(width * HALF_H / HALF_W))), Image.LANCZOS)
    image.putalpha(image.getchannel('A').point(lambda a: round(a * (1 - p))))
    return image, (-image.width / 2, -image.height / 2)


def glow(colour, p):
    """A soft ellipse in the object's colour that grows and fades as p goes from 0 to 1."""
    w, h = (1.0 + 1.2 * p) * HALF_W * 1.1, (1.0 + 1.2 * p) * HALF_H * 1.1
    pad = 16
    image = Image.new('RGBA', (round(2 * w) + 2 * pad, round(2 * h) + 2 * pad), colour + (0,))
    alpha = Image.new('L', image.size, 0)
    ImageDraw.Draw(alpha).ellipse((pad, pad, image.width - pad, image.height - pad),
                                  fill=round(230 * min(1.0, 4 * p) * (1 - p)))
    image.putalpha(alpha.filter(ImageFilter.GaussianBlur(8)))
    return image, (-image.width / 2, -image.height / 2)


def draw_sparkles(canvas, where, colour, p):
    """Eight stars drawn on `canvas`, flying out from `where` and fading as p goes from 0 to 1, half white and
    half in `colour`."""
    for i in range(8):
        angle = 2 * math.pi * (i + 0.5) / 8
        distance = 20 + 60 * ease(p)
        x = where[0] + distance * math.cos(angle)
        y = where[1] - 20 + distance * math.sin(angle) * 0.7 - 30 * p
        star = solid(SPARKLE, (255, 255, 255) if i % 2 else colour, 0.05 * (1 - 0.5 * p))
        paste(canvas, star, (x, y), alpha=min(1.0, 2.5 * (1 - p)))


def draw_task(canvas, task):
    """`task` (text, e.g. 'blue AND NOT square') in a panel at the top of `canvas`: in smaller letters if it is long,
    and on two lines if they would be too small, so that it clears the inventory."""
    text = 'TASK: ' + task
    room = 2 * INVENTORY[0] - SIZE[0] - 76  # for the text, with the panel centred and its margins

    def fit(line, largest):
        return min(largest, int(26 * room / font(26).getlength(line)))

    size = fit(text, 26)
    if size < 18 and ' ' in task:
        spaces = [i for i, letter in enumerate(text) if letter == ' ' and text[:i].endswith((' OR', ' AND'))] or \
                 [i for i, letter in enumerate(text) if letter == ' ']
        middle = min(spaces, key=lambda i: abs(i - len(text) / 2))
        text = text[:middle] + '\n' + text[middle + 1:]
        size = min(fit(line, 16) for line in text.split('\n'))
    size = max(size, 1)
    width = round(max(font(size).getlength(line) for line in text.split('\n'))) + 56
    top, height = TASK_PANEL
    canvas.alpha_composite(panel(width, height), ((SIZE[0] - width) // 2, top))
    ImageDraw.Draw(canvas).text((SIZE[0] // 2, top + (height - DEPTH) / 2), text, font=font(size), fill=TEXT_COLOUR,
                                anchor='mm', align='center', stroke_width=2, stroke_fill=TEXT_OUTLINE)


def draw_hud(canvas, episode, collected, arrival, verdict, label, outcome=0, leaving=-1, leave=0.0):
    """The HUD on `canvas`: the task at the top (`label`, or worked out from the mask of `episode`), and in the
    corner the inventory slot, holding object `collected` (an index, or -1 for none) as it lands (`arrival` from
    0 to 1), with a tick (`outcome` 1) or cross (-1) popping up as `verdict` goes from 0 to 1. Object `leaving`
    (or -1), already in the slot, rises and fades as `leave` goes from 0 to 1, making way for the next."""
    draw_task(canvas, label or task_label(episode))
    left, top, width, height = INVENTORY
    canvas.alpha_composite(panel(width, height), (left, top))
    canvas.alpha_composite(panel(SLOT_WIDTH, SLOT_WIDTH, SLOT, 16), SLOT_CORNER)
    if leaving >= 0:
        if leave < 1:
            paste(canvas, icon(bx.OBJECTS[leaving], round(1 - 0.5 * leave, 2)),
                  (SLOT_CENTRE[0], SLOT_CENTRE[1] - 24 * ease(leave)), alpha=1 - leave)
    elif collected >= 0:
        if 0 < arrival < 1:  # the slot pops as the object lands in it
            paste(canvas, solid(FLASH_STAR, (255, 255, 255), round(0.2 * (1 - arrival) + 0.01, 3)), SLOT_CENTRE,
                  alpha=1 - arrival)
        paste(canvas, icon(bx.OBJECTS[collected], round(1 + 0.3 * math.sin(math.pi * arrival), 2)), SLOT_CENTRE)
        if verdict > 0 and outcome != 0:
            scale = 1.1 * (1 + 0.4 * math.sin(math.pi * verdict))
            paste(canvas, sprite(TICK if outcome > 0 else CROSS, scale, 'centre'), VERDICT_CENTRE)


def frames(episode, label=None, frames_per_step=FRAMES_PER_STEP):
    """All the frames of the video of `episode`, as PIL images; `label` and `frames_per_step` are as for
    `draw`."""
    for _ in range(START_HOLD):
        yield draw(episode, 0, label=label)
    for t in range(1, len(episode.player)):
        n = {'move': frames_per_step, 'pickup': PICKUP_FRAMES, 'end': 0}[kind(episode, t)]
        for k in range(n):
            yield draw(episode, t, k, label, frames_per_step)
    last = draw(episode, len(episode.player) - 1, label=label)
    for _ in range(END_HOLD):
        yield last


def write_video(episode, path, label=None, fps=FPS, frames_per_step=FRAMES_PER_STEP, audio=True):
    """Write the video of an episode as an MP4.

    Args:
        episode: a recorded episode (see `env.load_episode`).
        path: the .mp4 file to write.
        label: how to describe the task at the top (by default worked out from the mask).
        fps: frames per second.
        frames_per_step: frames per move (a pick-up always takes PICKUP_FRAMES).
        audio: add the footsteps, pops and jingles.
    """
    encode(frames(episode, label, frames_per_step), path, fps,
           sound_events(episode, frames_per_step) if audio else None)


def write_video_together(episodes, path, label=None, fps=FPS, frames_per_step=FRAMES_PER_STEP, audio=False):
    """Write a video of several episodes played at once on one board (all with the same objects, e.g. from
    different starts): every alien, a little see-through, goes through its own episode at its own pace, picking
    up with a glow and a jump for joy or a hurt look while the others carry on. The objects stay on the board, as
    several aliens may pick up the same one, and there is no inventory. The arguments are as for `write_video`,
    with a list of episodes, except that it is silent unless `audio` is True."""
    encode(frames_together(episodes, label, frames_per_step), path, fps,
           sound_events_together(episodes, frames_per_step) if audio else None)


def encode(images, path, fps, sounds=None):
    """Write `images` (PIL) as an MP4 at `path` with `fps` frames per second, with `sounds` ((events, length in
    frames) as from `sound_events`) mixed in if given."""
    import imageio.v2 as imageio
    with tempfile.TemporaryDirectory() as tmp:
        silent = Path(tmp) / 'silent.mp4' if sounds else path
        with imageio.get_writer(silent, fps=fps, codec='libx264', quality=8, macro_block_size=16) as writer:
            for image in images:
                writer.append_data(np.asarray(image))
        if sounds:
            soundtrack = Path(tmp) / 'sound.wav'
            mix(*sounds, soundtrack, fps)
            subprocess.run([ffmpeg(), '-y', '-v', 'error', '-i', str(silent), '-i', str(soundtrack), '-c:v', 'copy',
                            '-c:a', 'aac', '-b:a', '128k', '-shortest', str(path)], check=True)


TOGETHER_OPACITY = 0.75  # of the aliens in a video of several episodes at once


def schedule(episode, frames_per_step=FRAMES_PER_STEP):
    """The steps of `episode` in its video: [(t, frames)] for each transition into state t."""
    lengths = {'move': frames_per_step, 'pickup': PICKUP_FRAMES, 'end': 0}
    return [(t, lengths[kind(episode, t)]) for t in range(1, len(episode.player))]


def moment(episode, f, frames_per_step=FRAMES_PER_STEP):
    """Where `episode` is `f` frames into its own video (before START_HOLD): (t, k, transition) as `character`
    takes them; f < 0 is before it starts, and past its end it stays settled."""
    if f < 0:
        return 0, None, 'start'
    for t, n in schedule(episode, frames_per_step):
        if f < n:
            return t, f, kind(episode, t)
        f -= n
    return len(episode.player) - 1, None, 'settled'


def draw_together(episodes, f, label=None, frames_per_step=FRAMES_PER_STEP):
    """A frame of `write_video_together`: each episode `f` frames into its own video (see `moment`). The other
    arguments are as for `draw`."""
    canvas = scenery().copy()
    items = standing(episodes[0].objects[0])
    for episode in episodes:
        t, k, transition = moment(episode, f, frames_per_step)
        player, cell, depth, hop = character(episode, t, k, transition, frames_per_step)
        x, y = screen(cell)
        if transition == 'pickup':
            where, colour = screen(episode.player[t]), COLOURS[bx.OBJECTS[episode.collected[t]].split('_')[1]]
            if 0 < progress(k, GLOW) < 1:
                items.append((sum(episode.player[t]), 1, glow(colour, progress(k, GLOW)), where, 1.0))
            if 0 < progress(k, RIPPLE) < 1:
                items.append((sum(episode.player[t]), 1, ripple(colour, progress(k, RIPPLE)), where, 1.0))
        items.append((depth + 0.5, 2, shadow(max(14.0, 34 - hop) * SCALE), (x, y), TOGETHER_OPACITY))
        items.append((depth + 0.5, 4, player, (x, y + 4 - hop), TOGETHER_OPACITY))
    for _, _, item, position, alpha in sorted(items, key=lambda item: item[:2]):
        paste(canvas, item, position, alpha)
    draw_task(canvas, label or task_label(episodes[0]))
    return canvas


def sound_events_together(episodes, frames_per_step=FRAMES_PER_STEP):
    """The sounds of `write_video_together`, as `sound_events` gives them for one episode: each alien's footsteps,
    pop and jingle at its own times (no inventory click). Footsteps that land together play once; other sounds
    that land together play once, louder by the square root of how many there are."""
    timed = {}
    for episode in episodes:
        for frame, sound_file, volume in sound_events(episode, frames_per_step)[0]:
            if sound_file != ARRIVE_SOUND:
                timed.setdefault((frame, sound_file), []).append(volume)
    events = [(frame, sound_file, volumes[0] if sound_file in FOOTSTEPS else volumes[0] * math.sqrt(len(volumes)))
              for (frame, sound_file), volumes in sorted(timed.items(), key=lambda item: item[0][0])]
    length = max(sum(n for _, n in schedule(episode, frames_per_step)) for episode in episodes)
    return events, START_HOLD + length + END_HOLD


def frames_together(episodes, label=None, frames_per_step=FRAMES_PER_STEP):
    """All the frames of `write_video_together`, as PIL images."""
    objects = episodes[0].objects[0]
    if any((episode.objects[0] != objects).any() for episode in episodes):
        raise ValueError('the episodes must have their objects in the same places to share a board')
    for _ in range(START_HOLD):
        yield draw_together(episodes, -1, label)
    length = max(sum(n for _, n in schedule(episode, frames_per_step)) for episode in episodes)
    for f in range(length):
        yield draw_together(episodes, f, label, frames_per_step)
    last = draw_together(episodes, length, label, frames_per_step)
    for _ in range(END_HOLD):
        yield last


def ffmpeg():
    """The path of the ffmpeg program that comes with imageio."""
    import imageio_ffmpeg
    return imageio_ffmpeg.get_ffmpeg_exe()


@lru_cache(maxsize=None)
def sound(path):
    """The sound file at `path` decoded to mono float samples at SAMPLE_RATE."""
    raw = subprocess.run([ffmpeg(), '-v', 'error', '-i', str(path), '-f', 'f32le', '-ac', '1', '-ar',
                          str(SAMPLE_RATE), '-'], capture_output=True, check=True).stdout
    return np.frombuffer(raw, np.float32)


def sound_events(episode, frames_per_step=FRAMES_PER_STEP):
    """The sounds in the video of `episode` with `frames_per_step` frames per move, following the same timeline
    as `frames`: ([(frame, sound file, volume)], the video's length in frames)."""
    events, frame, footsteps = [], START_HOLD, 0
    for t in range(1, len(episode.player)):
        transition = kind(episode, t)
        if transition == 'move' and tuple(episode.player[t - 1]) != tuple(episode.player[t]):
            for when in (0.25, 0.75):
                events.append((frame + round(when * frames_per_step), FOOTSTEPS[footsteps % 2], VOLUMES['footstep']))
                footsteps += 1
        elif transition == 'pickup':
            events += [(frame + POP[0], POP_SOUND, VOLUMES['pop']),
                       (frame + ARRIVE[0], ARRIVE_SOUND, VOLUMES['arrive'])]
            if verdict(episode, t) != 0:
                events.append((frame + VERDICT, GOOD_SOUND if verdict(episode, t) > 0 else BAD_SOUND,
                               VOLUMES['verdict']))
        frame += {'move': frames_per_step, 'pickup': PICKUP_FRAMES, 'end': 0}[transition]
    return events, frame + END_HOLD


def write_soundtrack(episode, path, fps=FPS, frames_per_step=FRAMES_PER_STEP):
    """Mix the sounds of `episode` into a 16-bit mono WAV file at `path`, as long as its video at `fps` frames
    per second with `frames_per_step` frames per move."""
    mix(*sound_events(episode, frames_per_step), path, fps)


def mix(events, length, path, fps=FPS):
    """Mix `events` ((frame, sound file, volume), as from `sound_events`) into a 16-bit mono WAV file at `path`,
    `length` frames long at `fps` frames per second."""
    track = np.zeros(round(length / fps * SAMPLE_RATE), np.float32)
    for frame, path_, volume in events:
        start = round(frame / fps * SAMPLE_RATE)
        samples = sound(path_)[:max(0, len(track) - start)]
        track[start:start + len(samples)] += volume * samples
    with wave.open(str(path), 'wb') as out:
        out.setnchannels(1)
        out.setsampwidth(2)
        out.setframerate(SAMPLE_RATE)
        out.writeframes((np.clip(track, -1, 1) * 32767).astype(np.int16).tobytes())


def write_frame(episode, step, path, label=None):
    """Save to `path` a still of `episode` once step `step` (an index into the recorded states) has finished,
    with the task described as `label` (by default worked out from the mask)."""
    draw(episode, step, label=label).save(path)


def main():
    """The command line: see the top of this file, or run with --help."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('episode', help='an episode saved with env.save_episode')
    parser.add_argument('out', help='an .mp4 file, or an image file with --frame or --trajectory')
    parser.add_argument('--frame', type=int, help='write one still frame at this step instead of a video')
    parser.add_argument('--trajectory', action='store_true', help='write a still of the whole path instead')
    parser.add_argument('--task', action='store_true', help='with --trajectory, show the task at the top')
    parser.add_argument('--no-sky', action='store_true', help='with --trajectory, a transparent background')
    parser.add_argument('--no-decorations', action='store_true', help='with --trajectory, no clouds or islands')
    parser.add_argument('--ghosts', type=int, default=1, help='with --trajectory, a ghost every N cells (0: none)')
    parser.add_argument('--label', help='how to describe the task (default: worked out from the mask)')
    parser.add_argument('--fps', type=int, default=FPS)
    parser.add_argument('--frames-per-step', type=int, default=FRAMES_PER_STEP)
    parser.add_argument('--no-audio', action='store_true', help='write the video without sound')
    args = parser.parse_args()
    episode = bx.load_episode(args.episode)
    if args.trajectory:
        trajectory(episode, args.out, decorations=not args.no_decorations, sky=not args.no_sky, task=args.task,
                   label=args.label, ghosts=args.ghosts)
    elif args.frame is not None:
        write_frame(episode, args.frame, args.out, args.label)
    else:
        write_video(episode, args.out, args.label, args.fps, args.frames_per_step, audio=not args.no_audio)


if __name__ == '__main__':
    main()
