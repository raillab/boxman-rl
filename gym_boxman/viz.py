"""Turn a recorded BoxMan episode (see `env.save_episode`) into an isometric MP4, or one still frame.

    python -m gym_boxman.viz episode.npz out.mp4
    python -m gym_boxman.viz episode.npz out.png --frame 7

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

from gym_boxman import env as bx

ASSETS = Path(__file__).resolve().parents[1] / 'assets'
BLOCKS = ASSETS / 'kenney_isometric-blocks' / 'PNG' / 'Platformer tiles'
PLATFORMER = ASSETS / 'kenney_platformer-art-deluxe' / 'Base pack'
UI = ASSETS / 'kenney_ui-pack'
PARTICLES = ASSETS / 'kenney_particle-pack' / 'PNG (Transparent)'
GRASS = BLOCKS / 'platformerTile_48.png'   # the top of the island
WALL_SIDES = GRASS                         # the inner wall cells: grass blocks...
WALL_TOP = BLOCKS / 'platformerTile_16.png'  # ...with the top of this mud block
DIRT = BLOCKS / 'platformerTile_01.png'    # the layer under it
CRATE = BLOCKS / 'platformerTile_22.png'   # squares
COIN = PLATFORMER / 'Items' / 'coinGold.png'  # circles
FLAT_CRATE = PLATFORMER / 'Tiles' / 'box.png'  # squares, in the inventory
PLAYER = str(PLATFORMER / 'Player' / 'p1_{}.png')  # front, stand, duck, jump, hurt
WALK = str(PLATFORMER / 'Player' / 'p1_walk' / 'PNG' / 'p1_walk{:02d}.png')
CLOUDS = [PLATFORMER / 'Items' / f'cloud{i}.png' for i in (1, 2, 3)]
SPARKLE = PARTICLES / 'star_06.png'
TWINKLE = PARTICLES / 'star_07.png'  # the trail behind a flying object
FLASH_STAR = PARTICLES / 'star_09.png'
RING = PARTICLES / 'circle_02.png'
TICK = UI / 'PNG' / 'Green' / 'Double' / 'icon_checkmark.png'
CROSS = UI / 'PNG' / 'Red' / 'Double' / 'icon_cross.png'
PANEL = UI / 'PNG' / 'Blue' / 'Double' / 'button_rectangle_depth_flat.png'
SLOT = UI / 'PNG' / 'Grey' / 'Double' / 'button_square_depth_flat.png'
FONT = UI / 'Font' / 'Kenney Future.ttf'

# Sounds, with their volumes: soft footsteps (two per cell, alternating), a pop as the object leaves the ground, a
# click as it lands in the inventory, and a rising or falling jingle with the verdict.
FOOTSTEPS = [UI / 'Sounds' / 'tap-a.ogg', UI / 'Sounds' / 'tap-b.ogg']
POP_SOUND = ASSETS / 'kenney_digital-audio' / 'Audio' / 'pepSound3.ogg'
ARRIVE_SOUND = UI / 'Sounds' / 'switch-a.ogg'
GOOD_SOUND = ASSETS / 'Jingle sounds (85 sounds)' / 'jingles_NES' / 'jingles_NES12.ogg'
BAD_SOUND = ASSETS / 'Jingle sounds (85 sounds)' / 'jingles_NES' / 'jingles_NES11.ogg'
VOLUMES = {'footstep': 0.2, 'pop': 0.5, 'arrive': 0.4, 'verdict': 0.7}
SAMPLE_RATE = 44100

# Decoration, all outside the island: small floating islands and clouds. An islet is its screen position, its
# scale, how hazy it is (0 near, 1 the colour of the sky), its blocks as (row, column) offsets, and its plants as
# (block, sprite) pairs.
ITEMS = PLATFORMER / 'Items'
ISLETS = [
    ((255, 150), 0.26, 0.35, [(0, 0), (0, 1)], []),
    ((665, 140), 0.22, 0.4, [(0, 0)], []),
    ((95, 255), 0.5, 0.1, [(0, 0), (0, 1)], [((0, 0), ITEMS / 'mushroomRed.png')]),
    ((865, 270), 0.45, 0.15, [(0, 0), (1, 0)], [((1, 0), ITEMS / 'plant.png')]),
    ((80, 565), 0.55, 0.0, [(0, 0), (0, 1), (1, 1)], [((0, 0), ITEMS / 'mushroomBrown.png'),
                                                      ((1, 1), ITEMS / 'plant.png')]),
    ((880, 575), 0.55, 0.0, [(0, 0), (1, 0), (1, 1)], [((0, 0), ITEMS / 'cactus.png')]),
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
    """An image scaled (and mirrored, and for the alien recoloured yellow), with the offset that puts `anchor` (in
    unscaled pixels, or 'bottom' for the bottom centre, or 'centre') at the position it is pasted at."""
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
    image, (dx, dy) = item
    if alpha < 1:
        image = image.copy()
        image.putalpha(image.getchannel('A').point(lambda a: round(a * alpha)))
    canvas.alpha_composite(image, (round(position[0] + dx), round(position[1] + dy)))


@lru_cache(maxsize=None)
def tinted(path, colour, scale, anchor):
    """A sprite recoloured with its shading kept: its brighter parts take the colour, its shadows stay dark."""
    image, offset = sprite(path, scale, anchor)
    grey = np.asarray(image.convert('L'), np.float32)
    white = np.percentile(grey[np.asarray(image.getchannel('A')) > 128], 90)
    rgb = np.clip(grey[..., None] / white * np.array(colour, np.float32), 0, 255).astype(np.uint8)
    out = Image.fromarray(rgb, 'RGB').convert('RGBA')
    out.putalpha(image.getchannel('A'))
    return out, offset


@lru_cache(maxsize=None)
def solid(path, colour, scale):
    """A white shape (an icon or a particle) in one colour, centred on its position."""
    image, offset = sprite(path, scale, 'centre')
    out = Image.new('RGBA', image.size, colour + (255,))
    out.putalpha(image.getchannel('A'))
    return out, offset


@lru_cache(maxsize=None)
def thing(name, size=1.0):
    """A recoloured crate (square), standing on its cell, or coin (circle), floating above it."""
    shape, colour = name.split('_')
    if shape == 'square':
        return tinted(CRATE, COLOURS[colour], size * CRATE_SCALE, (55.5, 96))  # anchored at the middle of its base
    image, (dx, dy) = tinted(COIN, COLOURS[colour], size * COIN_SCALE, 'bottom')
    return image, (dx, dy - size * COIN_LIFT)


@lru_cache(maxsize=None)
def icon(name, size=1.0):
    """A flat, recoloured crate or coin for the inventory, centred on its position."""
    shape, colour = name.split('_')
    path, scale = (FLAT_CRATE, 0.5) if shape == 'square' else (COIN, 1.0)
    image, _ = tinted(path, COLOURS[colour], size * scale, 'centre')
    box = image.getbbox()
    return image, (-(box[0] + box[2]) / 2, -(box[1] + box[3]) / 2)


@lru_cache(maxsize=None)
def shadow(width):
    """A soft dark ellipse on the ground."""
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
    """A UI panel stretched to size, keeping its corners (nine-slice)."""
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
def scenery():
    """The sky, the clouds, the small islands and the island itself, with no inner walls."""
    t = np.linspace(0, 1, SIZE[1])[:, None, None]
    sky = (1 - t) * np.array(SKY[0]) + t * np.array(SKY[1])
    back = Image.fromarray(np.broadcast_to(sky, (SIZE[1], SIZE[0], 3)).astype(np.uint8), 'RGB').convert('RGBA')
    for x, y, i in BACK_CLOUDS:
        paste(back, sprite(CLOUDS[i], 1.0, 'centre'), (x, y), alpha=0.9)
    for islet in ISLETS:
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
    for x, y, i in FRONT_CLOUDS:
        paste(back, sprite(CLOUDS[i], 1.3, 'centre'), (x, y), alpha=0.85)
    return back


def draw_islet(position, scale, haze, blocks, plants):
    """A small floating island, on a transparent layer the size of the screen."""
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
    """'left' or 'right' after the last move up to state t, or None before the first."""
    moves = [int(a) for a in episode.action[1:t + 1] if a < 4]
    if not moves:
        return None
    return 'right' if moves[-1] in (0, 1) else 'left'  # north and east go right on screen


def run_frame(episode, t, a):
    """The walk animation frame a fraction `a` of the way through the move into state t.

    The cycle follows the distance walked, so the feet keep pace with the ground and carry on across steps.
    """
    walked = np.any(episode.player[1:t] != episode.player[:t - 1], axis=1).sum() + a
    return int(walked * 11 / CELLS_PER_CYCLE) % 11


def ease(x):
    return 1 - (1 - x) ** 3


def progress(k, span):
    """How far through `span` frame `k` is, from 0 to 1."""
    if k is None:
        return 1.0
    return min(max((k - span[0]) / (span[1] - span[0]), 0.0), 1.0)


def kind(episode, t):
    """What happens in the transition into state t: 'move', 'pickup' or 'end' (after a pick-up)."""
    if episode.collected[t - 1] >= 0:
        return 'end'
    return 'pickup' if episode.collected[t] >= 0 else 'move'


def character(episode, t, k, transition, frames_per_step):
    """The alien's sprite, cell (fractional while walking), depth and hop height."""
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
    elif episode.collected[t] >= 0 and (k is None or k >= VERDICT):
        good = bool(episode.task[0][episode.collected[t]])
        pose = PLAYER.format('jump' if good else 'hurt')
        if good and k is not None:
            hop = 28 * math.sin(math.pi * progress(k, (VERDICT, PICKUP_FRAMES)))
    return sprite(pose, PLAYER_SCALE, 'bottom', flip, yellow=True), cell, depth, hop


def draw(episode, t, k=None, label=None, frames_per_step=FRAMES_PER_STEP):
    """The frame k frames into the transition from state t-1 to state t (k=None: once it has finished)."""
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
        items.append((r + c, 0, ledge(), screen((r, c))))
    for i, name in enumerate(bx.OBJECTS):
        colour = COLOURS[name.split('_')[1]]
        where = screen(episode.objects[t, i])
        depth = sum(episode.objects[t, i])
        if i == collected and picking:
            if 0 < progress(k, GLOW) < 1:
                items.append((depth, 1, glow(colour, progress(k, GLOW)), where))
            if 0 < progress(k, RIPPLE) < 1:
                items.append((depth, 1, ripple(colour, progress(k, RIPPLE)), where))
        if i != collected or progress(pickup_k, POP) == 0:
            items.append((depth, 2, shadow(30 * SCALE), where))
            items.append((depth, 3, thing(name), where))
    player, cell, depth, hop = character(episode, t, k, transition, frames_per_step)
    x, y = screen(cell)
    items.append((depth + 0.5, 2, shadow(max(14.0, 34 - hop) * SCALE), (x, y)))
    items.append((depth + 0.5, 4, player, (x, y + 4 - hop)))
    for _, _, item, position in sorted(items, key=lambda item: item[:2]):
        paste(canvas, item, position)

    # The collected object popping up and flying to the inventory, with its effects, on top of everything.
    in_inventory = collected >= 0 and progress(pickup_k, FLIGHT) == 1
    draw_hud(canvas, episode, collected if in_inventory else -1, progress(pickup_k, ARRIVE),
             progress(pickup_k, (VERDICT, VERDICT + 8)), label)
    if picking and progress(k, POP) > 0 and progress(k, FLIGHT) < 1:
        name = bx.OBJECTS[collected]
        colour = COLOURS[name.split('_')[1]]
        where = screen(episode.objects[t, collected])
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
    """The collected object k frames into the pick-up, while it pops up and flies: (item, position)."""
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
    """Eight stars flying out from the object and fading, half white and half in its colour."""
    for i in range(8):
        angle = 2 * math.pi * (i + 0.5) / 8
        distance = 20 + 60 * ease(p)
        x = where[0] + distance * math.cos(angle)
        y = where[1] - 20 + distance * math.sin(angle) * 0.7 - 30 * p
        star = solid(SPARKLE, (255, 255, 255) if i % 2 else colour, 0.05 * (1 - 0.5 * p))
        paste(canvas, star, (x, y), alpha=min(1.0, 2.5 * (1 - p)))


def draw_hud(canvas, episode, collected, arrival, verdict, label):
    """The task at the top, and the inventory slot with its verdict in the corner."""
    text = 'TASK: ' + (label or describe(episode.task[0]))
    width = round(font(26).getlength(text)) + 56
    top, height = TASK_PANEL
    canvas.alpha_composite(panel(width, height), ((SIZE[0] - width) // 2, top))
    ImageDraw.Draw(canvas).text((SIZE[0] // 2, top + (height - DEPTH) / 2), text, font=font(26), fill=TEXT_COLOUR,
                                anchor='mm', stroke_width=2, stroke_fill=TEXT_OUTLINE)

    left, top, width, height = INVENTORY
    canvas.alpha_composite(panel(width, height), (left, top))
    canvas.alpha_composite(panel(SLOT_WIDTH, SLOT_WIDTH, SLOT, 16), SLOT_CORNER)
    if collected >= 0:
        if 0 < arrival < 1:  # the slot pops as the object lands in it
            paste(canvas, solid(FLASH_STAR, (255, 255, 255), round(0.2 * (1 - arrival) + 0.01, 3)), SLOT_CENTRE,
                  alpha=1 - arrival)
        paste(canvas, icon(bx.OBJECTS[collected], round(1 + 0.3 * math.sin(math.pi * arrival), 2)), SLOT_CENTRE)
        if verdict > 0:
            good = bool(episode.task[0][collected])
            scale = 1.1 * (1 + 0.4 * math.sin(math.pi * verdict))
            paste(canvas, sprite(TICK if good else CROSS, scale, 'centre'), VERDICT_CENTRE)


def frames(episode, label=None, frames_per_step=FRAMES_PER_STEP):
    """All the frames of the video, as PIL images."""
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
    """Write the episode as an MP4, with sound unless `audio` is False."""
    import imageio.v2 as imageio
    with tempfile.TemporaryDirectory() as tmp:
        silent = Path(tmp) / 'silent.mp4' if audio else path
        with imageio.get_writer(silent, fps=fps, codec='libx264', quality=8, macro_block_size=16) as writer:
            for frame in frames(episode, label, frames_per_step):
                writer.append_data(np.asarray(frame))
        if audio:
            soundtrack = Path(tmp) / 'sound.wav'
            write_soundtrack(episode, soundtrack, fps, frames_per_step)
            subprocess.run([ffmpeg(), '-y', '-v', 'error', '-i', str(silent), '-i', str(soundtrack), '-c:v', 'copy',
                            '-c:a', 'aac', '-b:a', '128k', '-shortest', str(path)], check=True)


def ffmpeg():
    import imageio_ffmpeg
    return imageio_ffmpeg.get_ffmpeg_exe()


@lru_cache(maxsize=None)
def sound(path):
    """A sound file decoded to mono float samples at SAMPLE_RATE."""
    raw = subprocess.run([ffmpeg(), '-v', 'error', '-i', str(path), '-f', 'f32le', '-ac', '1', '-ar',
                          str(SAMPLE_RATE), '-'], capture_output=True, check=True).stdout
    return np.frombuffer(raw, np.float32)


def sound_events(episode, frames_per_step=FRAMES_PER_STEP):
    """(frame, sound file, volume) for each sound in the video, following the same timeline as `frames`."""
    events, frame, footsteps = [], START_HOLD, 0
    for t in range(1, len(episode.player)):
        transition = kind(episode, t)
        if transition == 'move' and tuple(episode.player[t - 1]) != tuple(episode.player[t]):
            for when in (0.25, 0.75):
                events.append((frame + round(when * frames_per_step), FOOTSTEPS[footsteps % 2], VOLUMES['footstep']))
                footsteps += 1
        elif transition == 'pickup':
            good = bool(episode.task[0][episode.collected[t]])
            events += [(frame + POP[0], POP_SOUND, VOLUMES['pop']),
                       (frame + ARRIVE[0], ARRIVE_SOUND, VOLUMES['arrive']),
                       (frame + VERDICT, GOOD_SOUND if good else BAD_SOUND, VOLUMES['verdict'])]
        frame += {'move': frames_per_step, 'pickup': PICKUP_FRAMES, 'end': 0}[transition]
    return events, frame + END_HOLD


def write_soundtrack(episode, path, fps=FPS, frames_per_step=FRAMES_PER_STEP):
    """Mix the episode's sounds into a 16-bit mono WAV file as long as its video."""
    events, length = sound_events(episode, frames_per_step)
    mix = np.zeros(round(length / fps * SAMPLE_RATE), np.float32)
    for frame, path_, volume in events:
        start = round(frame / fps * SAMPLE_RATE)
        samples = sound(path_)[:max(0, len(mix) - start)]
        mix[start:start + len(samples)] += volume * samples
    with wave.open(str(path), 'wb') as out:
        out.setnchannels(1)
        out.setsampwidth(2)
        out.setframerate(SAMPLE_RATE)
        out.writeframes((np.clip(mix, -1, 1) * 32767).astype(np.int16).tobytes())


def write_frame(episode, step, path, label=None):
    """A still of the board once step `step` (an index into the recorded states) has finished."""
    draw(episode, step, label=label).save(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('episode', help='an episode saved with env.save_episode')
    parser.add_argument('out', help='an .mp4 file, or an image file with --frame')
    parser.add_argument('--frame', type=int, help='write one still frame at this step instead of a video')
    parser.add_argument('--label', help='how to describe the task (default: worked out from the mask)')
    parser.add_argument('--fps', type=int, default=FPS)
    parser.add_argument('--frames-per-step', type=int, default=FRAMES_PER_STEP)
    parser.add_argument('--no-audio', action='store_true', help='write the video without sound')
    args = parser.parse_args()
    episode = bx.load_episode(args.episode)
    if args.frame is not None:
        write_frame(episode, args.frame, args.out, args.label)
    else:
        write_video(episode, args.out, args.label, args.fps, args.frames_per_step, audio=not args.no_audio)


if __name__ == '__main__':
    main()
