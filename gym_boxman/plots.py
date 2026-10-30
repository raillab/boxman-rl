"""Figures of results over the isometric board: value functions as smooth surfaces floating above the island.

    python -m gym_boxman.plots out.png --task "blue | purple"                    # one mock value function
    python -m gym_boxman.plots out.png --task blue --task purple --task "blue | purple"   # a stack, bottom up
    python -m gym_boxman.plots out.mp4 --task blue --task purple --animate      # morphing from one to the next

A value function is one value per cell (put the agent there, take V = max_a Q); walls are ignored. A surface
interpolates between cell centres with a cubic spline, with holes over the inner walls. Needs the `plots` extra.
"""
import argparse
from collections import deque

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from gym_boxman import env as bx, viz

BASE = 1.6 * viz.HALF_H        # height of the lowest value above the island (clear of the inner walls)
HEIGHT = 5.5 * viz.HALF_H      # from the lowest value to the highest, for a single surface
STACK_HEIGHT = 3 * viz.HALF_H  # ...and for each surface in a stack
STACK_GAP = 1.2 * viz.HALF_H   # between the top of one surface in a stack and the bottom of the next
TOP_MARGIN = 50                # pixels of the visualiser's frame above the highest possible point of a surface
SUBDIVISIONS = 8               # surface points per cell
MESH = 4                       # a mesh line every MESH points (two per cell)
SUPERSAMPLE = 3                # surfaces are drawn this much larger and shrunk, to smooth their edges
LIGHT = np.array([-0.5, -0.4, 0.75])  # towards the light, as (row, column, up): from the back left, above
INK = (40, 45, 60)             # mesh lines, posts and labels
LABEL_SIZE = 22                # of label text, in pixels of the visualiser's frame
HOLD, MORPH = 1.5, 1.0         # animation: seconds on each surface, seconds to morph into the next
FPS = {'.mp4': 30, '.gif': 20}  # frames per second while morphing, by format (GIFs are big)


def value_surface(values, objects, path=None, label=None, **style):
    """A value function as a surface floating over the island, with the objects but no alien or HUD.

    Args:
        values: (10, 10), one value per cell (row, column); walls are ignored.
        objects: the objects' cells, (6, 2) in the order of `env.OBJECTS`, or a dict from each name to its cell.
        path: where to save the image (any format Pillow writes, e.g. .png), or None not to save it.
        label: text naming the surface (e.g. 'Value function for blue objects'), or None for no label.
        **style: decorations, sky, zoom, opacity, posts, label_side, cmap, limits and font, as for `value_stack`.
    Returns the image (RGBA).
    """
    return value_stack([(values, label)], objects, path, **style)


def value_stack(layers, objects, path=None, decorations=True, sky=True, zoom=2, opacity=0.6, posts=True,
                label_side='right', cmap='RdYlBu_r', limits=None, font=viz.FONT):
    """Several value functions as surfaces stacked above the island, from the bottom up.

    Args:
        layers: (values, label) pairs, bottom first; `values` as for `value_surface`, `label` text or None.
        objects: the objects' cells, as for `value_surface`.
        path: where to save the image, or None not to save it.
        decorations: draw the clouds and the small floating islands.
        sky: draw the sky; without it the background is transparent and the image is cropped to its contents.
        zoom: size relative to the visualiser's frame (2 gives about 1920 pixels across).
        opacity: of the surfaces, so that what is behind them shows through.
        posts: draw thin posts from the island up to the corners of the top surface.
        label_side: 'right' or 'left': each label is joined to its surface by a horizontal line from a dot near
            the surface's corner on that side. The image grows on that side if the labels would not fit.
        cmap: a matplotlib colour map, from the lowest value to the highest.
        limits: (low, high) values for the bottom and top of the colour map and of each surface's height; by
            default the range of all the layers, so that they share a scale.
        font: a TrueType font file for the labels (the visualiser's Kenney Future by default).
    Returns the image (RGBA).
    """
    values = [np.asarray(v, float) for v, _ in layers]
    limits = limits or value_range(values)
    height = HEIGHT if len(layers) == 1 else STACK_HEIGHT
    bases = [BASE + i * (height + STACK_GAP) for i in range(len(layers))]
    headroom = headroom_for(bases[-1] + height)
    image = scene(cells(objects), decorations, sky, zoom, headroom)
    shapes = [shape(v, base, height, limits, cmap, zoom, headroom) for v, base in zip(values, bases)]

    behind, in_front = posts_layers(shapes[-1], image.size, zoom) if posts else (None, None)
    if behind:
        image.alpha_composite(behind)
    for s in shapes:  # bottom up: each surface is above, so in front of, the ones below
        image.alpha_composite(faded(draw_surface(s, image.size, zoom), opacity))
    if in_front:
        image.alpha_composite(in_front)
    labels = [(label, s, 1.0) for (_, label), s in zip(layers, shapes) if label]
    if labels:
        image = add_labels(image, labels, label_side, zoom, font, sky, headroom, [label for label, _, _ in labels],
                           shapes[0]['x'])

    if not sky:
        image = image.crop(margin(image.getbbox(), 20 * zoom, image.size))
    if path is not None:
        image.save(path)
    return image


def value_animation(layers, objects, path, hold=HOLD, morph=MORPH, fps=None, decorations=True, sky=True, zoom=1,
                    opacity=0.6, posts=True, label_side='right', cmap='RdYlBu_r', limits=None, font=viz.FONT):
    """A video that shows each value function in turn as a single surface, morphing smoothly from one to the
    next and back to the first, so that it loops.

    Args:
        layers: (values, label) pairs in the order to show them, as for `value_stack`.
        objects: the objects' cells, as for `value_surface`.
        path: the file to write: an .mp4 or a .gif.
        hold: seconds to show each surface.
        morph: seconds to morph from one surface into the next.
        fps: frames per second while morphing (default 30 for MP4, 20 for GIF, which gets big quickly).
        decorations: draw the clouds and the small floating islands.
        sky: draw the sky; without it the background is white (neither format has partial transparency).
        zoom: size relative to the visualiser's frame (1 gives about 1100 pixels across; 2 takes about four
            times as long).
        opacity, posts, label_side, cmap, limits, font: as for `value_stack`.
    """
    suffix = str(path).lower()[-4:]
    if suffix not in FPS:
        raise ValueError('the animation must be an .mp4 or a .gif')
    fps = fps or FPS[suffix]
    values = [np.asarray(v, float) for v, _ in layers]
    texts = [label or '' for _, label in layers]
    limits = limits or value_range(values)
    headroom = headroom_for(BASE + HEIGHT)
    board = scene(cells(objects), decorations, sky, zoom, headroom)
    if not sky:
        white = Image.new('RGBA', board.size, (255, 255, 255, 255))
        white.alpha_composite(board)
        board = white

    def frame(v, labels):
        s = shape(v, BASE, HEIGHT, limits, cmap, zoom, headroom)
        image = board.copy()
        behind, in_front = posts_layers(s, image.size, zoom) if posts else (None, None)
        if behind:
            image.alpha_composite(behind)
        image.alpha_composite(faded(draw_surface(s, image.size, zoom), opacity))
        if in_front:
            image.alpha_composite(in_front)
        image = add_labels(image, [(text, s, alpha) for text, alpha in labels if text and alpha > 0], label_side,
                           zoom, font, sky, headroom, texts, s['x'])
        image = image.convert('RGB')
        return np.asarray(image.crop((0, 0, image.width // 2 * 2, image.height // 2 * 2)))  # even, for H.264

    def frames():
        """(frame, seconds to show it) for the whole loop."""
        for i in range(len(values)):
            yield frame(values[i], [(texts[i], 1.0)]), hold
            if len(values) == 1:
                return
            j = (i + 1) % len(values)
            steps = round(morph * fps)
            for f in range(1, steps):
                t = f / steps
                e = t * t * (3 - 2 * t)  # eases in and out
                yield frame((1 - e) * values[i] + e * values[j],
                            [(texts[i], max(0.0, 1 - 2 * t)), (texts[j], max(0.0, 2 * t - 1))]), 1 / fps

    if suffix == '.mp4':
        import imageio.v2 as imageio
        with imageio.get_writer(path, fps=fps, codec='libx264', quality=8, macro_block_size=1) as writer:
            for image, seconds in frames():
                for _ in range(max(1, round(seconds * fps))):
                    writer.append_data(image)
    else:  # a held surface is one frame shown for longer; each frame gets its own palette, with dithering
        steps = round(morph * fps)
        durations = ([round(1000 * hold)] + [round(1000 / fps)] * (steps - 1)) * len(values)
        durations = durations[:1] if len(values) == 1 else durations
        gif = (Image.fromarray(image).quantize(256, Image.Quantize.FASTOCTREE, dither=Image.Dither.FLOYDSTEINBERG)
               for image, _ in frames())
        first = next(gif)
        first.save(path, save_all=True, append_images=gif, duration=durations, loop=0, optimize=False,
                   disposal=1)


# ---------------------------------------------------------------------------
# Pieces
# ---------------------------------------------------------------------------

def cells(objects):
    """The objects' cells as a (6, 2) array, from an array or a dict by name."""
    if isinstance(objects, dict):
        objects = [objects[name] for name in bx.OBJECTS]
    return np.asarray(objects)


def value_range(values):
    """(lowest, highest) value over the free cells of all of `values` (a list of (10, 10) arrays)."""
    free = np.concatenate([v[~bx.BOARD] for v in values])
    return np.nanmin(free), np.nanmax(free)


def headroom_for(top):
    """Pixels to add above the visualiser's frame so that a surface reaching `top` above the island fits."""
    return round(max(0.0, top - (viz.ORIGIN[1] + 2 * viz.HALF_H)) + TOP_MARGIN)


def scene(objects, decorations, sky, zoom, headroom):
    """The board (island, inner walls and `objects`, no alien or HUD) with `headroom` pixels of sky above it,
    enlarged by `zoom`; `decorations` and `sky` are as for `value_stack`."""
    size = (viz.SIZE[0], viz.SIZE[1] + headroom)
    image = background(size, 1, sky, headroom)
    image.alpha_composite(viz.board(objects, decorations, sky), (0, headroom))
    return image.resize((size[0] * zoom, size[1] * zoom), Image.LANCZOS)


def background(size, zoom, sky, headroom):
    """An empty canvas `size` pixels: if `sky`, the visualiser's sky enlarged by `zoom` (plain for the `headroom`
    above its frame, then its gradient), otherwise transparent."""
    if not sky:
        return Image.new('RGBA', size)
    t = np.clip((np.arange(size[1]) / zoom - headroom) / viz.SIZE[1], 0, 1)[:, None, None]
    colours = (1 - t) * np.array(viz.SKY[0]) + t * np.array(viz.SKY[1])
    return Image.fromarray(np.broadcast_to(colours, (size[1], size[0], 3)).astype(np.uint8)).convert('RGBA')


def surface(values):
    """The surface interpolating `values` ((10, 10)) over the island's cell centres: (rows, columns, heights), each
    a square grid with SUBDIVISIONS points per cell. The inner walls get the mean of their free neighbours, so
    that the surface around them stays smooth; it is drawn with holes over them."""
    from scipy.interpolate import RectBivariateSpline

    inside = values[1:-1, 1:-1].copy()
    inside[bx.BOARD[1:-1, 1:-1]] = np.nan
    while np.isnan(inside).any():
        padded = np.pad(inside, 1, constant_values=np.nan)
        neighbours = np.stack([padded[:-2, 1:-1], padded[2:, 1:-1], padded[1:-1, :-2], padded[1:-1, 2:]])
        counts = (~np.isnan(neighbours)).sum(0)
        fill = np.where(counts > 0, np.nansum(neighbours, 0) / np.maximum(counts, 1), np.nan)
        inside = np.where(np.isnan(inside), fill, inside)
    centres = np.arange(1, bx.BOARD.shape[0] - 1)
    fine = np.linspace(centres[0], centres[-1], (len(centres) - 1) * SUBDIVISIONS + 1)
    rows, cols = np.meshgrid(fine, fine, indexing='ij')
    return rows, cols, RectBivariateSpline(centres, centres, inside)(fine, fine)


def shape(values, base, height, limits, cmap, zoom, headroom):
    """Where the surface for `values` goes and how it looks, with its lowest possible value (`limits[0]`) `base`
    pixels above the island and its highest (`limits[1]`) `height` pixels higher, coloured with the matplotlib
    colour map `cmap`, on an image enlarged by `zoom` with `headroom` pixels added above the frame: a dict of its
    points on screen ('x', 'y'), the ground under them ('ground'), their shaded colours ('colours'), and which
    quads are drawn ('kept': those not over a wall)."""
    from matplotlib import colormaps

    rows, cols, heights = surface(values)
    low, high = limits
    level = np.clip((heights - low) / max(high - low, 1e-9), 0, 1)
    z = base + height * level
    ground = headroom + viz.ORIGIN[1] + (cols + rows) * viz.HALF_H
    step = 1 / SUBDIVISIONS
    d_row, d_col = np.gradient(z / (2 * viz.HALF_H), step)  # slope, in cells of height per cell
    normals = np.stack([-d_row, -d_col, np.ones_like(z)], -1)
    normals /= np.linalg.norm(normals, axis=-1, keepdims=True)
    shade = 0.8 + 0.3 * np.clip(normals @ (LIGHT / np.linalg.norm(LIGHT)), 0, 1)
    n = len(rows) - 1
    kept = np.array([[not bx.BOARD[round(rows[i, j] + step / 2), round(cols[i, j] + step / 2)]
                      for j in range(n)] for i in range(n)])
    return {'x': (viz.ORIGIN[0] + (cols - rows) * viz.HALF_W) * zoom, 'y': (ground - z) * zoom,
            'ground': ground * zoom, 'colours': np.clip(colormaps[cmap](level)[..., :3] * shade[..., None], 0, 1),
            'kept': kept}


def draw_surface(s, size, zoom):
    """The surface `s` (from `shape`), opaque on a transparent layer `size` pixels: one quad per pair of
    neighbouring points, drawn back to front, with mesh lines as thick as suits `zoom`."""
    k = SUPERSAMPLE
    x, y, colours, kept = s['x'] * k, s['y'] * k, s['colours'], s['kept']
    layer = Image.new('RGBA', (size[0] * k, size[1] * k))
    draw = ImageDraw.Draw(layer)
    width = max(1, round(0.7 * zoom * k))
    n = kept.shape[0]
    for i, j in sorted(np.argwhere(kept), key=lambda q: (q[0] + q[1], q[0])):
        corners = [(i, j), (i, j + 1), (i + 1, j + 1), (i + 1, j)]
        colour = tuple(round(255 * c) for c in colours[i:i + 2, j:j + 2].mean((0, 1))) + (255,)
        draw.polygon([(x[p], y[p]) for p in corners], fill=colour)
        # Mesh lines: each quad draws its back edges, and its front edges where nothing is drawn in front.
        edges = [(i % MESH == 0, (i, j), (i, j + 1)), (j % MESH == 0, (i, j), (i + 1, j)),
                 ((i + 1) % MESH == 0 and (i + 1 == n or not kept[i + 1, j]), (i + 1, j), (i + 1, j + 1)),
                 ((j + 1) % MESH == 0 and (j + 1 == n or not kept[i, j + 1]), (i, j + 1), (i + 1, j + 1))]
        for on, a, b in edges:
            if on:
                draw.line([(x[a], y[a]), (x[b], y[b])], fill=INK + (255,), width=width)
    return layer.resize(size, Image.LANCZOS)


def faded(layer, opacity):
    """`layer` (changed in place) with its transparency scaled by `opacity`."""
    layer.putalpha(layer.getchannel('A').point(lambda a: round(a * opacity)))
    return layer


def posts_layers(s, size, zoom):
    """Thin posts from the island up to the corners of surface `s` (from `shape`), which tie it to the board, on
    transparent layers `size` pixels, as thick as suits `zoom`: (the far three, to draw behind the surfaces; the
    near one, to draw in front)."""
    k = SUPERSAMPLE
    n = s['kept'].shape[0]
    out = []
    for ends in [[(0, 0), (0, n), (n, 0)], [(n, n)]]:
        big = Image.new('RGBA', (size[0] * k, size[1] * k))
        for a in ends:
            ImageDraw.Draw(big).line([(s['x'][a] * k, s['ground'][a] * k), (s['x'][a] * k, s['y'][a] * k)],
                                     fill=INK + (150,), width=max(1, round(0.7 * zoom * k)))
        out.append(big.resize(size, Image.LANCZOS))
    return out


def add_labels(image, labels, side, zoom, font, sky, headroom, texts, x):
    """`image` with labels: each (text, surface from `shape`, opacity) gets a dot on its surface a little in from
    the corner on `side`, a horizontal line from it out past that side, and the text at its end, in `font` sized
    for `zoom`. The image grows on that side (with the sky behind, if `sky`, allowing for the `headroom` above
    the frame) if the longest of `texts` would not fit beside the surfaces, whose points are at `x` across the
    screen, so that every frame of an animation has the same size, even with no label showing."""
    k = 2  # labels are drawn this much larger and shrunk, to smooth them
    face = ImageFont.truetype(str(font), round(LABEL_SIZE * zoom * k))
    gap, edge = 10 * zoom, 16 * zoom
    longest = max([face.getlength(text) / k for text in texts if text] + [0])
    if not longest:
        return image
    if side == 'right':
        end = x.max() + 40 * zoom
        grow_left, grow_right = 0, max(0, round(end + gap + longest + edge - image.width))
    else:
        end = x.min() - 40 * zoom
        grow_left, grow_right = max(0, round(edge + longest + gap - end)), 0
    if grow_left or grow_right:
        wider = background((image.width + grow_left + grow_right, image.height), zoom, sky, headroom)
        wider.alpha_composite(image, (grow_left, 0))
        image, end = wider, end + grow_left

    for text, s, opacity in labels:
        kept = s['kept']
        n = kept.shape[0]
        inset = n // 6
        target = (inset, n - inset) if side == 'right' else (n - inset, inset)
        free = np.argwhere(kept)
        i, j = free[np.argmin(np.abs(free - target).sum(1))]  # the nearest point over a free cell
        px, py = s['x'][i, j] + grow_left, s['y'][i, j]
        layer = Image.new('RGBA', (image.width * k, image.height * k))
        draw = ImageDraw.Draw(layer)
        ink, white = INK + (255,), (255, 255, 255, 255)
        draw.line([(px * k, py * k), (end * k, py * k)], fill=ink, width=round(1.5 * zoom * k))
        r = 5 * zoom * k
        draw.ellipse((px * k - r, py * k - r, px * k + r, py * k + r), fill=ink, outline=white,
                     width=round(1.5 * zoom * k))
        draw.text(((end + gap if side == 'right' else end - gap) * k, py * k), text, font=face, fill=ink,
                  anchor='lm' if side == 'right' else 'rm', stroke_width=round(3 * zoom * k), stroke_fill=white)
        image.alpha_composite(faded(layer.resize(image.size, Image.LANCZOS), opacity))
    return image


def margin(box, pad, size):
    """The bounding `box` grown by `pad` pixels on each side, but kept inside an image `size` pixels."""
    return max(box[0] - pad, 0), max(box[1] - pad, 0), min(box[2] + pad, size[0]), min(box[3] + pad, size[1])


# ---------------------------------------------------------------------------
# Mock value functions, for trying out figures
# ---------------------------------------------------------------------------

def mock_values(objects, task, gamma=0.9, noise=0.03, seed=0):
    """A plausible value function for the objects at `objects` (as for `value_surface`): the return, discounted
    by `gamma`, of walking the shortest path to the nearest object that satisfies `task` (a mask over
    `env.OBJECTS`) and picking it up (BoxMan-v1 rewards), plus Gaussian noise with standard deviation `noise`
    drawn with `seed`. (10, 10), with NaN for walls."""
    targets = [tuple(cell) for cell, wanted in zip(cells(objects), task) if wanted]
    best = np.full(bx.BOARD.shape, bx.RMIN / (1 - gamma))  # no target: step costs forever
    for target in targets:
        steps = distances(target) + 1  # walk there, then stay to pick up
        ret = bx.RMIN * (1 - gamma ** (steps - 1)) / (1 - gamma) + gamma ** (steps - 1) * bx.RMAX
        best = np.maximum(best, np.where(np.isfinite(steps), ret, -np.inf))
    best = best + noise * np.random.default_rng(seed).standard_normal(best.shape)
    return np.where(bx.BOARD, np.nan, best)


def distances(start):
    """Shortest number of moves from every cell to `start` (inf for walls)."""
    d = np.full(bx.BOARD.shape, np.inf)
    d[start] = 0
    queue = deque([start])
    while queue:
        r, c = queue.popleft()
        for dr, dc in bx.MOVES[:4]:
            nr, nc = r + dr, c + dc
            if not bx.BOARD[nr, nc] and d[nr, nc] == np.inf:
                d[nr, nc] = d[r, c] + 1
                queue.append((nr, nc))
    return d


if __name__ == '__main__':
    import jax

    parser = argparse.ArgumentParser(description='Plot mock value functions over the isometric board.')
    parser.add_argument('out', help='output image (e.g. value.png), or with --animate an .mp4 or .gif')
    parser.add_argument('--task', action='append', help='e.g. "blue & ~square" (names: purple, beige, blue, '
                        'square, circle, any); repeat for a stack, bottom first (default: "blue | purple")')
    parser.add_argument('--label', action='append', default=[],
                        help='text naming each surface, in the order of --task (default: none)')
    parser.add_argument('--animate', action='store_true', help='a video cycling through the surfaces')
    parser.add_argument('--seed', type=int, default=0, help='for the object positions and the noise')
    parser.add_argument('--no-decorations', action='store_true', help='no clouds or small islands')
    parser.add_argument('--no-sky', action='store_true', help='transparent background, cropped to the contents')
    parser.add_argument('--no-posts', action='store_true', help='no posts under the corners of the surface')
    parser.add_argument('--label-side', choices=['right', 'left'], default='right')
    parser.add_argument('--zoom', type=int, help='default 2 for images, 1 for videos')
    args = parser.parse_args()
    masks = {name: getattr(bx, name.upper()) for name in ['purple', 'beige', 'blue', 'square', 'circle', 'any']}
    tasks = [np.asarray(eval(t, {'__builtins__': {}}, masks), bool)  # a local command line, not a service
             for t in args.task or ['blue | purple']]
    objects = np.asarray(bx.reset(jax.random.key(args.seed), np.any(tasks, 0)).objects)
    layers = [(mock_values(objects, task, seed=args.seed + i), label)
              for i, (task, label) in enumerate(zip(tasks, args.label + [None] * len(tasks)))]
    style = dict(decorations=not args.no_decorations, sky=not args.no_sky, posts=not args.no_posts,
                 label_side=args.label_side)
    if args.animate:
        value_animation(layers, objects, args.out, zoom=args.zoom or 1, **style)
    else:
        value_stack(layers, objects, args.out, zoom=args.zoom or 2, **style)
