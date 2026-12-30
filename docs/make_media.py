"""Make the images and videos in docs/media, from episodes that follow shortest paths (no trained agent needed):

    uv run python docs/make_media.py

The ones in docs/media/training come from a trained agent instead: see docs/training.md.
"""
from pathlib import Path

import jax
import numpy as np
from PIL import Image

from boxman import env as bx, multi, plots, viz

OUT = Path(__file__).resolve().parent / 'media'
OBJECTS = bx.PAPER_OBJECTS
CELLS = plots.cells(OBJECTS)


def path(start, goal):
    """The actions of a shortest path between two cells."""
    distance, cell, actions = plots.distances(tuple(goal)), tuple(start), []
    while cell != tuple(goal):
        action = min(range(4), key=lambda a: distance[tuple(cell + bx.MOVES[a])])
        actions.append(action)
        cell = tuple(int(x) for x in cell + bx.MOVES[action])
    return actions


def stack(states):
    return jax.tree.map(lambda *x: np.stack(x), *states)


def fetch(name, task, player):
    """The episode of walking from `player` to the object `name` and picking it up."""
    states = [bx.reset(jax.random.key(0), task, objects=CELLS, player=player)]
    for action in path(player, OBJECTS[name]) + [bx.STAY]:
        states.append(bx.step(jax.random.key(0), states[-1], action)[0])
    return stack(states)


def fetch_several(names, spec, player):
    """The same for several objects in turn, in the game of `boxman.multi`."""
    states = [multi.reset(jax.random.key(0), spec, objects=CELLS, player=player)]
    for name in names:
        for action in path(player, OBJECTS[name]) + [bx.STAY, bx.STAY]:  # pick up, then clear the collected frame
            states.append(multi.step(jax.random.key(0), states[-1], action)[0])
            if states[-1].accepting[states[-1].q]:
                break
        player = OBJECTS[name]
    return stack(states)


def gif(images, path, duration):
    """Save RGB images as a GIF, with one palette that has room for the colours of the small things."""
    swatches = [(150, 160, 190, 200), (60, 160, 95, 200), (225, 225, 255, 260), (365, 145, 425, 190), (385, 5, 475, 60),
                (434, 14, 462, 42)]
    width, height = images[0].size
    sheet = Image.new('RGB', (width * 2 + 190, height + 400))
    for i, image in enumerate([images[0], images[-1]]):
        sheet.paste(image, (width * i, 0))
        for j, box in enumerate(swatches):
            if width == 480:
                sheet.paste(image.crop(box).resize((190, 200)), (190 * j, height + 200 * i))
    palette = sheet.quantize(256)
    images = [image.quantize(palette=palette, dither=Image.Dither.NONE) for image in images]
    images[0].save(path, save_all=True, append_images=images[1:], duration=duration, loop=0)


def video_gif(frames, path):
    """Save the frames of a video as a small GIF, at a quarter of the frame rate."""
    gif([frame.convert('RGB').resize((480, 360), Image.Resampling.LANCZOS) for frame in list(frames)[::4]], path, 67)


def observations(episode, sprites, size=336):
    """What the agent sees at each step, enlarged."""
    return [Image.fromarray(np.asarray(bx.observe(jax.tree.map(lambda x: x[t], episode), sprites)))
            .resize((size, size), Image.Resampling.NEAREST) for t in range(len(episode.player))]


def main():
    OUT.mkdir(exist_ok=True)
    good = fetch('circle_blue', bx.BLUE & ~bx.SQUARE, (4, 6))
    bad = fetch('square_purple', bx.BLUE & ~bx.SQUARE, (4, 3))

    # videos, as GIFs because GitHub does not play MP4s inside a page (and one MP4, with its sound)
    several = [fetch('square_blue', bx.BLUE, (3, 3)), fetch('circle_blue', bx.BLUE, (7, 5)),
               fetch('circle_blue', bx.BLUE, (2, 4))]
    in_turn = fetch_several(['circle_purple', 'circle_blue'], multi.sequence(bx.PURPLE, bx.BLUE), (8, 6))
    viz.write_video(good, OUT / 'episode.mp4')
    video_gif(viz.frames(good), OUT / 'episode.gif')
    video_gif(viz.frames(bad), OUT / 'wrong.gif')
    video_gif(viz.frames(in_turn), OUT / 'multi.gif')
    video_gif(viz.frames_together(several), OUT / 'together.gif')

    # what the agent sees
    both = Image.new('RGB', (2 * 336 + 24, 336), 'white')
    for i, sprites in enumerate(bx.SPRITES):
        both.paste(observations(good, sprites)[0], (i * 360, 0))
    both.save(OUT / 'observations.png')
    gif(observations(good, 'kenney'), OUT / 'agent_view.gif', 500)

    # stills
    viz.write_frame(good, 3, OUT / 'frame.png')
    viz.trajectory(good, OUT / 'trajectory.png', task=True, zoom=1)
    viz.trajectory(good, OUT / 'trajectory_plain.png', sky=False, decorations=False, ghosts=2, zoom=1)
    viz.trajectories(several, OUT / 'trajectories.png', ghosts=0, zoom=1)

    # value functions
    blue, purple, either = [plots.mock_values(OBJECTS, task) for task in (bx.BLUE, bx.PURPLE, bx.BLUE | bx.PURPLE)]
    layers = [(blue, 'Blue'), (purple, 'Purple'), (either, 'Blue OR purple')]
    plots.value_surface(blue, OBJECTS, OUT / 'surface.png', label='Blue', zoom=1)
    plots.value_surface(blue, OBJECTS, OUT / 'surface_plain.png', label='Blue', zoom=1, sky=False, decorations=False,
                        posts=False, label_side='left', cmap='viridis', opacity=0.8)
    plots.value_stack(layers, OBJECTS, OUT / 'stack.png', zoom=1)
    plots.value_animation(layers, OBJECTS, OUT / 'cycle.gif', fps=10)


if __name__ == '__main__':
    main()
