# Videos and figures

[README](../README.md) · [The environment](environment.md) · **Videos and figures** · [Training agents](training.md)

| To make | Use | Needs |
| --- | --- | --- |
| [a video](#videos) | `viz.write_video` | `boxman-rl[viz]` |
| [several episodes in one video](#several-episodes-at-once) | `viz.write_video_together` | `boxman-rl[viz]` |
| [a single frame](#a-single-frame) | `viz.write_frame` | `boxman-rl[viz]` |
| [a whole path in one image](#trajectories) | `viz.trajectory`, `viz.trajectories` | `boxman-rl[viz]` |
| [value functions over the board](#value-functions) | `plots.value_surface`, `plots.value_stack`, `plots.value_animation` | `boxman-rl[plots]` |

The code that made every picture on this page is in [`make_media.py`](make_media.py).

## Recording an episode

The visualiser never runs during training. It works from recorded episodes: the states of an episode, from the reset to the end, stacked into one.

```python
import jax
import numpy as np
from boxman import env as bx

_, objects = bx.start_positions({"player": (4, 6), **bx.PAPER_OBJECTS})
state = bx.reset(jax.random.key(0), bx.BLUE & ~bx.SQUARE, objects=objects, player=(4, 6))
states = [state]
for action in [0, 0, 0, 1, 1, 4]:
    state, reward, terminated = bx.step(jax.random.key(0), state, action)
    states.append(state)
    if terminated:
        break
episode = jax.tree.map(lambda *x: np.stack(x), *states)

bx.save_episode("episode.npz", episode)
episode = bx.load_episode("episode.npz")
```

The other interfaces work the same way. What changes is where the state is:

- **Gymnasium:** collect `env.unwrapped.state` after `reset` and after each `step`, as in the README's [quick start](../README.md#quick-start).
- **gymnax:** collect `state.boxman`, and step with `env.step_env`. `env.step` would replace the final state with the start of the next episode.
- **`jax.lax.scan`:** the stacked states it returns are already in the right form. Put the reset state in front, and cut them off after the first step that terminated. `record_episode` in [`baselines/common.py`](../baselines/common.py) does this.
- **`boxman.multi`:** exactly as above, with `multi.reset` and `multi.step`.

## Videos

| Right | Wrong |
| --- | --- |
| ![The agent fetches the blue circle](media/episode.gif) | ![The agent picks up a purple square](media/wrong.gif) |

```python
from boxman import env as bx, viz

episode = bx.load_episode("episode.npz")
viz.write_video(episode, "episode.mp4")
viz.write_video(episode, "quick.mp4", label="the blue coin", frames_per_step=8, audio=False)
```

The task is at the top, and the object picked up flies to the inventory in the corner, with a tick or a cross. The GIFs here are reduced copies. The real thing is a 960×720 MP4 at 60 frames per second, with footsteps, a pop and a jingle: [see an example](media/episode.mp4).

| Argument | Default | Meaning |
| --- | --- | --- |
| `label` | from the task | the text in the task bar |
| `fps` | `60` | frames per second |
| `frames_per_step` | `18` | frames per move; fewer is faster |
| `audio` | `True` | include the sounds |

From the command line:

```bash
python -m boxman.viz episode.npz episode.mp4
python -m boxman.viz episode.npz quick.mp4 --frames-per-step 8 --no-audio --label "the blue coin"
```

### Several episodes at once

![Three agents on one board](media/together.gif)

```python
import jax
import numpy as np
from boxman import env as bx, viz

_, objects = bx.start_positions({"player": (1, 1), **bx.PAPER_OBJECTS})

def play(player, actions):
    states = [bx.reset(jax.random.key(0), bx.BLUE, objects=objects, player=player)]
    for action in actions:
        states.append(bx.step(jax.random.key(0), states[-1], action)[0])
    return jax.tree.map(lambda *x: np.stack(x), *states)

episodes = [play((2, 4), [0, 1, 1, 1, 1, 4]), play((7, 2), [3, 2, 4])]
viz.write_video_together(episodes, "together.mp4")
viz.trajectories(episodes, "paths.png")
```

The episodes must have their objects in the same places. The arguments are those of `write_video`, except that it is silent unless you pass `audio=True`. The objects stay on the board and there is no inventory, as several agents may pick up the same one.

### GIFs and other formats

`viz.frames(episode)` yields every frame of the video as a Pillow image, and `viz.frames_together(episodes)` does the same for several episodes. This makes a small GIF, at a quarter of the frame rate:

```python
from boxman import env as bx, viz

frames = [frame.convert("RGB").resize((480, 360)) for frame in viz.frames(bx.load_episode("episode.npz"))][::4]
frames[0].save("episode.gif", save_all=True, append_images=frames[1:], duration=67, loop=0)
```

### What the agent sees

![The observations during an episode](media/agent_view.gif)

The observations can be drawn from a recorded episode too:

```python
import jax
import numpy as np
from PIL import Image
from boxman import env as bx

episode = bx.load_episode("episode.npz")
images = [Image.fromarray(np.asarray(image)).resize((336, 336), Image.Resampling.NEAREST)
          for image in jax.vmap(bx.observe)(episode)]
images[0].save("agent_view.gif", save_all=True, append_images=images[1:], duration=500, loop=0)
```

## A single frame

![The board after three steps](media/frame.png)

```python
from boxman import env as bx, viz

viz.write_frame(bx.load_episode("episode.npz"), 3, "frame.png")  # after step 3; 0 is the start
```

```bash
python -m boxman.viz episode.npz frame.png --frame 3
```

## Trajectories

A whole episode in one image, with a faded copy of the agent on the cells it visited:

| `task=True` | `sky=False, decorations=False, ghosts=2` |
| --- | --- |
| ![A trajectory with the sky and the task bar](media/trajectory.png) | ![A trajectory on a transparent background](media/trajectory_plain.png) |

```python
from boxman import env as bx, viz

episode = bx.load_episode("episode.npz")
viz.trajectory(episode, "path.png", task=True)
viz.trajectory(episode, "path_plain.png", sky=False, decorations=False, ghosts=2)  # good for papers
```

| Argument | Default | Meaning |
| --- | --- | --- |
| `sky` | `True` | draw the sky; without it the background is transparent and the image is cropped to its contents |
| `decorations` | `True` | draw the clouds and the small islands |
| `task` | `False` | show the task bar |
| `label` | from the task | the text in the task bar |
| `ghosts` | `1` | a faded copy of the agent every so many cells; 0 for only the last |
| `zoom` | `2` | the resolution; 2 gives 1920×1440 before cropping |

From the command line (which always uses the default `zoom`):

```bash
python -m boxman.viz episode.npz path.png --trajectory --task
python -m boxman.viz episode.npz path_plain.png --trajectory --no-sky --no-decorations --ghosts 2
python -m boxman.viz --help
```

`viz.trajectories(episodes, "paths.png")` draws several episodes on one board, each path in its own colour, with the same arguments. Here with `ghosts=0`:

![Three paths on one board](media/trajectories.png)

Both functions also return the image, so you can leave out the path and use it directly, for example in a notebook.

## Value functions

`boxman.plots` draws value functions as surfaces floating over the board. A value function here is a (10, 10) array with one value per cell: the value with the agent on that cell. Walls are ignored.

The examples use `plots.mock_values`, which makes up a plausible value function for a task, so you can try them without a trained agent.

### One surface

| Default | `sky=False, decorations=False, posts=False, label_side="left", cmap="viridis", opacity=0.8` |
| --- | --- |
| ![A value surface](media/surface.png) | ![A plain value surface in other colours](media/surface_plain.png) |

```python
from boxman import env as bx, plots

objects = bx.PAPER_OBJECTS
blue = plots.mock_values(objects, bx.BLUE)
plots.value_surface(blue, objects, "surface.png", label="Blue")
plots.value_surface(blue, objects, "surface_plain.png", label="Blue", sky=False, decorations=False, posts=False,
                    label_side="left", cmap="viridis", opacity=0.8)
```

### A stack

Several surfaces from the bottom up, on one scale:

![Three value functions stacked](media/stack.png)

```python
from boxman import env as bx, plots

objects = bx.PAPER_OBJECTS
layers = [(plots.mock_values(objects, bx.BLUE), "Blue"),
          (plots.mock_values(objects, bx.PURPLE), "Purple"),
          (plots.mock_values(objects, bx.BLUE | bx.PURPLE), "Blue OR purple")]
plots.value_stack(layers, objects, "stack.png")
```

### An animation

One surface at a time, morphing into the next, in a loop:

![Value functions morphing into each other](media/cycle.gif)

```python
from boxman import env as bx, plots

objects = bx.PAPER_OBJECTS
layers = [(plots.mock_values(objects, bx.BLUE), "Blue"), (plots.mock_values(objects, bx.PURPLE), "Purple")]
plots.value_animation(layers, objects, "cycle.gif", hold=1.5, morph=1.0, fps=10)  # or .mp4
```

### Options

| Argument | Default | Meaning |
| --- | --- | --- |
| `sky`, `decorations` | `True` | as for trajectories (without the sky, an animation has a white background) |
| `posts` | `True` | thin posts from the board up to the corners of the surface |
| `opacity` | `0.6` | how solid the surfaces are |
| `cmap` | `"RdYlBu_r"` | a matplotlib colour map, from the lowest value to the highest |
| `limits` | the data's range | `(low, high)`; set it to share a scale between figures |
| `label_side` | `"right"` | the side the labels go on, or `"left"` |
| `font` | Kenney Future | a TrueType font file for the labels |
| `zoom` | `2` (animations `1`) | the resolution |
| `hold` | `1.5` | animations: seconds on each surface |
| `morph` | `1.0` | animations: seconds between surfaces |
| `fps` | 30 (MP4), 20 (GIF) | animations: frames per second |

The command line draws mock value functions, to try out the look:

```bash
python -m boxman.plots value.png --task "blue | purple" --label "Blue OR purple"
python -m boxman.plots stack.png --task blue --task purple --label Blue --label Purple
python -m boxman.plots cycle.gif --animate --task blue --task purple --no-decorations
python -m boxman.plots --help
```

### From your own agent

Evaluate your network with the agent on every free cell, and take the largest Q-value:

```python
import jax
import numpy as np
from boxman import env as bx, plots

def q_function(obs):  # stands in for your network: a batch of images to a batch of Q-values
    return obs.reshape(len(obs), -1)[:, 3000:3005] / 255.0

_, objects = bx.start_positions({"player": (4, 6), **bx.PAPER_OBJECTS})
state = bx.reset(jax.random.key(0), bx.BLUE, objects=objects)
obs = jax.vmap(bx.observe)(bx.all_player_positions(state))  # one image per free cell

values = np.full((10, 10), np.nan)
values[bx.FREE_CELLS[:, 0], bx.FREE_CELLS[:, 1]] = q_function(obs).max(axis=1)
plots.value_surface(values, objects, "value.png", label="Blue")
```

The scripts in [Training agents](training.md) do this for you.
