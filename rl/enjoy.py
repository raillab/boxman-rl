"""Visualise a trained run: point it at a run directory (from `rl.dqn`) and it writes figures and videos.

    python -m rl.enjoy runs/blue                          # everything, into runs/blue/enjoy
    python -m rl.enjoy runs/blue --episodes 8 --no-videos  # just the stills and value plots, for 8 episodes

By default it writes:
    values.png, values_plain.png    the value function over the board, with and without the sky and decorations
    episode_N.mp4, trajectory_N.png  greedy episodes from different random starts, as videos and trajectory stills
    episodes.mp4, trajectories.png  all of them at once: the aliens walking together (silent), and every path on one board
    episode_N.npz                   the recorded episodes, for `gym_boxman.viz` and `gym_boxman.plots`
    learning_curve.png              success rate and return during training
"""
import argparse
import json
from pathlib import Path

import flax
import jax
import jax.numpy as jnp
import numpy as np

from gym_boxman import env as bx
from rl import dqn


def load_run(run):
    """(settings, network weights) of a run directory written by `rl.dqn`."""
    run = Path(run)
    cfg = dqn.Config(**json.loads((run / 'config.json').read_text()))
    template = dqn.QNetwork(action_dim=bx.MOVES.shape[0]).init(jax.random.key(0), jnp.zeros((1, *bx.OBS_SHAPE), jnp.uint8))
    return cfg, flax.serialization.from_bytes(template, (run / 'params.msgpack').read_bytes())


def greedy_episodes(cfg, params, count, seed=0, max_steps=100):
    """`count` greedy episodes, each from a different start cell of the player where possible."""
    episodes, starts, key = [], set(), jax.random.key(seed)
    for _ in range(count * 20):
        if len(episodes) == count:
            break
        key, sub = jax.random.split(key)
        episode = dqn.record_episode(cfg, params, sub, max_steps)
        start = tuple(episode.player[0]), tuple(map(tuple, episode.objects[0]))
        if start not in starts:
            starts.add(start)
            episodes.append(episode)
    return episodes


def learning_curve(run, path):
    """Plot the success rate and mean return logged during training (`history.npz`)."""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    history = np.load(Path(run) / 'history.npz')
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.5), constrained_layout=True)
    for ax, key, label in [(axes[0], 'success_rate', 'Success rate (with exploration)'),
                           (axes[1], 'mean_return', 'Mean episode return (with exploration)')]:
        ax.plot(history['timesteps'], history[key], color='#2a7ab0')
        ax.set_xlabel('Environment steps')
        ax.set_title(label, fontsize=10)
        ax.grid(alpha=0.3)
        ax.spines[['top', 'right']].set_visible(False)
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('run', help='a run directory written by rl.dqn')
    parser.add_argument('--out', help='where to write (default: RUN/enjoy)')
    parser.add_argument('--episodes', type=int, default=4, help='how many greedy episodes to show')
    parser.add_argument('--seed', type=int, default=0, help='for the episodes\' random starts')
    parser.add_argument('--max-steps', type=int, default=100, help='cut episodes that have not ended by then')
    parser.add_argument('--no-videos', action='store_true', help='skip the videos (the slowest part)')
    parser.add_argument('--no-audio', action='store_true', help='videos without sound')
    parser.add_argument('--no-values', action='store_true', help='skip the value function plots')
    parser.add_argument('--label', help='text naming the value surface (default: worked out from the task)')
    parser.add_argument('--no-sky', action='store_true', help='trajectory stills on a transparent background')
    parser.add_argument('--no-decorations', action='store_true', help='trajectory stills without clouds or islands')
    parser.add_argument('--task-bar', action='store_true', help='show the task at the top of the trajectory stills')
    parser.add_argument('--ghosts', type=int, default=1, help='a ghost of the alien every N cells in the stills')
    parser.add_argument('--together-ghosts', type=int, default=1,
                        help='ghosts every N cells in the still of all the episodes (0: only the final aliens)')
    parser.add_argument('--zoom', type=int, default=2, help='resolution of the stills and value plots')
    args = parser.parse_args()

    from gym_boxman import plots, viz  # the viz and plots extras

    run = Path(args.run)
    out = Path(args.out) if args.out else run / 'enjoy'
    out.mkdir(parents=True, exist_ok=True)
    cfg, params = load_run(run)
    task = viz.describe(dqn.parse_task(cfg.task))
    print(f'{run}: task {task!r}, {cfg.version}, trained for {cfg.total_steps:,} steps')

    episodes = greedy_episodes(cfg, params, args.episodes, args.seed, args.max_steps)
    for i, episode in enumerate(episodes):
        ended = bool(episode.collected[-1] >= 0)
        good = ended and bool(episode.task[0][episode.collected[-1]])
        print(f'  episode {i}: {len(episode.player) - 1} steps, '
              + (('picked up the ' + ' '.join(bx.OBJECTS[episode.collected[-1]].split('_')[::-1])
                  + (' (right)' if good else ' (wrong)')) if ended else 'did not finish'))
        bx.save_episode(out / f'episode_{i}.npz', episode)
        viz.trajectory(episode, out / f'trajectory_{i}.png', decorations=not args.no_decorations, sky=not args.no_sky,
                       task=args.task_bar, ghosts=args.ghosts, zoom=args.zoom)
        if not args.no_videos:
            viz.write_video(episode, out / f'episode_{i}.mp4', audio=not args.no_audio)
    if len(episodes) > 1:  # all of them together
        viz.trajectories(episodes, out / 'trajectories.png', decorations=not args.no_decorations, sky=not args.no_sky,
                         task=args.task_bar, ghosts=args.together_ghosts, zoom=args.zoom)
        if not args.no_videos:
            viz.write_video_together(episodes, out / 'episodes.mp4')  # silent

    if not args.no_values and episodes:
        objects = episodes[0].objects[0]
        values = dqn.cell_values(cfg, params, objects)
        np.savez(out / 'values.npz', values=values, objects=objects)
        label = args.label or task[0].upper() + task[1:]  # e.g. 'Blue', 'Blue AND NOT square'
        plots.value_surface(values, objects, out / 'values.png', label=label, zoom=args.zoom)
        plots.value_surface(values, objects, out / 'values_plain.png', label=label, zoom=args.zoom,
                            sky=False, decorations=False)

    if (run / 'history.npz').exists():
        learning_curve(run, out / 'learning_curve.png')
    print(f'Written to {out}')


if __name__ == '__main__':
    main()
