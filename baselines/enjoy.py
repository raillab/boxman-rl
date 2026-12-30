"""Visualise a trained run: point it at a run directory (from `baselines.dqn`, `baselines.pqn` or
`baselines.ppo`) and it writes figures and videos.

    python -m baselines.enjoy runs/blue                          # everything, into runs/blue/enjoy
    python -m baselines.enjoy runs/blue --episodes 8 --no-videos  # just the stills and value plots, for 8 episodes

By default it writes:
    values.png, values_plain.png    the value function over the board, with and without the sky and decorations
    episode_N.mp4, trajectory_N.png  greedy episodes from different random starts, as videos and trajectory stills
    episodes.mp4, trajectories.png  all of them at once: the aliens walking together (silent unless --together-audio),
                                    and every path on one board
    episode_N.npz                   the recorded episodes, for `boxman.viz` and `boxman.plots`
    learning_curve.png              success rate and return during training
"""
import argparse
import json
from pathlib import Path

import flax
import jax
import jax.numpy as jnp
import numpy as np

from boxman import env as bx
from baselines import common, dqn, ppo, pqn


def load_run(run):
    """(settings, network weights) of a run directory written by `baselines.dqn`, `baselines.pqn` or
    `baselines.ppo`."""
    run = Path(run)
    config = json.loads((run / 'config.json').read_text())
    obs = jnp.zeros((1, *bx.OBS_SHAPE), jnp.uint8)
    if config['ALG'] == 'ppo':
        template = ppo.ActorCritic(len(bx.MOVES)).init(jax.random.key(0), obs)
    elif config['ALG'] == 'pqn':
        template = pqn.QNetwork(len(bx.MOVES), config['NORM_TYPE']).init(jax.random.key(0), obs, False)
    else:
        template = dqn.QNetwork(action_dim=len(bx.MOVES)).init(jax.random.key(0), obs)
    return config, flax.serialization.from_bytes(template, (run / 'params.msgpack').read_bytes())


def q_function(config, params):
    """Q-values for a batch of observations: the network's (DQN, PQN), or for PPO V(s) as a single value (the
    critic's)."""
    if config['ALG'] == 'ppo':
        return lambda obs: ppo.ActorCritic(len(bx.MOVES)).apply(params, obs)[1][..., None]
    if config['ALG'] == 'pqn':
        return lambda obs: pqn.QNetwork(len(bx.MOVES), config['NORM_TYPE']).apply(params, obs, train=False)
    return lambda obs: dqn.QNetwork(action_dim=len(bx.MOVES)).apply(params, obs)


def greedy_episodes(record, count, seed=0, max_steps=100):
    """`count` greedy episodes from `record(key, max_steps)`, each from a different start cell of the player where
    possible."""
    episodes, starts, key = [], set(), jax.random.key(seed)
    for _ in range(count * 20):
        if len(episodes) == count:
            break
        key, sub = jax.random.split(key)
        episode = record(sub, max_steps)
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
    parser.add_argument('run', help='a run directory written by baselines.dqn, baselines.pqn or baselines.ppo')
    parser.add_argument('--out', help='where to write (default: RUN/enjoy)')
    parser.add_argument('--episodes', type=int, default=4, help='how many greedy episodes to show')
    parser.add_argument('--seed', type=int, help='for the episodes\' random starts (default: a new one each time)')
    parser.add_argument('--max-steps', type=int, default=100, help='cut episodes that have not ended by then')
    parser.add_argument('--no-videos', action='store_true', help='skip the videos (the slowest part)')
    parser.add_argument('--no-audio', action='store_true', help='videos of single episodes without sound')
    parser.add_argument('--together-audio', action='store_true', help='sound for the video of all the episodes')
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

    from boxman import plots, viz  # the viz and plots extras

    run = Path(args.run)
    out = Path(args.out) if args.out else run / 'enjoy'
    out.mkdir(parents=True, exist_ok=True)
    config, params = load_run(run)
    task = viz.describe(common.parse_task(config['TASK']))
    results = json.loads((run / 'eval.json').read_text()) if (run / 'eval.json').exists() else {}
    print(f"{run}: {config['ALG'].upper()}, task {task!r}, {config['ENV_NAME']}, "
          f"trained for {results.get('training_steps', config['TOTAL_TIMESTEPS']):,} steps")

    seed = np.random.SeedSequence().entropy % 2**31 if args.seed is None else args.seed
    print(f'Episodes from --seed {seed}')
    env, env_params = common.make_env(config)
    q = q_function(config, params)
    if config['ALG'] == 'ppo':  # the policy's most likely action
        act = jax.jit(lambda obs: ppo.ActorCritic(len(bx.MOVES)).apply(params, obs)[0].logits.argmax(-1))
    else:
        act = jax.jit(lambda obs: q(obs).argmax(-1))
    episodes = greedy_episodes(lambda key, max_steps: common.record_episode(env, env_params, act, key, max_steps),
                               args.episodes, seed, args.max_steps)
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
    same_board = all((episode.objects[0] == episodes[0].objects[0]).all() for episode in episodes)
    if not same_board:
        print('  The objects are in different places in each episode, so there is no picture or video of them together')
    elif len(episodes) > 1:  # all of them together
        viz.trajectories(episodes, out / 'trajectories.png', decorations=not args.no_decorations, sky=not args.no_sky,
                         task=args.task_bar, ghosts=args.together_ghosts, zoom=args.zoom)
        if not args.no_videos:
            viz.write_video_together(episodes, out / 'episodes.mp4', audio=args.together_audio)

    if not args.no_values and episodes:
        objects = episodes[0].objects[0]
        values = common.cell_values(env, env_params, q, objects)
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
