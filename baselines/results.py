"""Learning curves of several trained runs on one figure, for comparing the baselines: the success rate and the mean
episode return against environment steps, and the success rate against training time, averaged over seeds (the line)
with the range over seeds (the band). Seeds that trained together share one clock. It
also prints a Markdown table of the greedy evaluation that each run saved after training (eval.json).

    python -m baselines.results runs/results/dqn runs/results/ppo runs/results/pqn --out docs/results.png

Each argument is a run directory written by a training script: one seed, or with
--num-seeds N one `seed_i` directory per seed. The curves are logged during training, so they include exploration
(epsilon-greedy for DQN and PQN, sampling from the policy for PPO).
"""
import argparse
import json
from pathlib import Path

import numpy as np

from baselines import common

COLOURS = ['#2a7ab0', '#d1495b', '#3c9d5d', '#edae49', '#7b5ea7', '#00798c', '#8c564b', '#e377c2', '#7f7f7f', '#1b1b1b']
PANELS = [('success_rate', 'Success rate'), ('mean_return', 'Mean episode return')]


def load(run, label=None):
    """(label, settings, the history of each seed, the evaluation of each seed) of a run directory. The label is
    the algorithm unless given."""
    run = Path(run)
    seeds = [run] if (run / 'history.npz').exists() else sorted(run.glob('seed_*'))
    if not seeds:
        raise FileNotFoundError(f'{run} has no history.npz and no seed_* directories')
    config = json.loads((seeds[0] / 'config.json').read_text())
    label = label or config['ALG'].upper()
    histories = [dict(np.load(seed / 'history.npz')) for seed in seeds]
    evals = [json.loads((seed / 'eval.json').read_text()) for seed in seeds if (seed / 'eval.json').exists()]
    return label, config, histories, evals


def plot(runs, path, title=None):
    """Draw the learning curves of `runs` (from `load`) into `path`."""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    import matplotlib.ticker

    if len(runs) > len(COLOURS):
        raise ValueError(f'at most {len(COLOURS)} runs fit on one figure, not {len(runs)}')
    fig, axes = plt.subplots(1, 3, figsize=(14, 3.6), constrained_layout=True)
    times = []
    for (label, _, histories, _), colour in zip(runs, COLOURS):
        steps = histories[0]['timesteps']
        curves = {key: np.stack([np.interp(steps, h['timesteps'], h[key]) for h in histories]) for key, _ in PANELS}
        draw = [(ax, steps, key) for ax, (key, _) in zip(axes, PANELS)]
        if all('seconds' in h for h in histories):  # the mean time at which the seeds reached each step
            minutes = np.mean([np.interp(steps, h['timesteps'], h['seconds']) for h in histories], axis=0) / 60
            draw.append((axes[2], minutes, 'success_rate'))
            times.append(minutes[-1])
        for ax, x, key in draw:
            ax.plot(x, curves[key].mean(0), color=colour, lw=1.8,
                    label=f'{label} ({len(histories)} seed{"s" if len(histories) > 1 else ""})')
            if len(histories) > 1:
                ax.fill_between(x, curves[key].min(0), curves[key].max(0), color=colour, alpha=0.2, lw=0)
    for ax, (_, name) in zip(axes, PANELS + [('success_rate', 'Success rate against time')]):
        ax.set_title(name, fontsize=11)
        ax.grid(alpha=0.3)
        ax.spines[['top', 'right']].set_visible(False)
    for ax in axes[:2]:
        ax.xaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(steps_label))
        ax.set_xlabel('Environment steps')
    axes[2].set_xlabel('Training time (minutes, with compiling)')
    if times and max(times) > 10 * min(times):  # or the fast runs would be a line at the left edge
        axes[2].set_xscale('log')
        axes[2].xaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda x, _: f'{x:g}'))
    axes[0].set_ylim(0, 1.02)
    axes[2].set_ylim(0, 1.02)
    axes[0].legend(frameon=False, loc='lower right', fontsize=8)
    if title:
        fig.suptitle(title, fontsize=12)
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150)
    plt.close(fig)


def steps_label(x, _=None):
    """Axis labels such as 500k and 1.5M."""
    return f'{x / 1e6:g}M' if x >= 1e6 else f'{x / 1e3:g}k' if x else '0'


def table(runs):
    """A Markdown table of the greedy evaluations: mean (and range) over seeds."""
    lines = ['| Baseline | Seeds | Steps | Success rate | Mean return | Mean episode length | Training time |',
             '|---|---|---|---|---|---|---|']
    for label, config, histories, evals in runs:
        if not evals:
            continue
        cells = []
        for key, fmt in [('success_rate', '{:.1%}'), ('mean_return', '{:.2f}'), ('mean_length', '{:.1f}')]:
            values = np.array([e[key] for e in evals if e[key] is not None])  # no mean length if no episode ended
            if not len(values):
                cells.append('n/a')
                continue
            cells.append(fmt.format(values.mean()) + (f' ({fmt.format(values.min())} to {fmt.format(values.max())})'
                                                      if len(values) > 1 else ''))
        steps = evals[0].get('training_steps', config['TOTAL_TIMESTEPS'])
        lines.append(f'| {label} | {len(evals)} | {steps:,} | ' + ' | '.join(cells)
                     + f' | {training_time(config, evals)} |')
    return '\n'.join(lines)


def training_time(config, evals):
    """The training time in the table: of all the seeds, if they trained together, or else the mean of each."""
    seconds = [e['training_seconds'] for e in evals if 'training_seconds' in e]
    if not seconds:
        return ''
    if config.get('NUM_SEEDS', 1) > 1:
        return f"{common.duration(seconds[0])} for all {config['NUM_SEEDS']} together"
    return common.duration(np.mean(seconds)) + (' per seed' if len(seconds) > 1 else '')


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('runs', nargs='+', help='run directories, one per baseline')
    parser.add_argument('--out', default='docs/results.png', help='where to write the figure')
    parser.add_argument('--labels', nargs='+', help='a name for each run (default: its algorithm)')
    parser.add_argument('--title', help='a title over the figure (default: the task and environment)')
    args = parser.parse_args()

    labels = args.labels or [None] * len(args.runs)
    if len(labels) != len(args.runs):
        parser.error('give one label per run')
    runs = [load(run, label) for run, label in zip(args.runs, labels)]
    config = runs[0][1]
    title = args.title or f"Task {config['TASK']!r} on {config['ENV_NAME']}" + (
        f", slip probability {config['SLIP_PROB']}" if config['SLIP_PROB'] else '')
    plot(runs, args.out, title)
    print(f'Wrote {args.out}\n\nGreedy evaluation after training (1000 episodes per seed):\n\n{table(runs)}')


if __name__ == '__main__':
    main()
