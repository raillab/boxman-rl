# /// script
# requires-python = ">=3.11,<3.13"
# dependencies = ["boxman-rl[gym,plots]", "stable-baselines3", "torch"]
#
# [tool.uv.sources]
# boxman-rl = { path = "..", editable = true }
# torch = { index = "pytorch-cu126", marker = "sys_platform != 'darwin'" }
#
# [[tool.uv.index]]
# name = "pytorch-cu126"  # a CUDA 12 build, which runs on NVIDIA drivers from 525
# url = "https://download.pytorch.org/whl/cu126"
# explicit = true
# ///
"""Stable-Baselines3 DQN (PyTorch) on BoxMan, to compare with `baselines.dqn` (JAX): the same task and settings, the
same options, and the same files in the run directory (except the network's weights, so not for `baselines.enjoy`).

    uv run --script baselines/sb3_dqn.py --task blue --out runs/sb3_blue
    uv run --script baselines/sb3_dqn.py --task blue --num-seeds 3 --out runs/sb3_blue

It runs in its own environment, which uv builds from the list at the top of the file, so that PyTorch never touches
the project's environment.

SB3 steps the environments one call at a time through the Gymnasium interface and keeps its replay buffer in CPU
memory; its default image network (NatureCNN) is the same as `baselines.dqn`'s, and it also uses the Huber loss.
Differences: SB3 clips the gradient's norm, not each element of it as the original code does; it steps one environment
by default, not four; and it trains several seeds one after the other, not together.
"""
import time

import gymnasium
import jax
import numpy as np
import torch
from stable_baselines3 import DQN
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.env_util import make_vec_env

import boxman  # noqa: F401 (registers the environments)
import common  # the file next to this one (uv runs scripts with their own folder on the path)
from boxman import env as bx

CONFIG = {  # as in baselines/dqn.py (copied, as importing it would need flax and flashbax here)
    "ALG": "sb3_dqn",
    "NUM_ENVS": 1,  # stepped in turn; one is the usual for SB3's DQN
    "BUFFER_SIZE": 100_000,
    "BUFFER_BATCH_SIZE": 128,
    "TOTAL_TIMESTEPS": 2_000_000,
    "EPSILON_START": 1.0,
    "EPSILON_FINISH": 0.01,
    "EPSILON_ANNEAL_TIME": 1_000_000,
    "TARGET_UPDATE_INTERVAL": 1_000,
    "LR": 1e-4,
    "LEARNING_STARTS": 10_000,
    "TRAINING_INTERVAL": 4,  # environment steps per update
    "GAMMA": 0.99,
    "ENV_NAME": "BoxMan-v1",
    "TASK": "blue",  # over purple, beige, blue, square, circle and any, e.g. "blue & ~square"
    "SLIP_PROB": 0.0,  # a move goes in one of the other three directions instead; stay never slips
    "FIXED_OBJECTS": True,  # objects where the original training put them (the player at random)
    "SEED": 0,
    "NUM_SEEDS": 1,
    "LOG_EVERY": 20_000,
}


class Progress(BaseCallback):
    """Keeps the running totals that `baselines.dqn` does, for the learning curve (`metrics`, one entry every `every`
    steps), and prints the same progress lines."""

    def __init__(self, every):
        super().__init__()
        self.every, self.show, self.metrics = every, common.Progress(every), []
        self.totals = dict(timesteps=0, episodes=0, successes=0, returns=0.0, loss=0.0, updates=0)
        self.returns = None

    def _on_step(self):
        rewards, dones, totals = self.locals['rewards'], self.locals['dones'], self.totals
        if self.returns is None:
            self.returns = np.zeros(len(rewards))
        self.returns += rewards
        totals['episodes'] += int(dones.sum())
        totals['successes'] += int((dones & (rewards > 0)).sum())
        totals['returns'] += float(self.returns[dones].sum())
        self.returns[dones] = 0
        updates = self.model._n_updates  # count the loss of each update since the last step
        loss = self.model.logger.name_to_value.get('train/loss')
        if updates > totals['updates'] and loss is not None:
            totals['loss'] += float(loss) * (updates - totals['updates'])
            totals['updates'] = updates
        passed = self.num_timesteps // self.every > totals['timesteps'] // self.every
        totals['timesteps'] = self.num_timesteps
        if passed:
            self.metrics.append(dict(totals))
            self.show({**totals, 'epsilon': self.model.exploration_rate})
        return True

    def _on_training_end(self):
        self.metrics.append(dict(self.totals))  # so that the last entry has the number of steps trained for


def train(config, seed):
    """Train one seed: (the model, the metrics for the learning curve, the training time in seconds, the time
    at each progress line)."""
    n, every = config['NUM_ENVS'], config['TRAINING_INTERVAL']
    objects = bx.PAPER_OBJECTS if config['FIXED_OBJECTS'] else None
    envs = make_vec_env(lambda: gymnasium.make(config['ENV_NAME'], task=common.parse_task(config['TASK']),
                                               slip_prob=config['SLIP_PROB'], objects=objects), n_envs=n, seed=seed)
    progress = Progress(config['LOG_EVERY'])
    started = time.perf_counter()
    # One update per TRAINING_INTERVAL environment steps, however many environments are stepped together.
    model = DQN('CnnPolicy', envs, learning_rate=config['LR'], buffer_size=config['BUFFER_SIZE'],
                learning_starts=config['LEARNING_STARTS'], batch_size=config['BUFFER_BATCH_SIZE'],
                gamma=config['GAMMA'], train_freq=max(1, every // n), gradient_steps=max(1, n // every),
                target_update_interval=config['TARGET_UPDATE_INTERVAL'],
                exploration_initial_eps=config['EPSILON_START'], exploration_final_eps=config['EPSILON_FINISH'],
                exploration_fraction=config['EPSILON_ANNEAL_TIME'] / config['TOTAL_TIMESTEPS'],
                optimize_memory_usage=True, replay_buffer_kwargs=dict(handle_timeout_termination=False),
                seed=seed, verbose=0)
    print(f'Seed {seed}, on {model.device} (torch {torch.__version__})')
    model.learn(total_timesteps=config['TOTAL_TIMESTEPS'], callback=progress)
    seconds = time.perf_counter() - started
    metrics = {name: np.array([m[name] for m in progress.metrics]) for name in progress.totals}
    return model, metrics, seconds, progress.show.clock


def q_function(model):
    """The Q-values of a batch of observations, as a function that JAX code can call, for `common.save_run`."""

    def q(obs):
        with torch.no_grad():
            images = torch.as_tensor(np.array(obs), device=model.device).permute(0, 3, 1, 2)  # channels first
            return model.q_net(images).cpu().numpy()

    return lambda obs: jax.pure_callback(q, jax.ShapeDtypeStruct((obs.shape[0], len(bx.MOVES)), np.float32), obs)


def main():
    config, args = common.parse_config(CONFIG, __doc__)
    print(f'Training: {config}')
    env, env_params = common.make_env(config)
    seeds = config['NUM_SEEDS']
    for i in range(seeds):
        one = {**config, 'SEED': config['SEED'] + i, 'NUM_SEEDS': 1}  # each seed is a run of its own
        model, metrics, seconds, clock = train(one, one['SEED'])
        print(f'Training took {common.duration(seconds)}')
        q = q_function(model)
        common.save_run(f'{args.out}/seed_{i}' if seeds > 1 else args.out, one, None, metrics, env, env_params,
                        lambda obs, q=q: q(obs).argmax(-1), q, figures=not args.no_figures, seconds=seconds, clock=clock)


if __name__ == '__main__':
    main()
