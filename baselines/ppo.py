"""
PPO for BoxMan: PureJaxRL's ppo.py (https://github.com/luchris429/purejaxrl, Apache 2.0), kept as close to it as
possible, with the network and settings of CleanRL's ppo_atari.py for the 84x84 images: a shared Nature CNN with
an actor head (the logits of the policy) and a critic head (the value).

Changes from PureJaxRL's file: BoxMan (with the gymnax interface) instead of CartPole, and its `done` (an episode
ends at `terminated | truncated`); the CNN; a small `Categorical` in place of distrax's (the three methods
used); progress lines and running totals for them instead of the DEBUG printout; the command line of `baselines/dqn.py`.

    python -m baselines.ppo --task blue --out runs/ppo_blue
    python -m baselines.ppo --task blue --num-seeds 4 --out runs/ppo_blue

The run directory gets what `baselines.dqn` writes (the value map is the critic's); see `baselines/enjoy.py`.
"""
import time
import jax
import jax.numpy as jnp
import flax.linen as nn
import numpy as np
import optax
from flax.linen.initializers import constant, orthogonal
from typing import Sequence, NamedTuple
from flax.training.train_state import TrainState

from boxman.gymnax_env import LogWrapper
from baselines import common


class Categorical:
    """The parts of `distrax.Categorical` that PPO uses."""

    def __init__(self, logits):
        self.logits = logits

    def sample(self, seed):
        return jax.random.categorical(seed, self.logits)

    def log_prob(self, value):
        log_probs = jax.nn.log_softmax(self.logits)
        return jnp.take_along_axis(log_probs, value[..., None], axis=-1)[..., 0]

    def entropy(self):
        log_probs = jax.nn.log_softmax(self.logits)
        return -(jnp.exp(log_probs) * log_probs).sum(axis=-1)


class ActorCritic(nn.Module):
    """CleanRL's Atari agent: the Nature CNN shared by an actor and a critic head."""
    action_dim: Sequence[int]

    @nn.compact
    def __call__(self, x):
        x = x / 255.0
        x = nn.Conv(32, (8, 8), (4, 4), padding="VALID", kernel_init=orthogonal(np.sqrt(2)),
                    bias_init=constant(0.0))(x)
        x = nn.relu(x)
        x = nn.Conv(64, (4, 4), (2, 2), padding="VALID", kernel_init=orthogonal(np.sqrt(2)),
                    bias_init=constant(0.0))(x)
        x = nn.relu(x)
        x = nn.Conv(64, (3, 3), (1, 1), padding="VALID", kernel_init=orthogonal(np.sqrt(2)),
                    bias_init=constant(0.0))(x)
        x = nn.relu(x)
        x = x.reshape((*x.shape[:-3], -1))
        x = nn.Dense(512, kernel_init=orthogonal(np.sqrt(2)), bias_init=constant(0.0))(x)
        x = nn.relu(x)
        actor_mean = nn.Dense(
            self.action_dim, kernel_init=orthogonal(0.01), bias_init=constant(0.0)
        )(x)
        pi = Categorical(logits=actor_mean)

        critic = nn.Dense(1, kernel_init=orthogonal(1.0), bias_init=constant(0.0))(x)

        return pi, jnp.squeeze(critic, axis=-1)


class Transition(NamedTuple):
    done: jnp.ndarray
    action: jnp.ndarray
    value: jnp.ndarray
    reward: jnp.ndarray
    log_prob: jnp.ndarray
    obs: jnp.ndarray
    info: jnp.ndarray


class CustomTrainState(TrainState):
    timesteps: int = 0
    n_updates: int = 0
    totals: dict = None  # running totals for the progress lines: episodes, successes, returns, loss


def make_train(config):
    config["NUM_UPDATES"] = (
        config["TOTAL_TIMESTEPS"] // config["NUM_STEPS"] // config["NUM_ENVS"]
    )
    assert config["NUM_UPDATES"] > 0, "TOTAL_TIMESTEPS must be at least NUM_STEPS * NUM_ENVS"
    config["MINIBATCH_SIZE"] = (
        config["NUM_ENVS"] * config["NUM_STEPS"] // config["NUM_MINIBATCHES"]
    )
    env, env_params = common.make_env(config)
    env = LogWrapper(env)

    def linear_schedule(count):
        frac = (
            1.0
            - (count // (config["NUM_MINIBATCHES"] * config["UPDATE_EPOCHS"]))
            / config["NUM_UPDATES"]
        )
        return config["LR"] * frac

    def train(rng):
        # INIT NETWORK
        network = ActorCritic(env.action_space(env_params).n)
        rng, _rng = jax.random.split(rng)
        init_x = jnp.zeros(env.observation_space(env_params).shape)
        network_params = network.init(_rng, init_x)
        if config["ANNEAL_LR"]:
            tx = optax.chain(
                optax.clip_by_global_norm(config["MAX_GRAD_NORM"]),
                optax.adam(learning_rate=linear_schedule, eps=1e-5),
            )
        else:
            tx = optax.chain(
                optax.clip_by_global_norm(config["MAX_GRAD_NORM"]),
                optax.adam(config["LR"], eps=1e-5),
            )
        train_state = CustomTrainState.create(
            apply_fn=network.apply,
            params=network_params,
            tx=tx,
            totals={name: jnp.float32(0) for name in ["episodes", "successes", "returns", "loss"]},
        )

        # INIT ENV
        rng, _rng = jax.random.split(rng)
        reset_rng = jax.random.split(_rng, config["NUM_ENVS"])
        obsv, env_state = jax.vmap(env.reset, in_axes=(0, None))(reset_rng, env_params)

        # TRAIN LOOP
        def _update_step(runner_state, unused):
            # COLLECT TRAJECTORIES
            def _env_step(runner_state, unused):
                train_state, env_state, last_obs, rng = runner_state

                # SELECT ACTION
                rng, _rng = jax.random.split(rng)
                pi, value = network.apply(train_state.params, last_obs)
                action = pi.sample(seed=_rng)
                log_prob = pi.log_prob(action)

                # STEP ENV
                rng, _rng = jax.random.split(rng)
                rng_step = jax.random.split(_rng, config["NUM_ENVS"])
                obsv, env_state, reward, done, info = jax.vmap(
                    env.step, in_axes=(0, 0, 0, None)
                )(rng_step, env_state, action, env_params)
                transition = Transition(
                    done, action, value, reward, log_prob, last_obs, info
                )
                runner_state = (train_state, env_state, obsv, rng)
                return runner_state, transition

            runner_state, traj_batch = jax.lax.scan(
                _env_step, runner_state, None, config["NUM_STEPS"]
            )

            # CALCULATE ADVANTAGE
            train_state, env_state, last_obs, rng = runner_state
            _, last_val = network.apply(train_state.params, last_obs)

            def _calculate_gae(traj_batch, last_val):
                def _get_advantages(gae_and_next_value, transition):
                    gae, next_value = gae_and_next_value
                    done, value, reward = (
                        transition.done,
                        transition.value,
                        transition.reward,
                    )
                    delta = reward + config["GAMMA"] * next_value * (1 - done) - value
                    gae = (
                        delta
                        + config["GAMMA"] * config["GAE_LAMBDA"] * (1 - done) * gae
                    )
                    return (gae, value), gae

                _, advantages = jax.lax.scan(
                    _get_advantages,
                    (jnp.zeros_like(last_val), last_val),
                    traj_batch,
                    reverse=True,
                    unroll=16,
                )
                return advantages, advantages + traj_batch.value

            advantages, targets = _calculate_gae(traj_batch, last_val)

            # UPDATE NETWORK
            def _update_epoch(update_state, unused):
                def _update_minbatch(train_state, batch_info):
                    traj_batch, advantages, targets = batch_info

                    def _loss_fn(params, traj_batch, gae, targets):
                        # RERUN NETWORK
                        pi, value = network.apply(params, traj_batch.obs)
                        log_prob = pi.log_prob(traj_batch.action)

                        # CALCULATE VALUE LOSS
                        value_pred_clipped = traj_batch.value + (
                            value - traj_batch.value
                        ).clip(-config["CLIP_EPS"], config["CLIP_EPS"])
                        value_losses = jnp.square(value - targets)
                        value_losses_clipped = jnp.square(value_pred_clipped - targets)
                        value_loss = (
                            0.5 * jnp.maximum(value_losses, value_losses_clipped).mean()
                        )

                        # CALCULATE ACTOR LOSS
                        ratio = jnp.exp(log_prob - traj_batch.log_prob)
                        gae = (gae - gae.mean()) / (gae.std() + 1e-8)
                        loss_actor1 = ratio * gae
                        loss_actor2 = (
                            jnp.clip(
                                ratio,
                                1.0 - config["CLIP_EPS"],
                                1.0 + config["CLIP_EPS"],
                            )
                            * gae
                        )
                        loss_actor = -jnp.minimum(loss_actor1, loss_actor2)
                        loss_actor = loss_actor.mean()
                        entropy = pi.entropy().mean()

                        total_loss = (
                            loss_actor
                            + config["VF_COEF"] * value_loss
                            - config["ENT_COEF"] * entropy
                        )
                        return total_loss, (value_loss, loss_actor, entropy)

                    grad_fn = jax.value_and_grad(_loss_fn, has_aux=True)
                    total_loss, grads = grad_fn(
                        train_state.params, traj_batch, advantages, targets
                    )
                    train_state = train_state.apply_gradients(grads=grads)
                    return train_state, total_loss

                train_state, traj_batch, advantages, targets, rng = update_state
                rng, _rng = jax.random.split(rng)
                # Batching and Shuffling
                batch_size = config["MINIBATCH_SIZE"] * config["NUM_MINIBATCHES"]
                assert (
                    batch_size == config["NUM_STEPS"] * config["NUM_ENVS"]
                ), "batch size must be equal to number of steps * number of envs"
                permutation = jax.random.permutation(_rng, batch_size)
                batch = (traj_batch, advantages, targets)
                batch = jax.tree_util.tree_map(
                    lambda x: x.reshape((batch_size,) + x.shape[2:]), batch
                )
                shuffled_batch = jax.tree_util.tree_map(
                    lambda x: jnp.take(x, permutation, axis=0), batch
                )
                # Mini-batch Updates
                minibatches = jax.tree_util.tree_map(
                    lambda x: jnp.reshape(
                        x, [config["NUM_MINIBATCHES"], -1] + list(x.shape[1:])
                    ),
                    shuffled_batch,
                )
                train_state, total_loss = jax.lax.scan(
                    _update_minbatch, train_state, minibatches
                )
                update_state = (train_state, traj_batch, advantages, targets, rng)
                return update_state, total_loss
            # Updating Training State and Metrics:
            update_state = (train_state, traj_batch, advantages, targets, rng)
            update_state, loss_info = jax.lax.scan(
                _update_epoch, update_state, None, config["UPDATE_EPOCHS"]
            )
            train_state = update_state[0]
            rng = update_state[-1]

            steps = config["NUM_STEPS"] * config["NUM_ENVS"]
            info = traj_batch.info
            ended = info["returned_episode"]
            totals = train_state.totals
            train_state = train_state.replace(
                timesteps=train_state.timesteps + steps,
                n_updates=train_state.n_updates + 1,
                totals={
                    "episodes": totals["episodes"] + ended.sum(),
                    "successes": totals["successes"] + (ended & (traj_batch.reward > 0)).sum(),
                    "returns": totals["returns"] + jnp.where(ended, info["returned_episode_returns"], 0).sum(),
                    "loss": totals["loss"] + loss_info[0].mean(),
                },
            )
            metric = {
                "timesteps": train_state.timesteps,
                "updates": train_state.n_updates,
                "value_loss": loss_info[1][0].mean(),
                "actor_loss": loss_info[1][1].mean(),
                "entropy": loss_info[1][2].mean(),
                **train_state.totals,
            }

            # print a progress line each time the steps pass a multiple of LOG_EVERY
            if "PROGRESS" in config:
                jax.lax.cond(
                    train_state.timesteps // config["LOG_EVERY"]
                    > (train_state.timesteps - steps) // config["LOG_EVERY"],
                    lambda: jax.debug.callback(config["PROGRESS"], metric),
                    lambda: None,
                )

            runner_state = (train_state, env_state, last_obs, rng)
            return runner_state, metric

        rng, _rng = jax.random.split(rng)
        runner_state = (train_state, env_state, obsv, _rng)
        runner_state, metric = jax.lax.scan(
            _update_step, runner_state, None, config["NUM_UPDATES"]
        )
        return {"runner_state": runner_state, "metrics": metric}

    return train


CONFIG = {  # PureJaxRL's settings with CleanRL's for Atari (ppo_atari.py), for 2M steps like baselines/dqn.py
    "ALG": "ppo",
    "LR": 2.5e-4,
    "NUM_ENVS": 8,
    "NUM_STEPS": 128,  # steps per environment in each update
    "TOTAL_TIMESTEPS": 2_000_000,
    "UPDATE_EPOCHS": 4,
    "NUM_MINIBATCHES": 4,
    "GAMMA": 0.99,
    "GAE_LAMBDA": 0.95,
    "CLIP_EPS": 0.1,
    "ENT_COEF": 0.01,
    "VF_COEF": 0.5,
    "MAX_GRAD_NORM": 0.5,
    "ANNEAL_LR": True,
    "ENV_NAME": "BoxMan-v1",
    "TASK": "blue",  # over purple, beige, blue, square, circle and any, e.g. "blue & ~square"
    "SLIP_PROB": 0.0,  # a move goes in one of the other three directions instead; stay never slips
    "FIXED_OBJECTS": True,  # objects where the original training put them (the player at random)
    "SEED": 0,
    "NUM_SEEDS": 1,
    "LOG_EVERY": 20_000,
}


def main():
    config, args = common.parse_config(CONFIG, __doc__)
    config["PROGRESS"] = common.Progress(config["LOG_EVERY"], config["NUM_SEEDS"])
    print(f'Training on {jax.devices()[0].platform}: {config}')

    started = time.perf_counter()
    rng = jax.random.PRNGKey(config["SEED"])
    rngs = jax.random.split(rng, config["NUM_SEEDS"])
    train_vjit = jax.jit(jax.vmap(make_train(config)))
    outs = jax.block_until_ready(train_vjit(rngs))
    seconds = time.perf_counter() - started
    print(f'Training took {common.duration(seconds)} (including compiling)')

    clock = config.pop("PROGRESS").clock
    env, env_params = common.make_env(config)
    network = ActorCritic(env.num_actions)
    for i in range(config["NUM_SEEDS"]):
        params = jax.tree.map(lambda x: x[i], outs["runner_state"][0].params)
        metrics = jax.tree.map(lambda x: x[i], outs["metrics"])
        act = lambda obs, params=params: network.apply(params, obs)[0].logits.argmax(-1)  # the most likely action
        value = lambda obs, params=params: network.apply(params, obs)[1][..., None]  # V(s), for the value map
        out = f'{args.out}/seed_{i}' if config["NUM_SEEDS"] > 1 else args.out
        common.save_run(out, config, params, metrics, env, env_params, act, value,
                        figures=not args.no_figures, seconds=seconds, clock=clock)
    print(f'Everything took {common.duration(time.perf_counter() - started)}.')


if __name__ == "__main__":
    main()
