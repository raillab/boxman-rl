"""
PureJaxRL version of CleanRL's DQN, for BoxMan: https://github.com/luchris429/purejaxrl/blob/main/purejaxrl/dqn.py
(Apache 2.0), kept as close to it as possible. The whole of training (environments, exploration, replay buffer and
updates) runs on the device as one compiled `lax.scan`, and several seeds train at once with `vmap`.

Changes from PureJaxRL's file: BoxMan (with the gymnax interface) instead of CartPole; CleanRL's Atari Q-network
for the 84x84 images; and the settings of the original BoxMan code (github.com/geraudnt/boolean_composition,
boxman_sts/dqn.py): Huber loss, gradients clipped element-wise, one update every 4 environment steps. Progress
lines and running totals for them; `terminated` (not truncation) ends the bootstrapping.

    python -m baselines.dqn --task blue --out runs/blue                     # 2M steps, as the original
    python -m baselines.dqn --task "blue & ~square" --num-seeds 3 --out runs/blue_not_square

The run directory gets the settings, the network's weights, the learning curve, an evaluation, a recorded greedy
episode and the value of each cell (one directory per seed, seed_N, when there are several); see `baselines/enjoy.py`.
"""
import time

import jax
import jax.numpy as jnp

import flax
import optax
import flax.linen as nn
from flax.training.train_state import TrainState
import flashbax as fbx

from boxman.gymnax_env import LogWrapper
from baselines import common


class QNetwork(nn.Module):
    """CleanRL's Atari Q-network (the DQN Nature network): 84x84x3 uint8 images in, one value per action out."""
    action_dim: int

    @nn.compact
    def __call__(self, x: jnp.ndarray):
        x = x / 255.0
        x = nn.Conv(32, kernel_size=(8, 8), strides=(4, 4), padding="VALID")(x)
        x = nn.relu(x)
        x = nn.Conv(64, kernel_size=(4, 4), strides=(2, 2), padding="VALID")(x)
        x = nn.relu(x)
        x = nn.Conv(64, kernel_size=(3, 3), strides=(1, 1), padding="VALID")(x)
        x = nn.relu(x)
        x = x.reshape((*x.shape[:-3], -1))
        x = nn.Dense(512)(x)
        x = nn.relu(x)
        x = nn.Dense(self.action_dim)(x)
        return x


@flax.struct.dataclass
class TimeStep:
    obs: jnp.ndarray
    action: jnp.ndarray
    reward: jnp.ndarray
    done: jnp.ndarray


class CustomTrainState(TrainState):
    target_network_params: flax.core.FrozenDict
    timesteps: int
    n_updates: int
    totals: dict  # running totals for the progress lines: episodes, successes, returns, loss


def make_train(config):

    config["NUM_UPDATES"] = config["TOTAL_TIMESTEPS"] // config["NUM_ENVS"]
    assert config["NUM_UPDATES"] > 0, "TOTAL_TIMESTEPS must be at least NUM_ENVS"
    assert config["TRAINING_INTERVAL"] % config["NUM_ENVS"] == 0, "NUM_ENVS must divide TRAINING_INTERVAL"

    basic_env, env_params = common.make_env(config)
    env = LogWrapper(basic_env)

    vmap_reset = lambda n_envs: lambda rng: jax.vmap(env.reset, in_axes=(0, None))(
        jax.random.split(rng, n_envs), env_params
    )
    vmap_step = lambda n_envs: lambda rng, env_state, action: jax.vmap(
        env.step, in_axes=(0, 0, 0, None)
    )(jax.random.split(rng, n_envs), env_state, action, env_params)

    def train(rng):

        # INIT ENV
        rng, _rng = jax.random.split(rng)
        init_obs, env_state = vmap_reset(config["NUM_ENVS"])(_rng)

        # INIT BUFFER
        buffer = fbx.make_flat_buffer(
            max_length=config["BUFFER_SIZE"],
            min_length=config["BUFFER_BATCH_SIZE"],
            sample_batch_size=config["BUFFER_BATCH_SIZE"],
            add_sequences=False,
            add_batch_size=config["NUM_ENVS"],
        )
        buffer = buffer.replace(
            init=jax.jit(buffer.init),
            add=jax.jit(buffer.add, donate_argnums=0),
            sample=jax.jit(buffer.sample),
            can_sample=jax.jit(buffer.can_sample),
        )
        _rng = jax.random.PRNGKey(0)  # use a dummy rng here
        _action = basic_env.action_space().sample(_rng)
        _, _env_state = env.reset(_rng, env_params)
        _obs, _, _reward, _, _info = env.step(_rng, _env_state, _action, env_params)
        _done = _info["terminated"]
        _timestep = TimeStep(obs=_obs, action=_action, reward=_reward, done=_done)
        buffer_state = buffer.init(_timestep)

        # INIT NETWORK AND OPTIMIZER
        network = QNetwork(action_dim=env.action_space(env_params).n)
        rng, _rng = jax.random.split(rng)
        init_x = jnp.zeros(env.observation_space(env_params).shape)
        network_params = network.init(_rng, init_x)

        def linear_schedule(count):
            frac = 1.0 - (count / config["NUM_UPDATES"])
            return config["LR"] * frac

        lr = linear_schedule if config.get("LR_LINEAR_DECAY", False) else config["LR"]
        tx = optax.chain(optax.clip(config["MAX_GRAD"]), optax.adam(learning_rate=lr))

        train_state = CustomTrainState.create(
            apply_fn=network.apply,
            params=network_params,
            target_network_params=jax.tree.map(lambda x: jnp.copy(x), network_params),
            tx=tx,
            timesteps=0,
            n_updates=0,
            totals={name: jnp.float32(0) for name in ["episodes", "successes", "returns", "loss"]},
        )

        def epsilon(t):
            return jnp.clip(
                (
                    (config["EPSILON_FINISH"] - config["EPSILON_START"])
                    / config["EPSILON_ANNEAL_TIME"]
                )
                * t
                + config["EPSILON_START"],
                config["EPSILON_FINISH"],
            )

        # epsilon-greedy exploration
        def eps_greedy_exploration(rng, q_vals, t):
            rng_a, rng_e = jax.random.split(
                rng, 2
            )  # a key for sampling random actions and one for picking
            eps = epsilon(t)  # get epsilon
            greedy_actions = jnp.argmax(q_vals, axis=-1)  # get the greedy actions
            chosed_actions = jnp.where(
                jax.random.uniform(rng_e, greedy_actions.shape)
                < eps,  # pick the actions that should be random
                jax.random.randint(
                    rng_a, shape=greedy_actions.shape, minval=0, maxval=q_vals.shape[-1]
                ),  # sample random actions,
                greedy_actions,
            )
            return chosed_actions.astype(jnp.int32)

        # TRAINING LOOP
        def _update_step(runner_state, unused):

            train_state, buffer_state, env_state, last_obs, rng = runner_state

            # STEP THE ENV
            rng, rng_a, rng_s = jax.random.split(rng, 3)
            q_vals = network.apply(train_state.params, last_obs)
            action = eps_greedy_exploration(
                rng_a, q_vals, train_state.timesteps
            )  # explore with epsilon greedy_exploration
            obs, env_state, reward, _, info = vmap_step(config["NUM_ENVS"])(
                rng_s, env_state, action
            )
            done = info["terminated"]  # truncation does not end the bootstrapping
            train_state = train_state.replace(
                timesteps=train_state.timesteps + config["NUM_ENVS"]
            )  # update timesteps count

            # BUFFER UPDATE
            timestep = TimeStep(obs=last_obs, action=action, reward=reward, done=done)
            buffer_state = buffer.add(buffer_state, timestep)

            # NETWORKS UPDATE
            def _learn_phase(train_state, rng):

                learn_batch = buffer.sample(buffer_state, rng).experience

                q_next_target = network.apply(
                    train_state.target_network_params, learn_batch.second.obs
                )  # (batch_size, num_actions)
                q_next_target = jnp.max(q_next_target, axis=-1)  # (batch_size,)
                target = (
                    learn_batch.first.reward
                    + (1 - learn_batch.first.done) * config["GAMMA"] * q_next_target
                )

                def _loss_fn(params):
                    q_vals = network.apply(
                        params, learn_batch.first.obs
                    )  # (batch_size, num_actions)
                    chosen_action_qvals = jnp.take_along_axis(
                        q_vals,
                        jnp.expand_dims(learn_batch.first.action, axis=-1),
                        axis=-1,
                    ).squeeze(axis=-1)
                    return optax.huber_loss(chosen_action_qvals, target).mean()

                loss, grads = jax.value_and_grad(_loss_fn)(train_state.params)
                train_state = train_state.apply_gradients(grads=grads)
                train_state = train_state.replace(n_updates=train_state.n_updates + 1)
                return train_state, loss

            rng, _rng = jax.random.split(rng)
            is_learn_time = (
                (buffer.can_sample(buffer_state))
                & (  # enough experience in buffer
                    train_state.timesteps > config["LEARNING_STARTS"]
                )
                & (  # pure exploration phase ended
                    train_state.timesteps % config["TRAINING_INTERVAL"] == 0
                )  # training interval
            )
            train_state, loss = jax.lax.cond(
                is_learn_time,
                lambda train_state, rng: _learn_phase(train_state, rng),
                lambda train_state, rng: (train_state, jnp.float32(0)),  # do nothing
                train_state,
                _rng,
            )

            # update target network
            train_state = jax.lax.cond(
                train_state.timesteps % config["TARGET_UPDATE_INTERVAL"] == 0,
                lambda train_state: train_state.replace(
                    target_network_params=optax.incremental_update(
                        train_state.params,
                        train_state.target_network_params,
                        config["TAU"],
                    )
                ),
                lambda train_state: train_state,
                operand=train_state,
            )

            ended = info["returned_episode"]
            totals = train_state.totals
            train_state = train_state.replace(totals={
                "episodes": totals["episodes"] + ended.sum(),
                "successes": totals["successes"] + (ended & (reward > 0)).sum(),
                "returns": totals["returns"] + jnp.where(ended, info["returned_episode_returns"], 0).sum(),
                "loss": totals["loss"] + loss,
            })
            metrics = {
                "timesteps": train_state.timesteps,
                "updates": train_state.n_updates,
                "epsilon": epsilon(train_state.timesteps),
                **train_state.totals,
            }

            # print a progress line each time the steps pass a multiple of LOG_EVERY
            if "PROGRESS" in config:
                jax.lax.cond(
                    train_state.timesteps // config["LOG_EVERY"]
                    > (train_state.timesteps - config["NUM_ENVS"]) // config["LOG_EVERY"],
                    lambda: jax.debug.callback(config["PROGRESS"], metrics),
                    lambda: None,
                )

            runner_state = (train_state, buffer_state, env_state, obs, rng)

            return runner_state, metrics

        # train
        rng, _rng = jax.random.split(rng)
        runner_state = (train_state, buffer_state, env_state, init_obs, _rng)

        runner_state, metrics = jax.lax.scan(
            _update_step, runner_state, None, config["NUM_UPDATES"]
        )
        return {"runner_state": runner_state, "metrics": metrics}

    return train


CONFIG = {
    "ALG": "dqn",
    "NUM_ENVS": 4,
    "BUFFER_SIZE": 100_000,  # transitions; each 84x84x3 image is ~21 kB on the GPU (the original: 300k)
    "BUFFER_BATCH_SIZE": 128,
    "TOTAL_TIMESTEPS": 2_000_000,
    "EPSILON_START": 1.0,
    "EPSILON_FINISH": 0.01,
    "EPSILON_ANNEAL_TIME": 1_000_000,
    "TARGET_UPDATE_INTERVAL": 1_000,
    "LR": 1e-4,
    "LEARNING_STARTS": 10_000,
    "TRAINING_INTERVAL": 4,  # environment steps per update; a multiple of NUM_ENVS
    "LR_LINEAR_DECAY": False,
    "GAMMA": 0.99,
    "TAU": 1.0,
    "MAX_GRAD": 1.0,  # each element of the gradient is clipped to [-MAX_GRAD, MAX_GRAD]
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
    network = QNetwork(action_dim=env.num_actions)
    for i in range(config["NUM_SEEDS"]):
        params = jax.tree.map(lambda x: x[i], outs["runner_state"][0].params)
        metrics = jax.tree.map(lambda x: x[i], outs["metrics"])
        q = lambda obs, params=params: network.apply(params, obs)
        out = f'{args.out}/seed_{i}' if config["NUM_SEEDS"] > 1 else args.out
        common.save_run(out, config, params, metrics, env, env_params, lambda obs, q=q: q(obs).argmax(-1), q,
                        figures=not args.no_figures, seconds=seconds, clock=clock)
    print(f'Everything took {common.duration(time.perf_counter() - started)}.')


if __name__ == "__main__":
    main()
