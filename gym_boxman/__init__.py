"""BoxMan: a gridworld for composing tasks in reinforcement learning, in JAX with a Gymnasium interface.

    import gymnasium, gym_boxman
    from gym_boxman import env as bx
    env = gymnasium.make('BoxMan-v1', task=bx.BLUE & ~bx.SQUARE)
    envs = gymnasium.make_vec('BoxMan-v1', num_envs=64, task=bx.BLUE & ~bx.SQUARE)

BoxMan-v0 (kept for comparison with the published results) matches the reference exactly: original sprites, and
the episode ends one step after the pick-up, whatever the action. BoxMan-v1 (the current version) draws
observations with the Kenney sprites and ends the episode on the pick-up step itself, with the final reward.
Other arguments to `make` and `make_vec` are passed to `gym.BoxManEnv` and `gym.BoxManVectorEnv`.
"""
import gymnasium

for _name, _sprites, _end_on_pickup in [('BoxMan-v0', 'original', False), ('BoxMan-v1', 'kenney', True)]:
    gymnasium.register(_name, entry_point='gym_boxman.gym:BoxManEnv',
                       vector_entry_point='gym_boxman.gym:BoxManVectorEnv',
                       kwargs={'sprites': _sprites, 'end_on_pickup': _end_on_pickup})
