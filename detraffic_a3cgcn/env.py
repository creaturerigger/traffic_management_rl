import os

# sumo_rl/traci require SUMO_HOME to be set before they are imported. Fall
# back to the bundled eclipse-sumo package if the environment hasn't been
# configured with a system SUMO installation.
if "SUMO_HOME" not in os.environ:
    import sumo as _bundled_sumo
    os.environ["SUMO_HOME"] = os.path.dirname(_bundled_sumo.__file__)

import gym
from sumo_rl import parallel_env
import numpy as np
import torch

# sumo_rl.ingolstadt21() points at net/route files relative to the
# installed sumo_rl package, which aren't shipped in the PyPI distribution.
# Use the copies bundled with this project instead.
_NETS_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                          "nets", "RESCO", "ingolstadt21")
INGOLSTADT21_NET_FILE = os.path.join(_NETS_DIR, "ingolstadt21.net.xml")
INGOLSTADT21_ROUTE_FILE = os.path.join(_NETS_DIR, "ingolstadt21.rou.xml")


class SumoTrafficLightEnv(gym.Env):
    def __init__(self, use_gui=True, sumo_seed=None):
        """
        Args:
            use_gui: Whether to launch the SUMO GUI (slower; disable for
                     batch evaluation/training runs).
            sumo_seed: Optional SUMO random seed, for reproducible
                       evaluation episodes (e.g. comparing an agent and a
                       baseline on the same traffic demand realization).

        Note: sumo_rl's `fixed_ts` baseline option is not supported here.
        It only works through the raw single-agent `SumoEnvironment`, not
        through the PettingZoo multi-agent wrapper used by this class (see
        https://github.com/LucasAlegre/sumo-rl/issues/197). Use
        `evaluate.run_fixed_ts_episode` for a fixed-time baseline instead.
        """
        super(SumoTrafficLightEnv, self).__init__()
        self.env = parallel_env(
                  net_file=INGOLSTADT21_NET_FILE,
                  route_file=INGOLSTADT21_ROUTE_FILE,
                  begin_time=57600,
                  num_seconds=61200 - 57600,
                  use_gui=use_gui,
                  sumo_seed=sumo_seed if sumo_seed is not None else "random",
                  yellow_time=2,
                  render_mode='human' if use_gui else None)
        self.action_size_dict = {agt: self.env.action_space(agt).n
                                 for agt in self.env.possible_agents}
        self.obs, self.info = self.env.reset()
        self.num_observations_per_intersection = max(len(o) for o in
                                                     self.obs.values())
        self.num_agents = len(self.env.possible_agents)

    def step(self, action):
        next_obs, reward, terminated, truncated, info = self.env.step(action)
        dones = {agent: terminated[agent] or truncated[agent]
                 for agent in terminated}
        return next_obs, reward, dones, info

    def reset(self, normalization=False, seed=None):
        """
        Starts a new episode and returns the first processed observation.

        Args:
            seed: Optional SUMO random seed for this episode (e.g. to run
                  the same traffic demand realization across different
                  agents/baselines for a fair comparison).
        """
        raw_observations, _ = self.env.reset(seed=seed)
        return self._process_observation(raw_observations, normalization)

    def get_observation_from_env(self, action=None, normalization=False):
        """
        Steps the SUMO environment with the given actions and processes
        the observation.

        Returns:
            observation: Tensor of shape (1, num_agents, obs_size),
                         zero-padded.
            reward: Dict of per-agent rewards.
            dones: Dict of per-agent done flags (terminated or truncated).
            info: Dict returned by the environment.
        """
        raw_observations, reward, terminated, \
            truncated, info = self.env.step(action)

        dones = {agent: terminated[agent] or truncated[agent]
                 for agent in terminated}
        return (self._process_observation(raw_observations, normalization),
                reward, dones, info)

    def _process_observation(self, raw_observations, normalization=False):
        eps = 1e-12
        # Pre-process the raw observation
        processed_observation = []
        for _, state in raw_observations.items():
            processed_observation.append(list(state))
        max_len = max(len(s) for s in processed_observation)
        self.num_observations_per_intersection = max_len
        processed_observation = [self.pad_after(s, max_len)
                                 for s in processed_observation if len(s)]

        observation = np.array(processed_observation)
        # observation = observation.reshape(self.num_agents, max_len)

        # Min-max normalization
        if normalization:
            observation = (observation - observation.min(axis=0)) / \
                ((observation.max(axis=0) - observation.min(axis=0)) + eps)
        observation = np.expand_dims(observation, axis=0)
        return torch.Tensor(observation)

    def pad_after(self, state, max_length):
        if len(state) == max_length:
            return state
        pad_length = max_length - len(state)
        pad = [0] * pad_length
        return state + pad

    @staticmethod
    def get_system_mean_waiting_time(info):
        """Extract the system-wide mean vehicle waiting time (seconds) from
        a per-step `info` dict. `system_mean_waiting_time` is replicated
        across every agent's sub-dict, so any agent's entry works.
        """
        return next(iter(info.values()))['system_mean_waiting_time']
