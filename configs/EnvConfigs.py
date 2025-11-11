from configs.Config import Config
from env.starcraft.StarCraft import StarCraft
from env.pettingzoo.mpe_env import PettingZooMPEEnv
from env.football.Football import Football
from env.mamujoco.multiagent_mujoco.mujoco_multi import MujocoMulti
from env.smacv2.smacv2_env import SMACv2Env
from env.dexhands.dexhands_env import DexHandsEnv

from configs.EnvCurriculum import EnvCurriculum, EnvCurriculumSample, EnvCurriculumPrioritizedSample

class EnvConfig(Config):
    def __init__(self):
        pass

    def create_env(self):
        pass


class StarCraftConfig(EnvConfig):

    def __init__(self, env_name, seed):
        self.env_name = env_name
        self.seed = seed

    def create_env(self):
        return StarCraft(self.env_name, self.seed)
    
class SMACv2Config(EnvConfig):

    def __init__(self, map_name, seed):
        self.map_name = map_name
        self.seed = seed

    def create_env(self):
        args = {
            'map_name': self.map_name,
            'seed': self.seed,
        }
        return SMACv2Env(args)


class PettingZooConfig(EnvConfig):
    def __init__(self, env_name, seed, continuous_action):
        self.env_name = env_name
        self.seed = seed
        self.continuous_action = continuous_action

    def create_env(self):
        return PettingZooMPEEnv(self.env_name, self.seed, self.continuous_action)

class FootballConfig(EnvConfig):
    def __init__(self, env_name, seed):
        self.env_name = env_name
        self.seed = seed

    def create_env(self):
        return Football(self.env_name)
    
class MAMujocoConfig(EnvConfig):
    def __init__(self, scenario, seed, agent_conf, agent_obsk = 0, episode_limit = 1000):
        self.scenario       = scenario
        self.seed           = seed
        self.agent_conf     = agent_conf
        self.agent_obsk     = agent_obsk
        self.episode_limit  = episode_limit

        self.env_args = {
            'random_seed': self.seed,
            'scenario': self.scenario,
            'agent_conf': self.agent_conf,
            'agent_obsk': self.agent_obsk,
            'episode_limit': self.episode_limit,
        }

    def create_env(self):
        return MujocoMulti(env_args = self.env_args)
    
class DexHandsConfig(EnvConfig):
    def __init__(self, task, seed):
        # self.scenario       = scenario
        self.task = task
        self.seed = seed
        # self.agent_conf     = agent_conf
        # self.agent_obsk     = agent_obsk
        # self.episode_limit  = episode_limit

        self.env_args = {
            'random_seed': self.seed,
            'task': self.task,
            'n_threads': 1, # here, we always takes 1
        }

    def create_env(self):
        return DexHandsEnv(env_args = self.env_args)

# class FlatlandConfig(EnvConfig):
#     def __init__(self,
#                  height,
#                  width,
#                  n_agents,
#                  n_cities,
#                  grid_distribution_of_cities,
#                  max_rails_between_cities,
#                  max_rail_in_cities,
#                  observation_builder_config,
#                  reward_config,
#                  malfunction_rate,
#                  greedy,
#                  random_seed):
#         super(FlatlandConfig, self).__init__()
#         self.height = height
#         self.width = width
#         self.n_agents = n_agents
#         self.n_cities = n_cities
#         self.grid_distribution_of_cities = grid_distribution_of_cities
#         self.max_rails_between_cities = max_rails_between_cities
#         self.max_rail_in_cities = max_rail_in_cities
#         self.observation_builder_config = observation_builder_config
#         self.reward_config = reward_config
#         self.malfunction_rate = malfunction_rate
#         self.random_seed = random_seed
#         self.greedy = greedy

#     def update_random_seed(self):
#         self.random_seed += 1

#     def set_obs_builder_config(self, obs_builder_config):
#         self.observation_builder_config = obs_builder_config

#     def set_reward_config(self, reward_config):
#         self.reward_config = reward_config

#     def create_env(self):
#         obs_builder = self.observation_builder_config.create_builder()
#         reward_shaper = self.reward_config.create_reward_shaper()
#         rail_env = FlatlandWrapper(Flatland(height=self.height,
#                                             width=self.width,
#                                             n_agents=self.n_agents,
#                                             n_cities=self.n_cities,
#                                             grid_distribution_of_cities=self.grid_distribution_of_cities,
#                                             max_rails_between_cities=self.max_rails_between_cities,
#                                             max_rail_in_cities=self.max_rail_in_cities,
#                                             observation_builder=obs_builder,
#                                             malfunction_rate=self.malfunction_rate,
#                                             random_seed=self.random_seed),
#                                    reward_shaper=reward_shaper)
#         if self.greedy:
#             rail_env = GreedyFlatland(rail_env)
#         return rail_env


class EnvCurriculumConfig(EnvConfig):
    def __init__(self, env_configs, env_episodes, env_type, obs_builder_config=None, reward_config=None):
        self.env_configs = env_configs
        self.env_episodes = env_episodes
        self.ENV_TYPE = env_type

        if obs_builder_config is not None:
            self.set_obs_builder_config(obs_builder_config)

        if reward_config is not None:
            self.set_reward_config(reward_config)

    def update_random_seed(self):
        for conf in self.env_configs:
            conf.update_random_seed()

    def set_obs_builder_config(self, obs_builder_config):
        for conf in self.env_configs:
            conf.set_obs_builder_config(obs_builder_config)

    def set_reward_config(self, reward_config):
        for conf in self.env_configs:
            conf.set_reward_config(reward_config)

    def create_env(self):
        return EnvCurriculum(self.env_configs, self.env_episodes)


class EnvCurriculumSampleConfig(EnvConfig):
    def __init__(self, env_configs, env_probs, obs_builder_config=None, reward_config=None):
        self.env_configs = env_configs
        self.env_probs = env_probs

        if obs_builder_config is not None:
            self.set_obs_builder_config(obs_builder_config)

        if reward_config is not None:
            self.set_reward_config(reward_config)

    def update_random_seed(self):
        for conf in self.env_configs:
            conf.update_random_seed()

    def set_obs_builder_config(self, obs_builder_config):
        for conf in self.env_configs:
            conf.set_obs_builder_config(obs_builder_config)

    def set_reward_config(self, reward_config):
        for conf in self.env_configs:
            conf.set_reward_config(reward_config)

    def create_env(self):
        return EnvCurriculumSample(self.env_configs, self.env_probs)


class EnvCurriculumPrioritizedSampleConfig(EnvConfig):
    def __init__(self, env_configs, repeat_random_seed, obs_builder_config=None, reward_config=None):
        self.env_configs = env_configs
        self.repeat_random_seed = repeat_random_seed

        if obs_builder_config is not None:
            self.set_obs_builder_config(obs_builder_config)

        if reward_config is not None:
            self.set_reward_config(reward_config)

    def update_random_seed(self):
        for conf in self.env_configs:
            conf.update_random_seed()

    def set_obs_builder_config(self, obs_builder_config):
        for conf in self.env_configs:
            conf.set_obs_builder_config(obs_builder_config)

    def set_reward_config(self, reward_config):
        for conf in self.env_configs:
            conf.set_reward_config(reward_config)

    def create_env(self):
        return EnvCurriculumPrioritizedSample(self.env_configs, self.repeat_random_seed)
