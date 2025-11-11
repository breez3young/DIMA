import argparse
import os
import shutil
import datetime
from pathlib import Path

from agent.runners.DreamerRunner import DreamerRunner
from configs import Experiment # , SimpleObservationConfig, NearRewardConfig, DeadlockPunishmentConfig, RewardsComposerConfig
from configs.EnvConfigs import EnvCurriculumConfig, StarCraftConfig, PettingZooConfig, FootballConfig, MAMujocoConfig, SMACv2Config


from configs.dreamer.DreamerControllerConfig import DreamerControllerConfig
from configs.dreamer.DreamerLearnerConfig import DreamerLearnerConfig

# for SMACv2
from configs.dreamer.smacv2.smacv2LearnerConfig import Smacv2DreamerLearnerConfig
from configs.dreamer.smacv2.smacv2ControllerConfig import Smacv2DreamerControllerConfig

# for MPE
from configs.dreamer.mpe.MpeLearnerConfig import MPEDreamerLearnerConfig
from configs.dreamer.mpe.MpeControllerConfig import MPEDreamerControllerConfig

# for GRF
from configs.dreamer.football.GRFLearnerConfig import GRFDreamerLearnerConfig
from configs.dreamer.football.GRFControllerConfig import GRFDreamerControllerConfig

# for MAMuJoCo
from configs.dreamer.mamujoco.mamujocoLearnerConfig import MAMujocoDreamerLearnerConfig
from configs.dreamer.mamujoco.mamujocoControllerConfig import MAMujocoDreamerControllerConfig


from environments import Env
from utils import generate_group_name, format_numel_str_deci

import torch
import numpy as np
import random
import h5py


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument('--env', type=str, default="flatland", help='Flatland or SMAC env')
    parser.add_argument('--env_name', type=str, default="5_agents", help='Specific setting')
    parser.add_argument('--load_path', type=str, default=None)
    parser.add_argument('--eval', action='store_true', default=False)

    # specialized arg for MAMujoco
    parser.add_argument('--agent_conf', type=str, default=None)
    parser.add_argument('--mode', type=str, default='disabled')
    parser.add_argument('--ce_for_r', action='store_true')
    parser.add_argument('--data_root', type=str, default='.dataset')

    return parser.parse_args()


def train_dreamer(exp, n_workers): 
    runner = DreamerRunner(exp.env_config, exp.learner_config, exp.controller_config, n_workers)
    runner.run(exp.steps, exp.episodes, save_interval = 200000, save_mode = 'interval')


def get_env_info(configs, env):
    if not env.discrete:
        assert hasattr(env, 'individual_action_space')
        individual_action_space = env.individual_action_space
    else:
        individual_action_space = None

    for config in configs:
        config.IN_DIM = env.n_obs
        config.STATE_DIM = env.state_dim
        config.ACTION_SIZE = env.n_actions
        config.NUM_AGENTS = env.n_agents
        config.CONTINUOUS_ACTION = not env.discrete
        config.ACTION_SPACE = individual_action_space
    
    print(f'Observation dims: {env.n_obs}')
    print(f'Global State dims: {env.state_dim}')
    print(f'Action dims: {env.n_actions}')
    print(f'Num agents: {env.n_agents}')
    print(f'Continuous action for control? -> {not env.discrete}')
    
    if hasattr(env, 'individual_action_space'):
        print(f'Individual action space: {env.individual_action_space}')

    env.close()


def prepare_starcraft_configs(env_name):
    agent_configs = [DreamerControllerConfig(), DreamerLearnerConfig()]
    env_config = StarCraftConfig(env_name, RANDOM_SEED)
    get_env_info(agent_configs, env_config.create_env())
    return {"env_config": (env_config, 2000),
            "controller_config": agent_configs[0],
            "learner_config": agent_configs[1],
            "reward_config": None,
            "obs_builder_config": None}

def prepare_smacv2_configs(env_name):
    agent_configs = [DreamerControllerConfig(), DreamerLearnerConfig()]
    env_config = SMACv2Config(env_name, RANDOM_SEED)
    get_env_info(agent_configs, env_config.create_env())
    return {"env_config": (env_config, 2000),
            "controller_config": agent_configs[0],
            "learner_config": agent_configs[1],
            "reward_config": None,
            "obs_builder_config": None}

def prepare_pettingzoo_configs(env_name, continuous_action = True):
    agent_configs = [MPEDreamerControllerConfig(), MPEDreamerLearnerConfig()]
    env_config = PettingZooConfig(env_name, RANDOM_SEED, continuous_action)
    get_env_info(agent_configs, env_config.create_env())
    return {"env_config": (env_config, 5000),
            "controller_config": agent_configs[0],
            "learner_config": agent_configs[1],
            "reward_config": None,
            "obs_builder_config": None}

def prepare_football_configs(env_name):
    agent_configs = [GRFDreamerControllerConfig(), GRFDreamerLearnerConfig()]
    env_config = FootballConfig(env_name, RANDOM_SEED)
    get_env_info(agent_configs, env_config.create_env())
    return {"env_config": (env_config, 5000),
            "controller_config": agent_configs[0],
            "learner_config": agent_configs[1],
            "reward_config": None,
            "obs_builder_config": None}

def prepare_mamujoco_configs(scenario, agent_config):
    agent_configs = [MAMujocoDreamerControllerConfig(), MAMujocoDreamerLearnerConfig()]
    env_config = MAMujocoConfig(scenario = scenario, seed = RANDOM_SEED, agent_conf = agent_config)
    get_env_info(agent_configs, env_config.create_env())
    return {"env_config": (env_config, 5000),
            "controller_config": agent_configs[0],
            "learner_config": agent_configs[1],
            "reward_config": None,
            "obs_builder_config": None}

if __name__ == "__main__":
    import warnings
    warnings.filterwarnings('ignore')

    args = parse_args()
    RANDOM_SEED = random.randint(1, 2 ** 10)
    if args.env == Env.STARCRAFT:
        configs = prepare_starcraft_configs(args.env_name)
    elif args.env == Env.SMACv2:
        configs = prepare_smacv2_configs(args.env_name)
    elif args.env == Env.PETTINGZOO:
        configs = prepare_pettingzoo_configs(args.env_name, continuous_action=True)
    elif args.env == Env.GRF:
        configs = prepare_football_configs(args.env_name)
    elif args.env == Env.MAMUJOCO:
        configs = prepare_mamujoco_configs(args.env_name, args.agent_conf)
    else:
        raise Exception("Unknown environment")

    torch.autograd.set_detect_anomaly(True)
    # --------------------
    
    configs["env_config"][0].ENV_TYPE = Env(args.env)
    configs["learner_config"].ENV_TYPE = Env(args.env)
    configs["learner_config"].seed = RANDOM_SEED

    # param overwrite
    configs["learner_config"].use_ce_for_r = False # args.ce_for_r
    configs["learner_config"].diffusion_sampler_cfg.num_steps_denoising = configs["learner_config"].NUM_AGENTS if configs["learner_config"].NUM_AGENTS > 2 \
        else configs["learner_config"].NUM_AGENTS * 2
    
    # configs["learner_config"].diffusion_sampler_cfg.num_steps_denoising = 3

    rewards_prediction_config = getattr(configs["learner_config"], 'rewards_prediction_config', None)

    current_date = datetime.datetime.now()
    current_date_string = current_date.strftime("%m%d")

    # make run directory
    dir_prefix = args.env_name + '-'+ args.agent_conf if args.agent_conf is not None else args.env_name

    res_dir = f"/offline_{current_date_string}_results" if not args.eval else f"/eval_results"

    run_dir = Path(os.path.dirname(os.path.abspath(__file__)) + res_dir) / args.env / (dir_prefix)
    # curr_run = f"run{random.randint(1000, 9999)}"
    if not run_dir.exists():
        curr_run = 'run1'
    else:
        exst_run_nums = [int(str(folder.name).split('run')[1]) for folder in run_dir.iterdir() if
                            str(folder.name).startswith('run')]
        if len(exst_run_nums) == 0:
            curr_run = 'run1'
        else:
            curr_run = 'run%i' % (max(exst_run_nums) + 1)
    
    run_dir = run_dir / curr_run
    if not run_dir.exists():
        os.makedirs(str(run_dir))
        os.makedirs(str(run_dir / "ckpt"))

    shutil.copytree(src=(Path(os.path.dirname(os.path.abspath(__file__))) / "agent"), dst=run_dir / "agent")
    shutil.copytree(src=(Path(os.path.dirname(os.path.abspath(__file__))) / "configs"), dst=run_dir / "configs")
    shutil.copytree(src=(Path(os.path.dirname(os.path.abspath(__file__))) / "networks"), dst=run_dir / "networks")
    shutil.copyfile(src=(Path(os.path.dirname(os.path.abspath(__file__))) / "train.py"), dst=run_dir / "train.py")
    
    print(f"Run files are saved at {str(run_dir)}\n")
    # -------------------

    configs["learner_config"].RUN_DIR = str(run_dir)
    configs["learner_config"].map_name = args.env_name

    group_name = generate_group_name(args, configs["learner_config"])

    if configs["learner_config"].use_ce_for_r:
        run_name = f'({current_date_string}) smad_{dir_prefix}_offline_H{configs["learner_config"].horizon}' \
            + f'_{rewards_prediction_config["loss_type"]}_bins{rewards_prediction_config["bins"]}'
    else:
        run_name = f'({current_date_string}) smad_{dir_prefix}_offline_H{configs["learner_config"].horizon}_training_sigmaMAX_{configs["learner_config"].sigma_distribution.sigma_max}_sigmaOffset_0.3'
    
    run_name = f'({current_date_string}) smad_{dir_prefix}_offline_H{configs["learner_config"].horizon}_test2'
    prefix = "offline_"

    global wandb
    import wandb
    wandb.init(
        project=args.env,
        mode=args.mode if not args.eval else 'disabled',
        group=prefix + group_name,
        name=run_name,
        config=configs["learner_config"].to_dict(),
        notes="",
    )

    print(prefix + group_name)
    print(run_name)

    # loading dataset
    dataset_path = Path(os.environ.get('HOME')) / args.data_root
    if not dataset_path.exists():
        raise FileNotFoundError(f"The directory {dataset_path} does not exist.")
    
    h5_files = [
        file for file in dataset_path.iterdir()
        if file.suffix == '.h5' and args.env_name in file.name
    ]
    
    if not h5_files:
        raise ValueError(f"No .h5 files containing '{args.map_name}' found in {dataset_path}.")

    loaded_data = []
    for h5_file in h5_files:
        print(f"Loading data from: {h5_file}")
        with h5py.File(h5_file, 'r') as f:
            # Assuming HDF5 file structure and content to read
            data = {key: f[key][:] for key in f.keys()}  # Load data as dictionary
            loaded_data.append(data)

    learner = configs["learner_config"].create_learner(mode='offline')

    if args.load_path is not None:
        learner.load_pretrained(args.load_path)
    
    import ipdb; ipdb.set_trace()
    if args.eval:
        learner.eval(loaded_data)
    else:
        learner.train(loaded_data)
    # return loaded_data
