import isaacgym
import ipdb
from harl.envs.dexhands.dexhands_env import DexHandsEnv as DexHandsEnv_harl
from env.dexhands.dexhands_env import DexHandsEnv as Dexhands_smad

# import torch
import numpy as np

# ShadowHandOver, ShadowHandPen, ShadowHandDoorOpenOutward, ShadowHandDoorCloseInward
#### yong cpu pao guanmen huiyou wenti!
env_name = 'ShadowHandDoorCloseInward'
env_args = {
    "n_threads": 1,
    "hands_episode_length": 250, # 250,
    "task": env_name,
    "headless": True,
}

import ray
import os

print(os.environ['CUDA_VISIBLE_DEVICES'])

ray.init(runtime_env={"env_vars": {"CUDA_VISIBLE_DEVICES": os.environ['CUDA_VISIBLE_DEVICES']}})

@ray.remote(num_gpus=1)  # Note: Do not let Ray automatically allocate GPUs
def env_worker():
    import os
    import isaacgym
    import torch

    print("CUDA_VISIBLE_DEVICES:", os.environ.get("CUDA_VISIBLE_DEVICES"))
    print("torch.cuda.is_available:", torch.cuda.is_available())
    print("Device count:", torch.cuda.device_count())

    ## test env
    newenv_name = 'ShadowHandDoorCloseInward'
    newenv_args = {
        "n_threads": 1,
        "hands_episode_length": 250, # 250,
        "task": newenv_name,
        "headless": True,
    }

    env = Dexhands_smad(newenv_args)
    print(env.__class__)
    print(env.observation_space)
    print(env.share_observation_space)
    print(env.action_space)

    for _ in range(2):
        terminated = False
        length = 0
        while not terminated:
            # print(env.env.task.successes)
            act = []
            for i in range(len(env.action_space)):
                act.append(
                    torch.tensor(env.action_space[i].sample()).repeat((env.n_envs, 1))
                )
            act = torch.stack(act, dim=1).numpy()
            act = np.zeros_like(act)
            # print(act.mean())
            obs, state, reward, done, _, _ = env.step(act)
            length += 1
            # terminated = done.all()
            terminated = np.all([v for k, v in done.items()])

        # ipdb.set_trace()
        print(env.env.task.successes)
        print(length)
        env.reset()
    
    env.close()
    ## --------

    if torch.cuda.is_available():
        print("Current device:", torch.cuda.current_device())
        return torch.cuda.get_device_name(torch.cuda.current_device())
    else:
        return "NO GPU FOUND"

results = ray.get([env_worker.remote() for i in range(4)])
print("Results:", results)