#!/bin/bash
# map: 2s_vs_1sc(17) 2m_vs_1z(16) 3s_vs_4z(42) so_many_baneling MMM 2s3z
map_name="ShadowHandDoorOpenInward" # "3s_vs_5z"
env="dexhands" # "starcraft" dexhands
seed=1
cuda_device=0
steps=300000

# ShadowHandOver, ShadowHandPen, ShadowHandDoorOpenOutward, ShadowHandDoorOpenInward ShadowHandSwingCup
CUDA_VISIBLE_DEVICES=${cuda_device} python train.py --n_workers 2 --env ${env} --env_name ${map_name} --policy_class beta --seed ${seed} --steps $steps --mode disabled \
                                                    --temperature 1.0 --sample_temp 20 # --ce_for_cont