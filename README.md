# DIMA - Revisiting Multi-Agent World Modeling from a Diffusion-Inspired Perspective

Official implementation of the NeurIPS 2025 paper *Revisiting Multi-Agent World Modeling from a Diffusion-Inspired Perspective*.

**Note:** This branch (`temp-main`) contains the code specifically configured for running experiments on the Bi-DexHands environment.

## Installation
### 1. Create conda environment
```bash
conda env create -f environment.yml
conda activate dima-bidex
```

### 2. (Optional) Install specific PyTorch and TorchVision versions

```bash
# Example: CUDA 12.1
pip install torch==2.4.1 torchvision==0.19.1 torchaudio==2.4.1 --index-url https://download.pytorch.org/whl/cu121
# Note: PyTorch 2.0 or later is required
```

### 3. Install SMAC and SMACv2 (Recommended: local installation)

First, install the StarCraft II engine following the instructions on the [SMAC repository](https://github.com/oxwhirl/smac?tab=readme-ov-file#installing-starcraft-ii).

```bash
git clone https://github.com/oxwhirl/smac.git
cd smac/
pip install -e .

git clone https://github.com/oxwhirl/smacv2.git
cd smacv2/
pip install -e .
```

### 4. Install Multi-Agent Particle Environment (MPE)

```bash
pip install pettingzoo==1.22.2
pip install supersuit==3.7.0
```

### 5. Install Multi-Agent MuJoCo (MAMujoco)

First, install MuJoCo 2.1.0 and place it in `~/.mujoco`. Refer to the [MuJoCo installation guide](https://pytorch.org/rl/stable/reference/generated/knowledge_base/MUJOCO_INSTALLATION.html) for detailed setup instructions.

```bash
pip install gym[mujoco]
pip install patchelf

pip install 'mujoco-py<2.2,>=2.1'
pip install "Jinja2==3.0.3"
pip install "glfw==2.5.1"
pip install "Cython==0.29.28"
```

### 6. Install Bi-DexHands

Bi-DexHands requires IsaacGym, which has specific hardware requirements. Download IsaacGym Preview 4 from the [official website](https://developer.nvidia.com/isaac-gym/download), then install it:

```bash
cd /path/to/isaacgym/python
pip install -e .
```

Next, copy the required assets from the [PKU-HARL repository](https://github.com/PKU-MARL/HARL/tree/main):

```bash
cp -r /path/to/HARL_REPO/envs/dexhands/DexterousHands/assets env/dexhands/DexterousHands/assets
```

## Usage

### Running a Single Experiment

Example command for running DIMA on Bi-DexHands:

```bash
python train.py \
    --n_workers 2 \
    --env dexhands \
    --env_name ShadowHandDoorOpenInward \
    --policy_class beta \
    --seed ${seed} \
    --steps ${steps} \
    --mode ${wandb_log_mode} \
    --sample_temp 20
```

**Arguments:**
- `--steps`: Maximum environment steps for training (useful for low data regime experiments)
- `--mode`: Weights & Biases logging mode. Options: `disabled`, `offline`, `online`
- `--seed`: Random seed for reproducibility
- `--sample_temp`: Temperature parameter for sampling (default: 20)