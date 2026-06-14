# SAC-MEC: Deep Reinforcement Learning for Mobile Edge Computing Task Offloading

基于 Soft Actor-Critic (SAC) 深度强化学习的多用户多服务器 MEC 联合任务卸载与资源分配方法。

## Results Summary (8 Users, 4 Edge Servers)

| Method | Energy (kJ) | Latency (s) | Success Rate |
|--------|------------|-------------|--------------|
| **SAC (Ours)** | **5.11×10⁻⁴** | **0.591** | 87.75% |
| DDPG | 4.20×10⁻³ | 0.622 | **94.88%** |
| Greedy | 1.15×10⁻² | 1.147 | 87.50% |
| All-Local | 3.91×10⁻² | 2.594 | 37.50% |
| All-Edge | 6.64×10⁻⁴ | 1.023 | 87.50% |
| Random | 1.45×10⁻² | 1.260 | 52.13% |

### Ablation Study

| Variant | Energy (kJ) | Latency (s) |
|---------|------------|-------------|
| SAC-Full | 5.11×10⁻⁴ | 0.591 |
| No Priority | 1.22×10⁻² (×23.9) | 1.089 |
| No Channel | 1.02×10⁻² (×20.0) | 0.943 |

## Environment Setup

| Item | Version / Spec |
|------|---------------|
| OS | Ubuntu 22.04 LTS |
| Python | 3.12 |
| CUDA | 12.8 |
| GPU | NVIDIA RTX 4080 Super (32GB) |
| PyTorch | 2.8.0 |

### Install Dependencies

```bash
pip install -r src/requirements.txt
```

Install PyTorch with CUDA support:

```bash
pip install torch==2.8.0 --index-url https://download.pytorch.org/whl/cu128
```

## Project Structure

```
SAC-MEC/
├── src/
│   ├── config.py               # Global config: hyperparameters, system parameters
│   ├── environment.py           # MEC simulation environment (Gymnasium-style)
│   ├── agent.py                 # SAC & DDPG agents (Actor/Critic/ReplayBuffer)
│   ├── train.py                 # Training + baselines + ablation + scalability
│   ├── experiment_ddpg.py       # Standalone DDPG comparison script
│   ├── experiment_ablation.py   # Standalone ablation study script
│   ├── visualization.py         # Plotting utilities
│   ├── plot_results.py          # Generate all paper figures from .npz data
│   └── requirements.txt         # Python dependencies
├── results/
│   ├── training.npz             # SAC training curves (rewards, energy, latency, success)
│   ├── baselines.npz            # Baseline comparison results + offloading heatmap
│   ├── ddpg_comparison.npz      # DDPG vs SAC comparison results
│   ├── ablation_real.npz        # Ablation study results (SAC-Full, NoPriority, NoChannel)
│   ├── ablation.npz             # Ablation results (from train.py)
│   ├── scalability.npz          # Scalability experiment (4~20 users)
│   ├── best_model.pth           # Pre-trained SAC model weights
│   └── best_model_ddpg.pth      # Pre-trained DDPG model weights
└── README.md
```

## Quick Start

### 1. Train from Scratch

```bash
cd src

# Basic training: SAC only
python train.py

# Full experiment: SAC + DDPG + scalability + ablation
python train.py --ddpg --scalability --ablation --episodes 1000
```

### 2. Use Pre-trained Models (No Retraining Needed)

Pre-trained models are included in `results/`. Use the standalone scripts to evaluate:

```bash
cd src

# DDPG comparison (loads pre-trained SAC, trains DDPG, evaluates baselines)
python experiment_ddpg.py

# Ablation study (loads pre-trained SAC, trains NoPriority & NoChannel variants)
python experiment_ablation.py
```

### 3. Generate Figures from Saved Data

```bash
cd src
python plot_results.py
```

## Code Architecture

### MEC Environment (`environment.py`)

- **State space**: `K×4 + M×2` dims — task info (data, cycles, deadline, priority) + server load + channel quality
- **Action space**: `K×2` dims — per-user offloading ratio α ∈ (0,1) + discrete server selection
- **Reward**: `(-energy/1e3 - avg_latency + priority_weighted_success_bonus) / 10.0`
- Task priority p ∈ {1,2,3}, success bonus = p × 2.0
- Channel: Rayleigh fading with AR(1) update (ρ=0.95)
- `MECEnvironmentNoChannel`: ablation variant with zeroed channel state

### SAC Agent (`agent.py`)

- **Actor**: 3 hidden layers (256→256→128), LayerNorm + LeakyReLU(0.2), tanh→sigmoid output
- **Critic**: Dual Q-network (Clipped Double-Q) with 4 hidden layers
- **Auto temperature tuning**: adaptive α via gradient descent on target entropy
- **Soft target update**: τ = 0.005

### DDPG Agent (`agent.py`)

- **Actor**: Deterministic policy, sigmoid output, uniform weight init ±3e-3
- **Critic**: Single Q-network (no double-Q)
- **Exploration**: Gaussian noise (σ=0.1) added during training
- **Soft target update**: τ = 0.005

## Key Findings

1. **SAC achieves best energy-latency tradeoff**: 5.11×10⁻⁴ kJ energy, 0.591s latency
2. **DDPG leads in success rate** (94.88%) but at 8.2× higher energy cost
3. **Priority-weighted reward is critical**: 23.9× energy degradation when removed
4. **Channel state information is critical**: 20.0× energy degradation when removed
5. **SAC converges at episode 105** (out of 205 total training episodes)

## GPU Requirements

| Experiment | VRAM | Time |
|-----------|------|------|
| SAC training (8 users, 200 ep) | ~1.2 GB | ~40 min |
| DDPG training (8 users, 120 ep) | ~1.2 GB | ~30 min |
| Ablation (300 ep × 3) | ~1.2 GB | ~1.5 h |
| Scalability (4→20 users) | ~1.5 GB | ~2.5 h |

## Citation

If you use this code, please cite the associated paper.
