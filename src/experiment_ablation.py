import torch
import numpy as np
import os
from tqdm import tqdm

from config import *
from environment import MECEnvironment, MECEnvironmentNoChannel
from agent import SACAgent

DATA_DIR = os.path.join(os.path.dirname(os.path.dirname(__file__)), 'results')


def evaluate_agent(env, agent):
    state = env.reset()
    total_energy, total_latency, total_success = [], [], []
    for _ in range(MAX_STEPS):
        action = agent.select_action(state, evaluate=True)
        next_state, _, done, info = env.step(action)
        state = next_state
        total_energy.append(info['energy'])
        total_latency.append(info['latency'])
        total_success.append(info['success_rate'])
        if done:
            break
    return {
        'energy': np.mean(total_energy),
        'latency': np.mean(total_latency),
        'success': np.mean(total_success),
    }


def train_sac(env, agent, n_episodes=300, desc='SAC', early_stop_patience=50):
    episode_rewards = []
    best_reward = -np.inf
    patience_counter = 0
    metrics_history = {'energy': [], 'latency': [], 'success_rate': []}

    pbar = tqdm(range(n_episodes), desc=desc)
    for ep in pbar:
        state = env.reset()
        ep_reward = 0
        ep_energy, ep_latency, ep_success = [], [], []

        for _ in range(MAX_STEPS):
            action = agent.select_action(state)
            next_state, reward, done, info = env.step(action)
            agent.buffer.push(state, action, reward, next_state, done)
            agent.update()
            state = next_state
            ep_reward += reward
            ep_energy.append(info['energy'])
            ep_latency.append(info['latency'])
            ep_success.append(info['success_rate'])
            if done:
                break

        avg_reward = ep_reward / MAX_STEPS
        episode_rewards.append(avg_reward)
        metrics_history['energy'].append(np.mean(ep_energy))
        metrics_history['latency'].append(np.mean(ep_latency))
        metrics_history['success_rate'].append(np.mean(ep_success))

        if avg_reward > best_reward:
            best_reward = avg_reward
            patience_counter = 0
        else:
            patience_counter += 1

        if ep % 50 == 0:
            pbar.set_postfix({'reward': f'{avg_reward:.3f}',
                              'success': f'{metrics_history["success_rate"][-1]:.2%}'})

        if patience_counter >= early_stop_patience:
            print(f'{desc} early stopping at episode {ep}')
            break

    return episode_rewards, metrics_history


def main():
    print(f'Device: {DEVICE}')

    # ---------- SAC-Full: load pre-trained model ----------
    print('\n=== SAC-Full (loading pre-trained model) ===')
    sac_full_path = os.path.join(DATA_DIR, 'best_model.pth')
    if not os.path.exists(sac_full_path):
        print(f'ERROR: {sac_full_path} not found. Please run train.py first.')
        return

    env_full = MECEnvironment()
    agent_full = SACAgent(env_full.state_dim, env_full.action_dim)
    agent_full.load(sac_full_path)
    full_result = evaluate_agent(MECEnvironment(), agent_full)
    print(f'  SAC-Full: energy={full_result["energy"]:.6f}, latency={full_result["latency"]:.3f}s, '
          f'success={full_result["success"]:.2%}')

    # ---------- SAC-NoPriority: train with p_k=1 ----------
    print('\n=== SAC-NoPriority (training) ===')
    env_nop = MECEnvironment()
    for k in range(env_nop.K):
        env_nop.tasks[k]['priority'] = 1
    agent_nop = SACAgent(env_nop.state_dim, env_nop.action_dim)
    rw_nop, metrics_nop = train_sac(env_nop, agent_nop, n_episodes=300,
                                    desc='SAC-NoPriority')
    nop_result = evaluate_agent(MECEnvironment(), agent_nop)
    nop_eval = {'energy': np.mean(metrics_nop['energy'][-50:]),
                'latency': np.mean(metrics_nop['latency'][-50:])}
    print(f'  SAC-NoPriority: energy={nop_eval["energy"]:.6f}, latency={nop_eval["latency"]:.3f}s')

    # ---------- SAC-NoChannel: train with zeroed channel ----------
    print('\n=== SAC-NoChannel (training) ===')
    env_noch = MECEnvironmentNoChannel()
    for k in range(env_noch.K):
        env_noch.tasks[k]['priority'] = 1
    agent_noch = SACAgent(env_noch.state_dim, env_noch.action_dim)
    rw_noch, metrics_noch = train_sac(env_noch, agent_noch, n_episodes=300,
                                      desc='SAC-NoChannel ')
    noch_eval = {'energy': np.mean(metrics_noch['energy'][-50:]),
                 'latency': np.mean(metrics_noch['latency'][-50:])}
    print(f'  SAC-NoChannel: energy={noch_eval["energy"]:.6f}, latency={noch_eval["latency"]:.3f}s')

    # ---------- Save ----------
    full_eval = {'energy': np.mean(full_result['energy']),
                 'latency': full_result['latency']}

    variants = np.array(['SAC-Full', 'SAC-NoPriority', 'SAC-NoChannel'])
    energies = np.array([full_eval['energy'], nop_eval['energy'], noch_eval['energy']])
    latencies = np.array([full_eval['latency'], nop_eval['latency'], noch_eval['latency']])

    np.savez_compressed(os.path.join(DATA_DIR, 'ablation_real.npz'),
                        variants=variants,
                        energies=energies,
                        latencies=latencies)
    print(f'\nSaved to {DATA_DIR}/ablation_real.npz')

    print('\n=== Ablation Summary ===')
    print(f'{"Variant":<18} {"Energy(kJ)":<14} {"Latency(s)":<12}')
    print('-' * 44)
    for i in range(len(variants)):
        print(f'{variants[i]:<18} {energies[i]:<14.6f} {latencies[i]:<12.3f}')


if __name__ == '__main__':
    main()
