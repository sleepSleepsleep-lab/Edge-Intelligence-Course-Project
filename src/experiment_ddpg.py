import torch
import numpy as np
import os
from tqdm import tqdm

from config import *
from environment import MECEnvironment
from agent import SACAgent, DDPGAgent

DATA_DIR = os.path.join(os.path.dirname(os.path.dirname(__file__)), 'results')


def evaluate_agent(env, agent):
    state = env.reset()
    total_energy, total_latency, total_success = [], [], []
    step_cnt = 0
    for _ in range(MAX_STEPS):
        action = agent.select_action(state, evaluate=True)
        next_state, _, done, info = env.step(action)
        state = next_state
        total_energy.append(info['energy'])
        total_latency.append(info['latency'])
        total_success.append(info['success_rate'])
        step_cnt += 1
        if done:
            break
    return {
        'energy': np.mean(total_energy),
        'latency': np.mean(total_latency),
        'success': np.mean(total_success),
    }


def run_baseline(env, strategy):
    state = env.reset()
    total_energy, total_latency, total_success = [], [], []
    for _ in range(MAX_STEPS):
        if strategy == 'all_local':
            action = np.ones(env.action_dim)
        elif strategy == 'all_edge':
            action = np.zeros(env.action_dim)
            action[1::2] = 0.5
        elif strategy == 'random':
            action = env.sample_action()
        elif strategy == 'greedy':
            action = np.array([0.5] * env.action_dim)
            for k in range(env.K):
                best_s, best_rate = 0, 0
                for m in range(env.M):
                    h = env.channels[k, m]
                    rate = BANDWIDTH * np.log2(1 + TX_POWER_USER * h / NOISE_POWER)
                    if rate > best_rate:
                        best_rate = rate
                        best_s = m
                action[2 * k + 1] = min(best_s / env.M + 0.1, 0.99)
        _, _, _, info = env.step(action)
        total_energy.append(info['energy'])
        total_latency.append(info['latency'])
        total_success.append(info['success_rate'])
    return {
        'energy': np.mean(total_energy),
        'latency': np.mean(total_latency),
        'success': np.mean(total_success),
    }


def train_ddpg(n_episodes=MAX_EPISODES, early_stop_patience=100):
    env = MECEnvironment()
    agent = DDPGAgent(env.state_dim, env.action_dim)
    episode_rewards = []
    best_reward = -np.inf
    patience_counter = 0
    metrics_history = {'energy': [], 'latency': [], 'success_rate': []}

    pbar = tqdm(range(n_episodes), desc='Training DDPG')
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
            agent.save(os.path.join(DATA_DIR, 'best_model_ddpg.pth'))
        else:
            patience_counter += 1

        if ep % 50 == 0:
            pbar.set_postfix({'reward': f'{avg_reward:.3f}',
                              'success': f'{metrics_history["success_rate"][-1]:.2%}'})

        if patience_counter >= early_stop_patience:
            print(f'DDPG early stopping at episode {ep}')
            break

    agent.load(os.path.join(DATA_DIR, 'best_model_ddpg.pth'))
    return agent, episode_rewards, metrics_history


def main():
    print(f'Device: {DEVICE}')
    print(f'Loading existing SAC model from {DATA_DIR}/best_model.pth ...')

    # Load pre-trained SAC model
    env_sac = MECEnvironment()
    sac_agent = SACAgent(env_sac.state_dim, env_sac.action_dim)
    sac_agent.load(os.path.join(DATA_DIR, 'best_model.pth'))

    print('Evaluating SAC ...')
    sac_result = evaluate_agent(MECEnvironment(), sac_agent)

    # Evaluate baselines
    print('Running baselines ...')
    baseline_results = {}
    for name in ['Greedy', 'All-Local', 'All-Edge', 'Random']:
        baseline_results[name] = run_baseline(
            MECEnvironment(), strategy=name.lower().replace('-', '_'))

    # Train and evaluate DDPG
    print('\n=== Training DDPG Agent ===')
    agent_ddpg, rewards_ddpg, metrics_ddpg = train_ddpg()
    print('Evaluating DDPG ...')
    ddpg_result = evaluate_agent(MECEnvironment(), agent_ddpg)

    # Collect all results
    all_results = {
        'SAC':         sac_result,
        'DDPG':        ddpg_result,
        'Greedy':      baseline_results['Greedy'],
        'All-Local':   baseline_results['All-Local'],
        'All-Edge':    baseline_results['All-Edge'],
        'Random':      baseline_results['Random'],
    }

    # Save
    save_dict = {'method_names': np.array(list(all_results.keys()))}
    for name, r in all_results.items():
        for k, v in r.items():
            save_dict[f'{name}_{k}'] = np.array([v]) if not isinstance(v, np.ndarray) else v
    save_dict['ddpg_rewards'] = np.array(rewards_ddpg)
    save_dict['ddpg_energy'] = np.array(metrics_ddpg['energy'])
    save_dict['ddpg_latency'] = np.array(metrics_ddpg['latency'])
    save_dict['ddpg_success_rate'] = np.array(metrics_ddpg['success_rate'])
    np.savez_compressed(os.path.join(DATA_DIR, 'ddpg_comparison.npz'), **save_dict)

    print('\n=== Comparison Results ===')
    print(f'{"Method":<12} {"Energy(kJ)":<14} {"Latency(s)":<12} {"Success":<10}')
    print('-' * 48)
    for name, r in all_results.items():
        print(f'{name:<12} {r["energy"]:<14.6f} {r["latency"]:<12.3f} {r["success"]:.2%}')

    print(f'\nSaved to {DATA_DIR}/ddpg_comparison.npz')


if __name__ == '__main__':
    main()
