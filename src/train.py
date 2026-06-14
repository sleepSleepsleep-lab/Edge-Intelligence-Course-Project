import torch
import numpy as np
import os
import argparse
from tqdm import tqdm

from config import *
from environment import MECEnvironment, MECEnvironmentNoChannel
from agent import SACAgent, DDPGAgent


DATA_DIR = 'results'


def train_sac(env, agent, n_episodes=MAX_EPISODES, early_stop_patience=100):
    episode_rewards = []
    best_reward = -np.inf
    patience_counter = 0
    metrics_history = {'energy': [], 'latency': [], 'success_rate': []}

    pbar = tqdm(range(n_episodes), desc='Training SAC')
    for ep in pbar:
        state = env.reset()
        ep_reward = 0
        ep_energy, ep_latency, ep_success = [], [], []

        for step in range(MAX_STEPS):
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

        avg_reward = ep_reward / (step + 1)
        episode_rewards.append(avg_reward)
        metrics_history['energy'].append(np.mean(ep_energy))
        metrics_history['latency'].append(np.mean(ep_latency))
        metrics_history['success_rate'].append(np.mean(ep_success))

        if avg_reward > best_reward:
            best_reward = avg_reward
            patience_counter = 0
            agent.save(os.path.join(DATA_DIR, 'best_model.pth'))
        else:
            patience_counter += 1

        if ep % 50 == 0:
            pbar.set_postfix({'reward': f'{avg_reward:.3f}',
                              'success': f'{metrics_history["success_rate"][-1]:.2%}'})

        if patience_counter >= early_stop_patience:
            print(f'Early stopping at episode {ep}')
            break

    agent.load(os.path.join(DATA_DIR, 'best_model.pth'))
    return episode_rewards, metrics_history


def train_ddpg(env, agent, n_episodes=MAX_EPISODES, early_stop_patience=100):
    episode_rewards = []
    best_reward = -np.inf
    patience_counter = 0
    metrics_history = {'energy': [], 'latency': [], 'success_rate': []}

    pbar = tqdm(range(n_episodes), desc='Training DDPG')
    for ep in pbar:
        state = env.reset()
        ep_reward = 0
        ep_energy, ep_latency, ep_success = [], [], []

        for step in range(MAX_STEPS):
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

        avg_reward = ep_reward / (step + 1)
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
            print(f'Early stopping at episode {ep}')
            break

    agent.load(os.path.join(DATA_DIR, 'best_model_ddpg.pth'))
    return episode_rewards, metrics_history


def evaluate_agent(env, agent):
    state = env.reset()
    total_energy, total_latency, total_success = [], [], []
    offloading_ratios = np.zeros((env.K, env.M))
    step_cnt = 0

    for _ in range(MAX_STEPS):
        action = agent.select_action(state, evaluate=True)
        next_state, _, done, info = env.step(action)
        state = next_state
        total_energy.append(info['energy'])
        total_latency.append(info['latency'])
        total_success.append(info['success_rate'])

        action = action.reshape(env.K, 2)
        for k in range(env.K):
            alpha = action[k, 0]
            srv = int(np.clip(np.floor(action[k, 1] * env.M), 0, env.M - 1))
            offloading_ratios[k, srv] += 1 - alpha
        step_cnt += 1
        if done:
            break

    offloading_ratios /= max(step_cnt, 1)
    return {
        'energy': np.mean(total_energy),
        'latency': np.mean(total_latency),
        'success': np.mean(total_success),
        'offloading_ratios': offloading_ratios,
    }


def run_baseline(env, strategy='greedy'):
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
        'success': np.mean(total_success)
    }


def run_scalability_experiment(users_list, n_episodes=200):
    results = {'users': users_list, 'SAC': [], 'Greedy': [], 'All-Local': [], 'All-Edge': []}
    for n_users in users_list:
        print(f'\n=== Scalability: {n_users} users ===')
        env = MECEnvironment(num_users=n_users)
        agent = SACAgent(env.state_dim, env.action_dim)
        train_sac(env, agent, n_episodes=n_episodes, early_stop_patience=50)

        eval_env = MECEnvironment(num_users=n_users)
        eval_result = evaluate_agent(eval_env, agent)
        results['SAC'].append([eval_result['energy'], eval_result['latency'], eval_result['success']])

        for name in ['Greedy', 'All-Local', 'All-Edge']:
            r = run_baseline(MECEnvironment(num_users=n_users), strategy=name.lower().replace('-', '_'))
            results[name].append([r['energy'], r['latency'], r['success']])

    return results


def run_ablation(env):
    # SAC-Full
    agent_full = SACAgent(env.state_dim, env.action_dim)
    rw_full, metrics_full = train_sac(env, agent_full, n_episodes=300)

    # SAC-NoPriority
    env_np = MECEnvironment()
    for k in range(env_np.K):
        env_np.tasks[k]['priority'] = 1
    agent_np = SACAgent(env_np.state_dim, env_np.action_dim)
    rw_np, metrics_np = train_sac(env_np, agent_np, n_episodes=300)

    # SAC-NoChannel: real training, not simulated
    env_nc = MECEnvironmentNoChannel()
    for k in range(env_nc.K):
        env_nc.tasks[k]['priority'] = 1
    agent_nc = SACAgent(env_nc.state_dim, env_nc.action_dim)
    rw_nc, metrics_nc = train_sac(env_nc, agent_nc, n_episodes=300)

    return {
        'SAC-Full': {'energy': np.mean(metrics_full['energy'][-50:]),
                     'latency': np.mean(metrics_full['latency'][-50:])},
        'SAC-NoPriority': {'energy': np.mean(metrics_np['energy'][-50:]),
                           'latency': np.mean(metrics_np['latency'][-50:])},
        'SAC-NoChannel': {'energy': np.mean(metrics_nc['energy'][-50:]),
                          'latency': np.mean(metrics_nc['latency'][-50:])},
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--episodes', type=int, default=MAX_EPISODES)
    parser.add_argument('--scalability', action='store_true')
    parser.add_argument('--ablation', action='store_true')
    parser.add_argument('--ddpg', action='store_true')
    args = parser.parse_args()

    os.makedirs(DATA_DIR, exist_ok=True)
    print(f'Device: {DEVICE}')
    print(f'Data dir: {os.path.abspath(DATA_DIR)}')

    # --- Training ---
    print('\n=== Training SAC Agent ===')
    env = MECEnvironment()
    agent = SACAgent(env.state_dim, env.action_dim)
    rewards, metrics = train_sac(env, agent, n_episodes=args.episodes)

    print('Saving training data...')
    np.savez_compressed(os.path.join(DATA_DIR, 'training.npz'),
                        rewards=np.array(rewards),
                        energy=np.array(metrics['energy']),
                        latency=np.array(metrics['latency']),
                        success_rate=np.array(metrics['success_rate']))

    # --- Evaluation ---
    print('\n=== Evaluating SAC Agent ===')
    eval_env = MECEnvironment()
    sac_result = evaluate_agent(eval_env, agent)
    server_load = eval_env.server_load.copy()

    # --- Baselines ---
    print('Running baselines...')
    baseline_results = {'SAC (Ours)': sac_result}
    for name in ['Greedy', 'All-Local', 'All-Edge', 'Random']:
        baseline_results[name] = run_baseline(MECEnvironment(), strategy=name.lower().replace('-', '_'))

    # --- DDPG Comparison ---
    if args.ddpg:
        print('\n=== Training DDPG Agent ===')
        env_ddpg = MECEnvironment()
        agent_ddpg = DDPGAgent(env_ddpg.state_dim, env_ddpg.action_dim)
        rewards_ddpg, metrics_ddpg = train_ddpg(env_ddpg, agent_ddpg, n_episodes=args.episodes)
        eval_env_ddpg = MECEnvironment()
        ddpg_result = evaluate_agent(eval_env_ddpg, agent_ddpg)
        baseline_results['DDPG'] = ddpg_result

        np.savez_compressed(os.path.join(DATA_DIR, 'ddpg_training.npz'),
                            rewards=np.array(rewards_ddpg),
                            energy=np.array(metrics_ddpg['energy']),
                            latency=np.array(metrics_ddpg['latency']),
                            success_rate=np.array(metrics_ddpg['success_rate']))

    print('Saving baseline data...')
    baseline_dict = {}
    for name, r in baseline_results.items():
        for k, v in r.items():
            if not isinstance(v, np.ndarray):
                baseline_dict[f'{name}_{k}'] = np.array([v])
            else:
                baseline_dict[f'{name}_{k}'] = v
    baseline_dict['offloading_ratios'] = sac_result['offloading_ratios']
    baseline_dict['server_load'] = np.array(server_load)
    baseline_dict['method_names'] = np.array(list(baseline_results.keys()))
    np.savez_compressed(os.path.join(DATA_DIR, 'baselines.npz'), **baseline_dict)

    print('\nBaseline results:')
    for name, r in baseline_results.items():
        print(f'  {name}: energy={r["energy"]:.6f}, latency={r["latency"]:.3f}s, success={r["success"]:.2%}')

    # --- Scalability ---
    if args.scalability:
        print('\n=== Running Scalability Experiment ===')
        scal_results = run_scalability_experiment([4, 8, 12, 16, 20], n_episodes=200)
        scal_dict = {}
        for method in ['SAC', 'Greedy', 'All-Local', 'All-Edge']:
            scal_dict[method] = np.array(scal_results[method])
        scal_dict['users'] = np.array(scal_results['users'])
        np.savez_compressed(os.path.join(DATA_DIR, 'scalability.npz'), **scal_dict)

    # --- Ablation ---
    if args.ablation:
        print('\n=== Running Ablation Study ===')
        ablation_results = run_ablation(env)
        ablation_dict = {'variants': np.array(list(ablation_results.keys()))}
        ablation_dict['energies'] = np.array([ablation_results[v]['energy'] for v in ablation_dict['variants']])
        ablation_dict['latencies'] = np.array([ablation_results[v]['latency'] for v in ablation_dict['variants']])
        np.savez_compressed(os.path.join(DATA_DIR, 'ablation.npz'), **ablation_dict)
        print('Ablation results:')
        for v in ablation_dict['variants']:
            e = ablation_results[v]['energy']
            t = ablation_results[v]['latency']
            print(f'  {v}: energy={e:.6f}, latency={t:.3f}s')

    print(f'\nDone. All data saved to {os.path.abspath(DATA_DIR)}/')
    print('Best model saved to results/best_model.pth')


if __name__ == '__main__':
    main()
