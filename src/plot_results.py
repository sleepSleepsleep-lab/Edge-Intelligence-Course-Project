import numpy as np
import os
import sys
import argparse

from config import *
from visualization import (
    plot_system_model_diagram,
    plot_reward_curves,
    plot_convergence_metrics,
    plot_baseline_comparison,
    plot_offloading_heatmap,
    plot_server_load,
    plot_scalability,
    plot_ablation_study,
)

DATA_DIR = 'results'
OUT_DIR = os.path.join('..', 'latex', 'figure')


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--data-dir', default=DATA_DIR)
    parser.add_argument('--out-dir', default=OUT_DIR)
    args = parser.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    print(f'Data dir: {os.path.abspath(args.data_dir)}')
    print(f'Output dir: {os.path.abspath(args.out_dir)}')

    # Figure 1: System model diagram (no data needed)
    print('\n[1/7] Generating system model diagram...')
    plot_system_model_diagram(filename=os.path.join(args.out_dir, 'system_model.png'))

    # --- Training data ---
    training_path = os.path.join(args.data_dir, 'training.npz')
    if os.path.exists(training_path):
        print('[2/7] Generating training curves...')
        data = np.load(training_path)
        rewards = data['rewards']
        metrics = {
            'energy': data['energy'],
            'latency': data['latency'],
            'success_rate': data['success_rate'],
        }
        data.close()

        plot_reward_curves(
            {'SAC': rewards},
            filename=os.path.join(args.out_dir, 'reward_curves.png'),
        )
        plot_convergence_metrics(
            metrics,
            filename=os.path.join(args.out_dir, 'convergence.png'),
        )
    else:
        print(f'[2/7] SKIP: {training_path} not found. Run train.py first.')

    # --- Baseline data ---
    baselines_path = os.path.join(args.data_dir, 'baselines.npz')
    if os.path.exists(baselines_path):
        print('[3/7] Generating baseline comparison...')
        data = np.load(baselines_path, allow_pickle=True)
        method_names = data['method_names']
        results = {}
        for name in method_names:
            results[str(name)] = {
                'energy': float(data[f'{name}_energy']),
                'latency': float(data[f'{name}_latency']),
                'success': float(data[f'{name}_success']),
            }

        plot_baseline_comparison(
            results,
            filename=os.path.join(args.out_dir, 'baseline_comparison.png'),
        )

        # Offloading heatmap
        if 'offloading_ratios' in data:
            ratios = data['offloading_ratios']
            print('[4/7] Generating offloading heatmap...')
            plot_offloading_heatmap(
                ratios, ratios.shape[0], ratios.shape[1],
                filename=os.path.join(args.out_dir, 'offloading_heatmap.png'),
            )

        # Server load
        if 'server_load' in data:
            print('[5/7] Generating server load chart...')
            plot_server_load(
                data['server_load'],
                filename=os.path.join(args.out_dir, 'server_load.png'),
            )

        data.close()
    else:
        print(f'[3/7] SKIP: {baselines_path} not found.')

    # --- Scalability data ---
    scalability_path = os.path.join(args.data_dir, 'scalability.npz')
    if os.path.exists(scalability_path):
        print('[6/7] Generating scalability curves...')
        data = np.load(scalability_path, allow_pickle=True)
        users_list = data['users'].tolist()
        results = {}
        for method in ['SAC', 'Greedy', 'All-Local', 'All-Edge']:
            if method in data:
                results[method] = data[method].tolist()
        data.close()

        if results:
            plot_scalability(
                users_list, results,
                filename=os.path.join(args.out_dir, 'scalability.png'),
            )
    else:
        print(f'[6/7] SKIP: {scalability_path} not found. Run with --scalability.')

    # --- Ablation data ---
    ablation_path = os.path.join(args.data_dir, 'ablation.npz')
    if os.path.exists(ablation_path):
        print('[7/7] Generating ablation study chart...')
        data = np.load(ablation_path, allow_pickle=True)
        variants = data['variants']
        energies = data['energies']
        latencies = data['latencies']

        ablations = {}
        for i, v in enumerate(variants):
            ablations[str(v)] = {
                'energy': float(energies[i]),
                'latency': float(latencies[i]),
            }
        data.close()

        plot_ablation_study(
            ablations,
            filename=os.path.join(args.out_dir, 'ablation.png'),
        )
    else:
        print(f'[7/7] SKIP: {ablation_path} not found. Run with --ablation.')

    print(f'\nDone. Figures saved to {os.path.abspath(args.out_dir)}/')


if __name__ == '__main__':
    main()
