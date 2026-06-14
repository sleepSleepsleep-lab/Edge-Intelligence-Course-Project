import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker
import matplotlib.font_manager as fm
import numpy as np
import os
from config import *

# Detect available fonts, fallback if Times New Roman missing
_ava_fonts = {f.name for f in fm.fontManager.ttflist}
if 'Times New Roman' in _ava_fonts:
    _SERIF_FONT = 'Times New Roman'
else:
    _SERIF_FONT = 'DejaVu Serif'

plt.rcParams.update({
    'font.family': 'serif',
    'font.serif': [_SERIF_FONT, 'DejaVu Serif', 'Liberation Serif'],
    'mathtext.fontset': 'stix',
    'axes.unicode_minus': False,
    'figure.dpi': DPI,
    'savefig.dpi': DPI,
    'savefig.bbox': 'tight',
    'savefig.pad_inches': 0.05,
})

COLOR_MAP = [COLORS['green'], COLORS['red'], COLORS['teal'], COLORS['gold'], COLORS['purple']]


def save_fig(fig, filename):
    """Save figure to filename. Creates parent directories if needed."""
    d = os.path.dirname(filename)
    if d:
        os.makedirs(d, exist_ok=True)
    fig.savefig(filename, dpi=DPI, bbox_inches='tight', facecolor='white', edgecolor='none')
    plt.close(fig)


def plot_reward_curves(rewards_dict, title='Training Reward Curves', filename='reward_curves.png', smooth=10):
    fig, ax = plt.subplots(figsize=(8, 5))
    for idx, (name, rewards) in enumerate(rewards_dict.items()):
        rewards = np.array(rewards)
        if smooth > 1 and len(rewards) > smooth:
            kernel = np.ones(smooth) / smooth
            smoothed = np.convolve(rewards, kernel, mode='valid')
            x = np.arange(len(smoothed))
        else:
            x = np.arange(len(rewards))
            smoothed = rewards
        ax.plot(x, smoothed, color=COLOR_MAP[idx % len(COLOR_MAP)], linewidth=1.5, label=name, alpha=0.9)

    ax.set_xlabel('Episode', fontsize=13)
    ax.set_ylabel('Average Reward', fontsize=13)
    ax.set_title(title, fontsize=14, fontweight='bold')
    ax.legend(fontsize=11, framealpha=0.9, loc='lower right')
    ax.grid(True, alpha=0.3, linestyle='--')
    ax.tick_params(labelsize=11)
    save_fig(fig, filename)


def plot_convergence_metrics(metrics, filename='convergence.png'):
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.5))

    titles = ['Average Energy Consumption (kJ)', 'Average Task Completion Time (s)', 'Task Success Rate']
    keys = ['energy', 'latency', 'success_rate']
    ylabels = ['Energy (kJ)', 'Time (s)', 'Success Rate']

    for i, (ax, key, title, yl) in enumerate(zip(axes, keys, titles, ylabels)):
        values = np.array(metrics[key])
        episodes = np.arange(len(values))
        ax.plot(episodes, values, color=COLOR_MAP[i], linewidth=1.5, alpha=0.9)
        ax.set_xlabel('Episode', fontsize=11)
        ax.set_ylabel(yl, fontsize=11)
        ax.set_title(title, fontsize=12, fontweight='bold')
        ax.grid(True, alpha=0.3, linestyle='--')
        ax.tick_params(labelsize=10)

    fig.tight_layout()
    save_fig(fig, filename)


def plot_baseline_comparison(results, filename='baseline_comparison.png'):
    methods = list(results.keys())
    x = np.arange(len(methods))
    width = 0.25

    fig, ax = plt.subplots(figsize=(10, 5.5))

    m_labels = {'energy': 'Energy (kJ)', 'latency': 'Latency (s)', 'success': 'Success Rate'}
    nc = len(m_labels)

    for i, (metric, label) in enumerate(m_labels.items()):
        values = [results[m][metric] for m in methods]
        ax.bar(x + i * width - width * (nc - 1) / 2, values, width,
               color=COLOR_MAP[i], label=label, alpha=0.88, edgecolor='white', linewidth=0.5)

    ax.set_xticks(x)
    ax.set_xticklabels(methods, fontsize=11)
    ax.set_ylabel('Value', fontsize=13)
    ax.set_title('Performance Comparison of Offloading Strategies', fontsize=14, fontweight='bold')
    ax.legend(fontsize=10, framealpha=0.9)
    ax.grid(True, alpha=0.3, axis='y', linestyle='--')
    ax.tick_params(labelsize=10)
    save_fig(fig, filename)


def plot_offloading_heatmap(offloading_ratios, n_users, n_servers, filename='offloading_heatmap.png'):
    fig, ax = plt.subplots(figsize=(8, 6))
    im = ax.imshow(offloading_ratios, cmap='YlGnBu', aspect='auto', vmin=0, vmax=1)

    for i in range(n_users):
        for j in range(n_servers):
            ax.text(j, i, f'{offloading_ratios[i, j]:.2f}',
                    ha='center', va='center', fontsize=9,
                    color='white' if offloading_ratios[i, j] > 0.5 else 'black')

    ax.set_xticks(np.arange(n_servers))
    ax.set_yticks(np.arange(n_users))
    ax.set_xticklabels([f'ES-{j+1}' for j in range(n_servers)], fontsize=11)
    ax.set_yticklabels([f'U-{i+1}' for i in range(n_users)], fontsize=11)
    ax.set_xlabel('Edge Server', fontsize=12)
    ax.set_ylabel('Mobile User', fontsize=12)
    ax.set_title('Task Offloading Ratio Distribution', fontsize=14, fontweight='bold')
    cbar = fig.colorbar(im, ax=ax, shrink=0.85)
    cbar.set_label('Offloading Ratio', fontsize=11)
    save_fig(fig, filename)


def plot_server_load(loads, filename='server_load.png'):
    fig, ax = plt.subplots(figsize=(7, 5))
    servers = [f'ES-{i+1}' for i in range(len(loads))]
    ax.bar(servers, np.array(loads) / 1e9,
           color=[COLOR_MAP[i % len(COLOR_MAP)] for i in range(len(loads))],
           alpha=0.85, edgecolor='white', linewidth=0.8)
    ax.set_ylabel('Computational Load (G cycles)', fontsize=12)
    ax.set_title('Edge Server Load Distribution', fontsize=14, fontweight='bold')
    ax.grid(True, alpha=0.3, axis='y', linestyle='--')
    ax.tick_params(labelsize=11)
    save_fig(fig, filename)


def plot_ablation_study(ablations, filename='ablation.png'):
    variants = list(ablations.keys())
    x = np.arange(len(variants))
    width = 0.35

    fig, ax1 = plt.subplots(figsize=(8, 5))
    ax2 = ax1.twinx()

    energies = [ablations[v]['energy'] for v in variants]
    latencies = [ablations[v]['latency'] for v in variants]

    ax1.bar(x - width / 2, energies, width, color=COLOR_MAP[0], alpha=0.85, label='Energy (kJ)')
    ax2.bar(x + width / 2, latencies, width, color=COLOR_MAP[1], alpha=0.85, label='Latency (s)')

    ax1.set_ylabel('Energy (kJ)', fontsize=12, color=COLORS['green'])
    ax2.set_ylabel('Latency (s)', fontsize=12, color=COLORS['red'])
    ax1.tick_params(axis='y', labelcolor=COLORS['green'])
    ax2.tick_params(axis='y', labelcolor=COLORS['red'])

    ax1.set_xticks(x)
    ax1.set_xticklabels(variants, fontsize=11)
    ax1.set_title('Ablation Study: Component Contribution', fontsize=14, fontweight='bold')

    lines1, labels1 = ax1.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    ax1.legend(lines1 + lines2, labels1 + labels2, loc='upper right', fontsize=10)
    save_fig(fig, filename)


def plot_scalability(users_list, results, filename='scalability.png'):
    titles = ['Energy vs. Number of Users', 'Latency vs. Number of Users', 'Success Rate vs. Number of Users']
    ylabels = ['Energy (kJ)', 'Latency (s)', 'Success Rate']

    fig, axes = plt.subplots(1, 3, figsize=(14, 4.5))
    for i, (ax, title, yl) in enumerate(zip(axes, titles, ylabels)):
        for j, (method, data) in enumerate(results.items()):
            ax.plot(users_list, [d[i] for d in data], 'o-', color=COLOR_MAP[j % len(COLOR_MAP)],
                    linewidth=1.8, markersize=6, alpha=0.9, label=method)
        ax.set_xlabel('Number of Users', fontsize=11)
        ax.set_ylabel(yl, fontsize=11)
        ax.set_title(title, fontsize=12, fontweight='bold')
        ax.grid(True, alpha=0.3, linestyle='--')
        ax.legend(fontsize=9)
        ax.tick_params(labelsize=10)

    fig.tight_layout()
    save_fig(fig, filename)


def plot_system_model_diagram(filename='system_model.png'):
    fig, ax = plt.subplots(figsize=(10, 6))
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 6)
    ax.axis('off')
    ax.set_facecolor('#FAFAFA')

    cloud = plt.Rectangle((3.5, 4.5), 3, 1.2, fill=True, facecolor=COLORS['purple'], alpha=0.2,
                          edgecolor=COLORS['purple'], linewidth=2, linestyle='--')
    ax.add_patch(cloud)
    ax.text(5, 5.1, 'Cloud Center', ha='center', va='center', fontsize=14, fontweight='bold', color=COLORS['purple'])
    ax.text(5, 4.7, 'Global Aggregation & Training', ha='center', va='center', fontsize=9, color='#666666')

    es_colors = [COLORS['green'], COLORS['teal'], COLORS['gold']]
    for i in range(3):
        es = plt.Rectangle((1.0 + i * 2.8, 2.8), 2.2, 1.2, fill=True, facecolor=es_colors[i], alpha=0.15,
                           edgecolor=es_colors[i], linewidth=2)
        ax.add_patch(es)
        ax.text(2.1 + i * 2.8, 3.4, f'Edge Server {i + 1}', ha='center', va='center', fontsize=12,
                fontweight='bold', color=es_colors[i])
        ax.text(2.1 + i * 2.8, 3.0, f'f = {F_EDGE[i] / 1e9:.0f} GHz', ha='center', va='center', fontsize=9, color='#666666')

    user_colors = [COLORS['red'], COLORS['green'], COLORS['teal'], COLORS['gold']]
    for i in range(4):
        user = plt.Circle((1.5 + i * 2.2, 1.0), 0.4, fill=True, facecolor=user_colors[i], alpha=0.25,
                          edgecolor=user_colors[i], linewidth=2)
        ax.add_patch(user)
        ax.text(1.5 + i * 2.2, 1.0, f'M{i + 1}', ha='center', va='center', fontsize=11,
                fontweight='bold', color=user_colors[i])

    for i in range(4):
        for j in range(3):
            ax.annotate('', xy=(2.1 + j * 2.8, 2.78), xytext=(1.5 + i * 2.2, 1.45),
                        arrowprops=dict(arrowstyle='->', color='#AAAAAA', lw=0.8, alpha=0.5))

    for j in range(3):
        ax.annotate('', xy=(5.0, 4.48), xytext=(2.1 + j * 2.8, 4.0),
                    arrowprops=dict(arrowstyle='->', color=COLORS['purple'], lw=1.2, alpha=0.6))

    ax.text(5, 6.2, 'System Architecture: Cloud-Edge-End Collaborative MEC',
            ha='center', fontsize=16, fontweight='bold')
    save_fig(fig, filename)
