"""
Experiment: Impact of Increasing Noise on HPCM Eta Estimation

Demonstrates how uniform background noise inflates the eta parameter
by pulling the global centroid and increasing mean squared distances.

Output:
- Panel 1: Grid of scatter plots showing eta-ball evolution
- Panel 2: Quantitative curves (eta, sqrt(eta), centroid shift vs noise %)
"""

import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from matplotlib.patches import Circle
import os
import sys

# sys.path.insert(0, '/mnt/project')
from hpcm import hpcm

OUTPUT_DIR = 'plots/noise_study'
os.makedirs(OUTPUT_DIR, exist_ok=True)


def setup_publication_style():
    """Configure matplotlib/seaborn for publication-quality figures."""
    plt.rcParams.update({
        'font.family': 'serif',
        'font.size': 9,
        'axes.titlesize': 10,
        'axes.labelsize': 9,
        'xtick.labelsize': 8,
        'ytick.labelsize': 8,
        'legend.fontsize': 8,
        'figure.dpi': 300,
        'savefig.dpi': 300,
        'savefig.bbox': 'tight',
        'savefig.pad_inches': 0.05,
        'axes.linewidth': 0.8,
        'grid.linewidth': 0.5,
        'lines.linewidth': 1.0,
        'lines.markersize': 4,
    })
    sns.set_palette("colorblind")


# Color palette matching compare_clustering_algorithms.py
PALETTE = [
    (0.12, 0.47, 0.71),  # blue
    (0.84, 0.37, 0.00),  # orange
    (0.17, 0.63, 0.17),  # green
    (0.84, 0.15, 0.16),  # red
]
NOISE_COLOR = (0.4, 0.4, 0.4)
ETA_CIRCLE_COLOR = (0.84, 0.15, 0.16)  # red
CENTER_COLOR = 'black'
TRUE_CENTER_COLOR = (0.17, 0.63, 0.17)  # green


def generate_cluster_with_noise(n_cluster=200, noise_fraction=0.0, 
                                 cluster_center=np.array([0.0, 0.0]),
                                 cluster_std=1.0, noise_range=(-8, 8), seed=42):
    """
    Generate a single Gaussian cluster with uniform background noise.
    """
    np.random.seed(seed)
    
    cluster = np.random.multivariate_normal(
        cluster_center, 
        (cluster_std**2) * np.eye(2), 
        n_cluster
    )
    
    n_noise = int(n_cluster * noise_fraction)
    if n_noise > 0:
        noise_x = np.random.uniform(noise_range[0], noise_range[1], n_noise)
        noise_y = np.random.uniform(noise_range[0], noise_range[1], n_noise)
        noise = np.column_stack([noise_x, noise_y])
        X = np.vstack([cluster, noise])
        labels = np.array([0]*n_cluster + [1]*n_noise)
    else:
        X = cluster
        labels = np.array([0]*n_cluster)
        
    return X, labels, n_noise


def run_noise_experiment(noise_fractions, n_cluster=200, cluster_std=1.0, 
                         noise_range=(-8, 8), seed=42):
    """
    Run HPCM at multiple noise levels and collect statistics.
    """
    true_center = np.array([0.0, 0.0])
    results = []
    
    for noise_frac in noise_fractions:
        X, labels, n_noise = generate_cluster_with_noise(
            n_cluster=n_cluster,
            noise_fraction=noise_frac,
            cluster_center=true_center,
            cluster_std=cluster_std,
            noise_range=noise_range,
            seed=seed
        )
        
        U, V = hpcm(X, c=1, t_max=10)
        eta = np.mean(np.sum((X - V[0])**2, axis=1))
        centroid_shift = np.linalg.norm(V[0] - true_center)
        
        cluster_mask = labels == 0
        noise_mask = labels == 1
        
        cluster_captured = U[0, cluster_mask].sum() if cluster_mask.any() else 0
        noise_captured = U[0, noise_mask].sum() if noise_mask.any() else 0
        
        results.append({
            'X': X,
            'labels': labels,
            'U': U,
            'V': V,
            'eta': eta,
            'noise_frac': noise_frac,
            'n_noise': n_noise,
            'n_cluster': n_cluster,
            'centroid_shift': centroid_shift,
            'cluster_captured': cluster_captured,
            'noise_captured': noise_captured,
            'true_center': true_center,
        })
    
    return results


def plot_scatter_individual(results, noise_range, output_dir, figsize=(2.5, 2.5)):
    """
    Create individual PDF for each noise level.
    """
    setup_publication_style()
    
    xlim = (noise_range[0] - 1, noise_range[1] + 1)
    ylim = (noise_range[0] - 1, noise_range[1] + 1)
    
    for res in results:
        fig, ax = plt.subplots(figsize=figsize)
        
        X = res['X']
        labels = res['labels']
        V = res['V']
        eta = res['eta']
        noise_frac = res['noise_frac']
        eta_radius = np.sqrt(eta)
        noise_pct = int(noise_frac * 100)
        
        # Plot cluster points
        cluster_mask = labels == 0
        ax.scatter(X[cluster_mask, 0], X[cluster_mask, 1],
                   c=[PALETTE[0]], s=12, alpha=0.7, edgecolors='none')
        
        # Plot noise points
        noise_mask = labels == 1
        if noise_mask.any():
            ax.scatter(X[noise_mask, 0], X[noise_mask, 1],
                       c=[NOISE_COLOR], s=12, alpha=0.5, edgecolors='none')
        
        # Plot eta-ball
        circle = Circle(V[0], eta_radius, fill=False,
                        edgecolor=ETA_CIRCLE_COLOR, linewidth=1.5,
                        linestyle='--', alpha=0.9)
        ax.add_patch(circle)
        
        # Plot computed center
        ax.scatter(V[0, 0], V[0, 1], c=CENTER_COLOR, marker='x', s=50,
                   linewidths=1.5, zorder=10)
        
        # Plot true center
        ax.scatter(0, 0, c=[TRUE_CENTER_COLOR], marker='+', s=50,
                   linewidths=1.5, zorder=10)
        
        ax.set_xlim(xlim)
        ax.set_ylim(ylim)
        ax.set_aspect('equal', adjustable='box')
        ax.grid(True, alpha=0.3, linewidth=0.5)
        ax.tick_params(direction='in')
        ax.set_xlabel('$x_1$')
        ax.set_ylabel('$x_2$')
        
        plt.tight_layout()
        
        save_path = os.path.join(output_dir, f'noise_eta_scatter_{noise_pct}pct.pdf')
        plt.savefig(save_path, format='pdf')
        print(f"Saved: {save_path}")
        plt.close(fig)


def plot_quantitative_individual(results, output_dir, figsize=(2.5, 2.0)):
    """
    Create individual PDFs for eta, sqrt(eta), and centroid shift vs noise %.
    """
    setup_publication_style()
    
    noise_pcts = [r['noise_frac'] * 100 for r in results]
    etas = [r['eta'] for r in results]
    sqrt_etas = [np.sqrt(r['eta']) for r in results]
    centroid_shifts = [r['centroid_shift'] for r in results]
    
    # Plot 1: eta vs noise
    fig, ax = plt.subplots(figsize=figsize)
    ax.plot(noise_pcts, etas, 'o-', color=PALETTE[0], linewidth=1.0, markersize=5)
    ax.set_xlabel('Noise (%)')
    ax.set_ylabel('$\\eta$')
    ax.grid(True, alpha=0.3, linewidth=0.5)
    ax.tick_params(direction='in')
    ax.axhline(etas[0], color=NOISE_COLOR, linestyle='--', alpha=0.7, linewidth=0.8)
    plt.tight_layout()
    save_path = os.path.join(output_dir, 'noise_eta_inflation.pdf')
    plt.savefig(save_path, format='pdf')
    print(f"Saved: {save_path}")
    plt.close(fig)
    
    # Plot 2: sqrt(eta) vs noise
    fig, ax = plt.subplots(figsize=figsize)
    ax.plot(noise_pcts, sqrt_etas, 's-', color=PALETTE[1], linewidth=1.0, markersize=5)
    ax.set_xlabel('Noise (%)')
    ax.set_ylabel('$\\sqrt{\\eta}$')
    ax.grid(True, alpha=0.3, linewidth=0.5)
    ax.tick_params(direction='in')
    ax.axhline(sqrt_etas[0], color=NOISE_COLOR, linestyle='--', alpha=0.7, linewidth=0.8)
    plt.tight_layout()
    save_path = os.path.join(output_dir, 'noise_eta_radius.pdf')
    plt.savefig(save_path, format='pdf')
    print(f"Saved: {save_path}")
    plt.close(fig)
    
    # Plot 3: centroid shift vs noise
    fig, ax = plt.subplots(figsize=figsize)
    ax.plot(noise_pcts, centroid_shifts, '^-', color=PALETTE[2], linewidth=1.0, markersize=5)
    ax.set_xlabel('Noise (%)')
    ax.set_ylabel('Centroid Shift')
    ax.grid(True, alpha=0.3, linewidth=0.5)
    ax.tick_params(direction='in')
    plt.tight_layout()
    save_path = os.path.join(output_dir, 'noise_centroid_shift.pdf')
    plt.savefig(save_path, format='pdf')
    print(f"Saved: {save_path}")
    plt.close(fig)


def print_summary_table(results):
    """Print tabular summary of results."""
    print("\n" + "="*80)
    print("NOISE IMPACT ON ETA ESTIMATION - SUMMARY")
    print("="*80)
    print(f"{'Noise %':>8} {'n_noise':>8} {'eta':>10} {'sqrt(eta)':>10} "
          f"{'Centroid Shift':>15} {'Cluster Cap':>12} {'Noise Cap':>10}")
    print("-"*80)
    
    for r in results:
        noise_pct = r['noise_frac'] * 100
        print(f"{noise_pct:>8.0f} {r['n_noise']:>8} {r['eta']:>10.2f} "
              f"{np.sqrt(r['eta']):>10.2f} {r['centroid_shift']:>15.3f} "
              f"{r['cluster_captured']:>12}/{r['n_cluster']} "
              f"{r['noise_captured']:>10}/{r['n_noise']}")
    
    print("="*80)


def main():
    noise_fractions = [0.0, 0.1, 0.2, 0.3, 0.4, 0.5]
    n_cluster = 200
    cluster_std = 1.0
    noise_range = (-8, 8)
    seed = 42
    
    print("Running noise impact experiment...")
    print(f"  Cluster: N={n_cluster}, std={cluster_std}, center=(0,0)")
    print(f"  Noise range: [{noise_range[0]}, {noise_range[1]}]")
    print(f"  Noise fractions: {noise_fractions}")
    
    results = run_noise_experiment(
        noise_fractions=noise_fractions,
        n_cluster=n_cluster,
        cluster_std=cluster_std,
        noise_range=noise_range,
        seed=seed
    )
    
    print_summary_table(results)
    
    plot_scatter_individual(results, noise_range, OUTPUT_DIR)
    plot_quantitative_individual(results, OUTPUT_DIR)
    
    print(f"\nOutputs saved to {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
