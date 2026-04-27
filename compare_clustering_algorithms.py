"""
Comparison of clustering algorithms on well-separated 2D blobs.
Algorithms: HPCM, PCM, FCM, HCM, Single Linkage, Ward

For journal publication - generates PDF figures.
"""

import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.datasets import make_blobs
from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score
from scipy.stats import entropy

# Import algorithms from project
import sys
# sys.path.insert(0, '/mnt/project')

from hpcm import hpcm
from pcm_vanilla import pcm_vanilla
from fcm_baseline import fcm as fcm_baseline, defuzzify as fcm_defuzzify
from hcm_baseline import hcm
from single_linkage_baseline import single_linkage
from ward_baseline import ward


def variation_of_information(labels_true, labels_pred):
    """
    Compute Variation of Information (VI) between two clusterings.
    VI = H(U) + H(V) - 2*I(U,V)
    Lower is better (0 = identical).
    """
    n = len(labels_true)
    
    # Contingency table
    classes_true = np.unique(labels_true)
    classes_pred = np.unique(labels_pred)
    
    # Compute joint and marginal distributions
    p_true = np.array([np.sum(labels_true == c) / n for c in classes_true])
    p_pred = np.array([np.sum(labels_pred == c) / n for c in classes_pred])
    
    # Entropy of each clustering
    H_true = entropy(p_true, base=2) if len(p_true) > 0 else 0
    H_pred = entropy(p_pred, base=2) if len(p_pred) > 0 else 0
    
    # Mutual information
    mi = 0.0
    for i, c_true in enumerate(classes_true):
        for j, c_pred in enumerate(classes_pred):
            p_joint = np.sum((labels_true == c_true) & (labels_pred == c_pred)) / n
            if p_joint > 0:
                mi += p_joint * np.log2(p_joint / (p_true[i] * p_pred[j]))
    
    return H_true + H_pred - 2 * mi


def hpcm_to_labels(U):
    """
    Convert HPCM membership matrix to labels.
    Handles: multi-membership (assign to first), no membership (label -1 for noise).
    """
    n = U.shape[1]
    labels = np.full(n, -1, dtype=int)
    
    for k in range(n):
        memberships = U[:, k]
        if memberships.sum() > 0:
            # Assign to first cluster with membership
            labels[k] = np.argmax(memberships)
    
    return labels


def pcm_to_labels(U, threshold=0.5):
    """
    Convert soft PCM membership to hard labels.
    Points with max membership < threshold are noise (-1).
    """
    max_membership = U.max(axis=0)
    labels = np.argmax(U, axis=0)
    labels[max_membership < threshold] = -1
    return labels


def generate_well_separated_blobs(n_samples=300, random_state=42):
    """Generate three well-separated 2D Gaussian blobs."""
    centers = np.array([
        [0, 0],
        [6, 0],
        [3, 5.2]  # forms equilateral-ish triangle
    ])
    X, y = make_blobs(
        n_samples=n_samples,
        centers=centers,
        cluster_std=0.8,
        random_state=random_state
    )
    return X, y


def run_all_algorithms(X, y_true, c=3, random_state=42):
    """Run all clustering algorithms and return results."""
    results = {}
    
    # 1. HPCM
    U_hpcm, V_hpcm = hpcm(X, c=c, t_max=20)
    labels_hpcm = hpcm_to_labels(U_hpcm)
    results['HPCM'] = {
        'labels': labels_hpcm,
        'centers': V_hpcm,
        'membership': U_hpcm
    }
    
    # 2. PCM (vanilla)
    U_pcm, V_pcm, eta_pcm = pcm_vanilla(X, c=c, m=2, K=1.0, random_state=random_state)
    labels_pcm = pcm_to_labels(U_pcm, threshold=0.5)
    results['PCM'] = {
        'labels': labels_pcm,
        'centers': V_pcm,
        'membership': U_pcm
    }
    
    # 3. FCM
    U_fcm, V_fcm, _ = fcm_baseline(X, c=c, m=2.0, random_state=random_state)
    labels_fcm = fcm_defuzzify(U_fcm)
    results['FCM'] = {
        'labels': labels_fcm,
        'centers': V_fcm,
        'membership': U_fcm
    }
    
    # 4. HCM (K-Means)
    labels_hcm, V_hcm, _ = hcm(X, c=c, random_state=random_state)
    results['HCM'] = {
        'labels': labels_hcm,
        'centers': V_hcm,
        'membership': None
    }
    
    # 5. Single Linkage
    labels_sl, _ = single_linkage(X, n_clusters=c)
    results['Single Linkage'] = {
        'labels': labels_sl,
        'centers': None,
        'membership': None
    }
    
    # 6. Ward
    labels_ward, _ = ward(X, n_clusters=c)
    results['Ward'] = {
        'labels': labels_ward,
        'centers': None,
        'membership': None
    }
    
    return results


def compute_metrics(y_true, results):
    """Compute ARI, NMI, VI for each algorithm."""
    metrics = {}
    
    for name, res in results.items():
        labels = res['labels']
        
        # For metrics, treat noise (-1) as its own cluster
        labels_eval = labels.copy()
        if -1 in labels_eval:
            labels_eval[labels_eval == -1] = labels_eval.max() + 1
        
        ari = adjusted_rand_score(y_true, labels_eval)
        nmi = normalized_mutual_info_score(y_true, labels_eval)
        vi = variation_of_information(y_true, labels_eval)
        
        metrics[name] = {'ARI': ari, 'NMI': nmi, 'VI': vi}
    
    return metrics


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


def plot_clustering_results(X, y_true, results, metrics, save_path='clustering_comparison.pdf'):
    """
    Create publication-quality figure showing clustering results.
    2 rows x 4 cols: Ground Truth + 6 algorithms + metrics table
    """
    setup_publication_style()
    
    fig = plt.figure(figsize=(7.5, 4.5))  # ~column width for journal
    
    # Create grid: 2 rows, 4 columns
    gs = fig.add_gridspec(2, 4, hspace=0.35, wspace=0.25)
    
    # Darker color palette for clusters
    palette = [
        (0.12, 0.47, 0.71),  # blue
        (0.84, 0.37, 0.00),  # orange
        (0.17, 0.63, 0.17),  # green
        (0.84, 0.15, 0.16),  # red
    ]
    noise_color = (0.4, 0.4, 0.4)  # darker gray for noise
    
    def get_colors(labels):
        """Map labels to colors, handling noise."""
        colors = []
        for l in labels:
            if l == -1:
                colors.append(noise_color)
            else:
                colors.append(palette[l % len(palette)])
        return colors
    
    # Plot order
    plot_configs = [
        ('Ground Truth', y_true),
        ('HPCM', results['HPCM']['labels']),
        ('PCM', results['PCM']['labels']),
        ('FCM', results['FCM']['labels']),
        ('HCM', results['HCM']['labels']),
        ('Single Linkage', results['Single Linkage']['labels']),
        ('Ward', results['Ward']['labels']),
    ]
    
    # Plot each algorithm
    for idx, (title, labels) in enumerate(plot_configs):
        row, col = divmod(idx, 4)
        ax = fig.add_subplot(gs[row, col])
        
        colors = get_colors(labels)
        ax.scatter(X[:, 0], X[:, 1], c=colors, s=12, alpha=0.7, edgecolors='none')
        
        # Plot centers if available
        if title != 'Ground Truth' and title in results:
            centers = results[title].get('centers')
            if centers is not None:
                ax.scatter(centers[:, 0], centers[:, 1], 
                          c='black', marker='x', s=50, linewidths=1.5, zorder=5)
        
        ax.set_title(title, fontweight='bold')
        ax.set_xlabel('$x_1$')
        ax.set_ylabel('$x_2$')
        ax.set_aspect('equal', adjustable='box')
        ax.grid(True, alpha=0.3, linewidth=0.5)
        
        # Clean tick labels
        ax.tick_params(direction='in')
    
    plt.savefig(save_path, format='pdf')
    plt.close()
    print(f"Saved: {save_path}")


def plot_individual_panels(X, y_true, results, metrics, prefix='cluster'):
    """
    Create individual panels for each algorithm (alternative layout).
    """
    setup_publication_style()
    
    palette = [
        (0.12, 0.47, 0.71),  # blue
        (0.84, 0.37, 0.00),  # orange
        (0.17, 0.63, 0.17),  # green
        (0.84, 0.15, 0.16),  # red
    ]
    noise_color = (0.4, 0.4, 0.4)
    
    def get_colors(labels):
        return [noise_color if l == -1 else palette[l % len(palette)] for l in labels]
    
    algorithms = ['Ground Truth', 'HPCM', 'PCM', 'FCM', 'HCM', 'Single Linkage', 'Ward']
    
    for alg in algorithms:
        fig, ax = plt.subplots(figsize=(2.5, 2.5))
        
        if alg == 'Ground Truth':
            labels = y_true
            subtitle = ''
        else:
            labels = results[alg]['labels']
            m = metrics[alg]
            subtitle = f"ARI={m['ARI']:.2f}"
        
        colors = get_colors(labels)
        ax.scatter(X[:, 0], X[:, 1], c=colors, s=15, alpha=0.7, edgecolors='none')
        
        if alg != 'Ground Truth' and results[alg].get('centers') is not None:
            centers = results[alg]['centers']
            ax.scatter(centers[:, 0], centers[:, 1], 
                      c='black', marker='x', s=60, linewidths=2, zorder=5)
        
        title = f"{alg}\n{subtitle}" if subtitle else alg
        # ax.set_title(title, fontweight='bold')
        ax.set_xlabel('$x_1$')
        ax.set_ylabel('$x_2$')
        ax.set_aspect('equal', adjustable='box')
        ax.grid(True, alpha=0.3, linewidth=0.5)
        ax.tick_params(direction='in')
        
        fname = f"{prefix}_{alg.lower().replace(' ', '_')}.pdf"
        plt.savefig(fname, format='pdf')
        plt.close()
        print(f"Saved: {fname}")


def print_metrics_table(metrics):
    """Print formatted metrics table to console."""
    print("\n" + "=" * 55)
    print(f"{'Algorithm':<15} {'ARI':>10} {'NMI':>10} {'VI':>10}")
    print("=" * 55)
    for alg in ['HPCM', 'PCM', 'FCM', 'HCM', 'Single Linkage', 'Ward']:
        m = metrics[alg]
        print(f"{alg:<15} {m['ARI']:>10.4f} {m['NMI']:>10.4f} {m['VI']:>10.4f}")
    print("=" * 55)
    print("ARI, NMI: higher is better | VI: lower is better")


def main():
    # Generate data
    np.random.seed(42)
    X, y_true = generate_well_separated_blobs(n_samples=300, random_state=42)
    
    print(f"Data: {X.shape[0]} points, {len(np.unique(y_true))} clusters")
    
    # Run algorithms
    results = run_all_algorithms(X, y_true, c=3, random_state=42)
    
    # Compute metrics
    metrics = compute_metrics(y_true, results)
    
    # Print results
    print_metrics_table(metrics)
    
    # Generate figures
    # plot_clustering_results(X, y_true, results, metrics, 
    #                        save_path='clustering_comparison.pdf')
    
    # Optional: individual panels
    plot_individual_panels(X, y_true, results, metrics)


if __name__ == "__main__":
    main()
