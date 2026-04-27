"""
Benchmark HPCM on UCI datasets with possibilistic evaluation metrics.

Metrics (5-metric set):
1. Coverage: fraction of points assigned to at least one cluster
2. Singleton rate: fraction of points with exactly one cluster assignment
3. Singleton accuracy: accuracy among singleton assignments
4. Penalized set accuracy: correctness with overlap penalty
5. Mean set size (conditional on coverage)
"""

import numpy as np
from scipy.optimize import linear_sum_assignment
from collections import defaultdict
import warnings

# Import local implementations
import sys
# sys.path.insert(0, '/mnt/project')
from hpcm import hpcm


# =============================================================================
# Dataset loading
# =============================================================================

def load_dataset(name):
    """
    Load dataset by name. Returns X (n x d), y (n,), feature_names, class_names.
    Uses ucimlrepo, sklearn, or openml.
    """
    # OpenML datasets
    if name in ['ecoli', 'glass', 'yeast']:
        return _load_from_openml(name)
    
    # Try ucimlrepo
    try:
        from ucimlrepo import fetch_ucirepo
        return _load_from_ucimlrepo(name)
    except ImportError:
        pass
    
    # Fallback to sklearn for iris/wine
    if name == 'iris':
        from sklearn.datasets import load_iris
        data = load_iris()
        return data.data, data.target, data.feature_names, data.target_names
    elif name == 'wine':
        from sklearn.datasets import load_wine
        data = load_wine()
        return data.data, data.target, data.feature_names, data.target_names
    else:
        raise ValueError(f"Dataset '{name}' not available")


def _load_from_ucimlrepo(name):
    """Load dataset from UCI ML repository."""
    from ucimlrepo import fetch_ucirepo
    
    # Map names to UCI repo IDs
    uci_ids = {
        'iris': 53,
        'wine': 109,
        'seeds': 236,
        'wine-quality-red': 186,
        'credit-g': 144,  # German Credit
    }
    
    if name not in uci_ids:
        raise ValueError(f"Unknown dataset: {name}")
    
    dataset = fetch_ucirepo(id=uci_ids[name])
    X = dataset.data.features.values.astype(float)
    
    # Handle target
    y_raw = dataset.data.targets.values.ravel()
    
    # Convert to integer labels if needed
    if y_raw.dtype == object or not np.issubdtype(y_raw.dtype, np.integer):
        unique_labels = np.unique(y_raw)
        label_map = {lbl: i for i, lbl in enumerate(unique_labels)}
        y = np.array([label_map[lbl] for lbl in y_raw])
        class_names = unique_labels.astype(str)
    else:
        y = y_raw.astype(int)
        # Ensure 0-indexed
        y = y - y.min()
        class_names = np.array([str(i) for i in range(y.max() + 1)])
    
    feature_names = list(dataset.data.features.columns)
    
    # Handle missing values: drop rows with NaN
    mask = ~np.any(np.isnan(X), axis=1)
    if mask.sum() < len(X):
        warnings.warn(f"Dropping {len(X) - mask.sum()} rows with missing values")
        X, y = X[mask], y[mask]
    
    return X, y, feature_names, class_names


def _load_from_openml(name):
    """Load dataset from OpenML."""
    from sklearn.datasets import fetch_openml
    
    # Map names to OpenML dataset names/IDs
    openml_map = {
        'ecoli': ('ecoli', None),           # 336 x 7, 8 classes (protein localization)
        'glass': ('glass', None),            # 214 x 9, 6 classes (glass identification)
        'yeast': ('yeast', None),            # 1484 x 8, 10 classes (protein localization)
    }
    
    if name not in openml_map:
        raise ValueError(f"Unknown OpenML dataset: {name}")
    
    openml_name, openml_id = openml_map[name]
    
    # Fetch dataset - use parser='liac-arff' to avoid categorical dtype issues
    data = fetch_openml(name=openml_name, version=1, as_frame=False, parser='liac-arff')
    
    X = data.data.astype(float)
    y_raw = data.target
    
    # Convert target to integer labels
    if y_raw.dtype == object or not np.issubdtype(y_raw.dtype, np.integer):
        unique_labels = np.unique(y_raw)
        label_map = {lbl: i for i, lbl in enumerate(unique_labels)}
        y = np.array([label_map[lbl] for lbl in y_raw])
        class_names = unique_labels.astype(str)
    else:
        y = y_raw.astype(int)
        # Ensure 0-indexed
        y = y - y.min()
        class_names = np.array([str(i) for i in range(y.max() + 1)])
    
    # Feature names
    if hasattr(data, 'feature_names') and data.feature_names is not None:
        feature_names = list(data.feature_names)
    else:
        feature_names = [f'feat_{i}' for i in range(X.shape[1])]
    
    # Handle missing values: drop rows with NaN
    mask = ~np.any(np.isnan(X), axis=1)
    if mask.sum() < len(X):
        warnings.warn(f"Dropping {len(X) - mask.sum()} rows with missing values")
        X, y = X[mask], y[mask]
    
    return X, y, feature_names, class_names


def preprocess(X, standardize=True):
    """Standardize features to zero mean and unit variance."""
    if standardize:
        mean = X.mean(axis=0)
        std = X.std(axis=0)
        std[std == 0] = 1  # Avoid division by zero
        return (X - mean) / std
    return X


# =============================================================================
# Label alignment (Hungarian algorithm)
# =============================================================================

def hungarian_match_hpcm(y_true, U, c):
    """
    Hungarian matching for HPCM using majority vote per cluster.
    U: (c, n) binary membership matrix
    Returns mapping: cluster_idx -> true_label
    """
    cost = np.zeros((c, c))
    for i in range(c):
        members = U[i] == 1
        if members.sum() > 0:
            for j in range(c):
                cost[j, i] = -np.sum(y_true[members] == j)
    
    row_ind, col_ind = linear_sum_assignment(cost)
    mapping = {col_ind[i]: row_ind[i] for i in range(c)}
    return mapping


# =============================================================================
# Possibilistic metrics (5-metric set)
# =============================================================================

def compute_hpcm_metrics(U, y_true, c, eps=1e-9):
    """
    Compute possibilistic metrics for HPCM output.
    
    U: (c, n) binary membership matrix
    y_true: (n,) true labels
    eps: small constant for penalized accuracy denominator
    
    Returns dict with 5 metrics.
    """
    n = len(y_true)
    
    # Get Hungarian matching
    mapping = hungarian_match_hpcm(y_true, U, c)
    
    # Compute set sizes and correctness for each point
    set_sizes = np.zeros(n, dtype=int)
    correct = np.zeros(n, dtype=bool)
    
    for k in range(n):
        assigned_clusters = np.where(U[:, k] == 1)[0]
        S_k = {mapping[i] for i in assigned_clusters}
        set_sizes[k] = len(S_k)
        correct[k] = y_true[k] in S_k
    
    # 1. Coverage: fraction with |S| >= 1
    covered = set_sizes >= 1
    coverage = np.mean(covered)
    
    # 2. Singleton rate: fraction with |S| == 1
    singleton = set_sizes == 1
    singleton_rate = np.mean(singleton)
    
    # 3. Singleton accuracy: accuracy among singletons
    if singleton.sum() > 0:
        acc_singleton = correct[singleton].sum() / singleton.sum()
    else:
        acc_singleton = np.nan
    
    # 4. Penalized set accuracy: sum over all points of 1[y in S] / (|S| + eps)
    acc_penalized = np.mean(correct / (set_sizes + eps))
    
    # 5. Mean set size conditional on coverage
    if covered.sum() > 0:
        mean_set_size_cov = set_sizes[covered].sum() / covered.sum()
    else:
        mean_set_size_cov = np.nan
    
    return {
        'coverage': coverage,
        'singleton_rate': singleton_rate,
        'acc_singleton': acc_singleton,
        'acc_penalized': acc_penalized,
        'mean_set_size_cov': mean_set_size_cov,
    }


# =============================================================================
# Run experiments
# =============================================================================

def run_hpcm_single(X, c, t_max=100, random_state=None):
    """Run HPCM with optional random initialization via data shuffling."""
    if random_state is not None:
        np.random.seed(random_state)
        perm = np.random.permutation(len(X))
        X_shuffled = X[perm]
        U, V = hpcm(X_shuffled, c, t_max=t_max, eta=None)
        # Unshuffle U
        inv_perm = np.argsort(perm)
        U = U[:, inv_perm]
    else:
        U, V = hpcm(X, c, t_max=t_max, eta=None)
    
    return U, V


def run_experiment(dataset_name, n_seeds=10, t_max_hpcm=100):
    """Run HPCM on a dataset with multiple seeds."""
    print(f"\n{'='*60}")
    print(f"Dataset: {dataset_name}")
    print(f"{'='*60}")
    
    # Load and preprocess
    X, y_true, feat_names, class_names = load_dataset(dataset_name)
    X = preprocess(X, standardize=True)
    n, d = X.shape
    c = len(np.unique(y_true))
    
    print(f"n={n}, d={d}, c={c}")
    print(f"Class distribution: {np.bincount(y_true)}")
    
    # Storage for results
    hpcm_results = defaultdict(list)
    
    for seed in range(n_seeds):
        U, V = run_hpcm_single(X, c, t_max=t_max_hpcm, random_state=seed)
        metrics = compute_hpcm_metrics(U, y_true, c)
        for k, v in metrics.items():
            hpcm_results[k].append(v)
    
    return {
        'dataset': dataset_name,
        'n': n, 'd': d, 'c': c,
        'hpcm': {k: (np.nanmean(v), np.nanstd(v)) for k, v in hpcm_results.items()},
    }


def format_results(results_list):
    """Format results as a table."""
    print("\n" + "="*110)
    print("HPCM RESULTS (mean ± std over seeds)")
    print("="*110)
    
    # Header
    metrics = ['coverage', 'singleton_rate', 'acc_singleton', 'acc_penalized', 'mean_set_size_cov']
    metric_labels = ['Coverage', 'Sing.Rate', 'Acc_sing', 'Acc_pen', '|S|_cov']
    header = f"{'Dataset':<18} " + " ".join([f"{m:<14}" for m in metric_labels])
    print(header)
    print("-"*110)
    
    for res in results_list:
        ds = res['dataset']
        vals = []
        for m in metrics:
            mean, std = res['hpcm'].get(m, (np.nan, np.nan))
            vals.append(f"{mean:.3f}±{std:.3f}")
        print(f"{ds:<18} " + " ".join([f"{v:<14}" for v in vals]))
    
    print("="*110)


# =============================================================================
# Main
# =============================================================================

if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description='HPCM UCI Benchmark')
    parser.add_argument('--datasets', nargs='+', 
                        default=['iris', 'wine', 'glass', 'ecoli', 'yeast'],
                        help='Datasets to run')
    parser.add_argument('--n_seeds', type=int, default=10, help='Number of random seeds')
    parser.add_argument('--t_max', type=int, default=100, help='Max iterations for HPCM')
    parser.add_argument('--test', action='store_true', help='Run small test only')
    args = parser.parse_args()
    
    if args.test:
        # Quick test with sklearn's iris
        print("Running small test on iris...")
        from sklearn.datasets import load_iris
        data = load_iris()
        X, y = data.data, data.target
        X = preprocess(X)
        c = 3
        
        # Single HPCM run
        U, V = run_hpcm_single(X, c, t_max=10, random_state=42)
        metrics = compute_hpcm_metrics(U, y, c)
        print(f"HPCM test:")
        print(f"  coverage={metrics['coverage']:.3f}")
        print(f"  singleton_rate={metrics['singleton_rate']:.3f}")
        print(f"  acc_singleton={metrics['acc_singleton']:.3f}")
        print(f"  acc_penalized={metrics['acc_penalized']:.3f}")
        print(f"  mean_set_size_cov={metrics['mean_set_size_cov']:.3f}")
        
        print("\nTest passed. Run without --test for full experiments.")
    else:
        results = []
        for ds in args.datasets:
            try:
                res = run_experiment(ds, n_seeds=args.n_seeds, t_max_hpcm=args.t_max)
                results.append(res)
            except Exception as e:
                print(f"Error on {ds}: {e}")
        
        if results:
            format_results(results)
