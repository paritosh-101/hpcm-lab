"""
Run HCM (Lloyd's algorithm) on the same datasets used in Table II of the
HPCM Empirical Study paper, with the same preprocessing and same number of
clusters, and report Hungarian-matched accuracy.

This is meant as the "HCM Acc" reference column for Table II.
"""

import numpy as np
from scipy.optimize import linear_sum_assignment

from hcm_baseline import hcm
from run_uci_hpcm_benchmark import load_dataset, preprocess


def load_dataset_safe(name):
    """Like load_dataset, but use sklearn directly for iris/wine to avoid
    network calls through ucimlrepo (which the HPCM benchmark also falls
    back to when offline)."""
    if name == "iris":
        from sklearn.datasets import load_iris
        d = load_iris()
        return d.data, d.target, d.feature_names, d.target_names
    if name == "wine":
        from sklearn.datasets import load_wine
        d = load_wine()
        return d.data, d.target, d.feature_names, d.target_names
    return load_dataset(name)


def hungarian_accuracy(y_true, y_pred, c):
    """Compute clustering accuracy after optimal label permutation."""
    cost = np.zeros((c, c), dtype=int)
    for i in range(c):
        for j in range(c):
            cost[i, j] = -np.sum((y_true == i) & (y_pred == j))
    row_ind, col_ind = linear_sum_assignment(cost)
    mapping = {col_ind[k]: row_ind[k] for k in range(c)}
    y_aligned = np.array([mapping[p] for p in y_pred])
    return np.mean(y_aligned == y_true)


def run_hcm_dataset(name, n_seeds=10, max_iter=100):
    X, y_true, _, _ = load_dataset_safe(name)
    X = preprocess(X, standardize=True)
    n, d = X.shape
    c = len(np.unique(y_true))

    accs = []
    iters_list = []
    for seed in range(n_seeds):
        labels, _, iters = hcm(X, c=c, max_iter=max_iter, random_state=seed)
        accs.append(hungarian_accuracy(y_true, labels, c))
        iters_list.append(iters)

    return {
        "dataset": name,
        "n": n,
        "d": d,
        "c": c,
        "acc_mean": float(np.mean(accs)),
        "acc_std": float(np.std(accs)),
        "acc_min": float(np.min(accs)),
        "acc_max": float(np.max(accs)),
        "iters_mean": float(np.mean(iters_list)),
    }


if __name__ == "__main__":
    datasets = ["iris", "wine", "glass", "ecoli", "yeast"]
    n_seeds = 10

    rows = []
    for ds in datasets:
        try:
            res = run_hcm_dataset(ds, n_seeds=n_seeds)
            rows.append(res)
        except Exception as e:
            print(f"Error on {ds}: {e}")

    print("\n" + "=" * 78)
    print(f"HCM Hungarian-matched accuracy ({n_seeds} seeds, standardized features)")
    print("=" * 78)
    print(f"{'Dataset':<10} {'n':>6} {'d':>4} {'c':>4} "
          f"{'Acc (mean±std)':>20} {'min':>8} {'max':>8} {'iters':>8}")
    print("-" * 78)
    for r in rows:
        print(f"{r['dataset']:<10} {r['n']:>6} {r['d']:>4} {r['c']:>4} "
              f"{r['acc_mean']:>10.3f}±{r['acc_std']:<8.3f} "
              f"{r['acc_min']:>8.3f} {r['acc_max']:>8.3f} "
              f"{r['iters_mean']:>8.1f}")
    print("=" * 78)
