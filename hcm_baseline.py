"""
Baseline Hard C-Means (HCM) Clustering
Lloyd's algorithm with random initialization and Euclidean distance.
"""

import numpy as np


def hcm(X, c, max_iter=100, tol=1e-6, random_state=None):
    """
    Hard C-Means clustering (Lloyd's algorithm).
    
    Parameters
    ----------
    X : ndarray of shape (n, d)
        Data points.
    c : int
        Number of clusters.
    max_iter : int
        Maximum iterations.
    tol : float
        Convergence tolerance on centroid movement.
    random_state : int or None
        Random seed.
    
    Returns
    -------
    labels : ndarray of shape (n,)
        Cluster assignments (0 to c-1).
    centroids : ndarray of shape (c, d)
        Final cluster centroids.
    iterations : int
        Number of iterations until convergence.
    """
    rng = np.random.default_rng(random_state)
    n, d = X.shape
    
    # Random initialization: select c random points as initial centroids
    idx = rng.choice(n, size=c, replace=False)
    centroids = X[idx].copy()
    
    labels = np.zeros(n, dtype=int)
    
    for iteration in range(max_iter):
        # Assignment step: assign each point to nearest centroid
        distances = np.zeros((n, c))
        for j in range(c):
            distances[:, j] = np.sum((X - centroids[j])**2, axis=1)
        labels_new = np.argmin(distances, axis=1)
        
        # Update step: recompute centroids
        centroids_new = np.zeros((c, d))
        for j in range(c):
            mask = labels_new == j
            if np.sum(mask) > 0:
                centroids_new[j] = X[mask].mean(axis=0)
            else:
                # Empty cluster: reinitialize randomly
                centroids_new[j] = X[rng.choice(n)]
        
        # Check convergence
        centroid_shift = np.max(np.sqrt(np.sum((centroids_new - centroids)**2, axis=1)))
        centroids = centroids_new
        labels = labels_new
        
        if centroid_shift < tol:
            return labels, centroids, iteration + 1
    
    return labels, centroids, max_iter


if __name__ == "__main__":
    # Simple test
    from sklearn.datasets import make_blobs
    
    X, y_true = make_blobs(n_samples=300, centers=3, cluster_std=0.5, random_state=42)
    labels, centroids, iters = hcm(X, c=3, random_state=42)
    
    print(f"Converged in {iters} iterations")
    print(f"Centroids:\n{centroids}")
