"""
Baseline Fuzzy C-Means (FCM) Clustering
Bezdek's algorithm (1981) with Euclidean distance.
"""

import numpy as np


def fcm(X, c, m=2.0, max_iter=100, tol=1e-6, random_state=None):
    """
    Fuzzy C-Means clustering.
    
    Parameters
    ----------
    X : ndarray of shape (n, d)
        Data points.
    c : int
        Number of clusters.
    m : float
        Fuzzifier (m > 1). Default 2.0.
    max_iter : int
        Maximum iterations.
    tol : float
        Convergence tolerance on membership matrix change.
    random_state : int or None
        Random seed.
    
    Returns
    -------
    U : ndarray of shape (c, n)
        Membership matrix (U[i,k] = membership of point k in cluster i).
    centroids : ndarray of shape (c, d)
        Final cluster centroids.
    iterations : int
        Number of iterations until convergence.
    """
    rng = np.random.default_rng(random_state)
    n, d = X.shape
    
    # Initialize membership matrix randomly, then normalize
    U = rng.random((c, n))
    U = U / U.sum(axis=0, keepdims=True)  # columns sum to 1
    
    centroids = np.zeros((c, d))
    
    for iteration in range(max_iter):
        U_old = U.copy()
        
        # Update centroids: v_i = sum_k (u_ik^m * x_k) / sum_k (u_ik^m)
        U_m = U ** m
        for i in range(c):
            centroids[i] = np.sum(U_m[i, :, np.newaxis] * X, axis=0) / np.sum(U_m[i, :])
        
        # Update memberships
        # u_ik = 1 / sum_j ( (d_ik / d_jk)^(2/(m-1)) )
        # where d_ik = ||x_k - v_i||
        distances = np.zeros((c, n))
        for i in range(c):
            distances[i, :] = np.sqrt(np.sum((X - centroids[i])**2, axis=1))
        
        # Handle zero distances (point coincides with centroid)
        distances = np.maximum(distances, 1e-10)
        
        exponent = 2.0 / (m - 1)
        U_new = np.zeros((c, n))
        for i in range(c):
            denom = np.zeros(n)
            for j in range(c):
                denom += (distances[i, :] / distances[j, :]) ** exponent
            U_new[i, :] = 1.0 / denom
        
        U = U_new
        
        # Check convergence
        max_change = np.max(np.abs(U - U_old))
        if max_change < tol:
            return U, centroids, iteration + 1
    
    return U, centroids, max_iter


def defuzzify(U):
    """Convert membership matrix to hard labels."""
    return np.argmax(U, axis=0)


if __name__ == "__main__":
    from sklearn.datasets import make_blobs
    
    X, y_true = make_blobs(n_samples=300, centers=3, cluster_std=0.5, random_state=42)
    U, centroids, iters = fcm(X, c=3, m=2.0, random_state=42)
    labels = defuzzify(U)
    
    print(f"Converged in {iters} iterations")
    print(f"Centroids:\n{centroids}")
    print(f"Sample memberships (first 5 points):\n{U[:, :5].T}")
