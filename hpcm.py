import numpy as np


def hpcm(X, c, t_max=10, eta=None):
    """
    Hard Possibilistic C-Means (HPCM) clustering algorithm.
    
    Parameters:
    -----------
    X : ndarray, shape (n, d)
        Data points
    c : int
        Number of clusters
    t_max : int
        Maximum number of iterations per cluster
    eta : float, optional
        Distance threshold. If None, computed once as mean squared distance
        from all points to the first cluster center, then kept constant
        
    Returns:
    --------
    U : ndarray, shape (c, n)
        Hard possibilistic partition matrix (values in {0, 1})
    V : ndarray, shape (c, d)
        Cluster centers
    """
    # Input validation
    assert X.ndim == 2, "X must be 2-dimensional"
    assert c >= 1, "Number of clusters must be at least 1"
    assert t_max >= 1, "Maximum iterations must be at least 1"
    
    n, d = X.shape
    U = np.zeros((c, n), dtype=bool)  # Use bool internally for efficiency
    V = np.zeros((c, d))
    
    # Compute eta once if not provided (from first cluster, kept constant thereafter)
    if eta is None:
        # Initialize first cluster: all points belong initially
        U[0, :] = True
        # Center is simply the mean (no iteration needed since all points assigned)
        V[0, :] = X.mean(axis=0)
        # Compute eta as mean squared distance from center
        eta = np.mean(np.sum((X - V[0, :])**2, axis=1))
    
    # Now run full algorithm for all clusters with fixed eta
    for i in range(c):
        # Initialize membership for cluster i (equation 26)
        # Note: This only prevents duplicate initialization. Equation (27) can still
        # produce overlaps after optimization (as shown in paper's Example 2).
        if i == 0:
            U[i, :] = True
        else:
            U[i, :] = U[:i, :].sum(axis=0) == 0
        
        # Alternating optimization for cluster i
        for t in range(t_max):
            # Update cluster center (equation 25)
            if U[i, :].sum() > 0:
                V[i, :] = (X.T @ U[i, :]) / U[i, :].sum()
            else:
                # Empty cluster: reinitialize to farthest point from existing centers
                # This prevents using the zero vector for distance computation
                if i > 0:
                    # Find point farthest from all previous centers
                    min_dists = np.min([np.sum((X - V[j, :])**2, axis=1) for j in range(i)], axis=0)
                    farthest_idx = np.argmax(min_dists)
                    V[i, :] = X[farthest_idx, :]
                else:
                    # First cluster empty (shouldn't happen but handle it)
                    V[i, :] = X[np.random.randint(n), :]
            
            # Update membership (equation 27)
            distances_sq = np.sum((X - V[i, :])**2, axis=1)
            U[i, :] = distances_sq <= eta
    
    return U.astype(int), V  # Cast to int for output compatibility


if __name__ == "__main__":
    # Test on Example 1 from the paper
    np.random.seed(42)
    
    # Generate data: two well-separated Gaussian clusters
    mean_Y = np.array([0, 0])
    mean_Z = np.array([5, 5])
    Y = np.random.multivariate_normal(mean_Y, np.eye(2), 100)
    Z = np.random.multivariate_normal(mean_Z, np.eye(2), 100)
    X1 = np.vstack([Y, Z])
    
    # Run HPCM
    U, V = hpcm(X1, c=2, t_max=10)
    
    print("Example 1: Two well-separated clusters")
    print(f"Cluster 1 center: {V[0]}")
    print(f"Cluster 1 members: {U[0].sum()}")
    print(f"Cluster 2 center: {V[1]}")
    print(f"Cluster 2 members: {U[1].sum()}")
    print(f"Points in both clusters: {(U.sum(axis=0) == 2).sum()}")
    print(f"Points in no cluster: {(U.sum(axis=0) == 0).sum()}")
