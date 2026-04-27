import numpy as np


def fcm(X, c, m=2, max_iter=100, tol=1e-4, random_state=None):
    """
    Fuzzy C-Means clustering algorithm.
    
    Parameters:
    -----------
    X : ndarray, shape (n, d)
        Data points
    c : int
        Number of clusters
    m : float
        Fuzziness parameter (default: 2, must be > 1)
    max_iter : int
        Maximum iterations
    tol : float
        Convergence tolerance
    random_state : int, optional
        Random seed for reproducibility
        
    Returns:
    --------
    U : ndarray, shape (c, n)
        Fuzzy partition matrix
    V : ndarray, shape (c, d)
        Cluster centers
    """
    assert m > 1, "Fuzziness parameter m must be > 1"
    
    n, d = X.shape
    
    # Random initialization of centers with local RNG
    rng = np.random.default_rng(random_state)
    idx = rng.choice(n, c, replace=False)
    V = X[idx].copy()
    
    for iteration in range(max_iter):
        # Compute distances
        distances = np.zeros((c, n))
        for i in range(c):
            distances[i] = np.sum((X - V[i])**2, axis=1)
        
        # Add small epsilon for numerical stability
        distances = np.maximum(distances, 1e-12)
        
        # Update memberships: u_ik = 1 / sum_j (d_ik^2/d_jk^2)^(1/(m-1))
        # Note: distances already contains d^2, so exponent is 1/(m-1), not 2/(m-1)
        U = np.zeros((c, n))
        for k in range(n):
            # Check if point coincides with any center
            if np.any(distances[:, k] < 1e-10):
                U[:, k] = 0
                U[distances[:, k] < 1e-10, k] = 1.0 / np.sum(distances[:, k] < 1e-10)
            else:
                for i in range(c):
                    sum_term = np.sum((distances[i, k] / distances[:, k]) ** (1 / (m - 1)))
                    U[i, k] = 1.0 / sum_term
        
        # Update centers
        V_new = np.zeros_like(V)
        for i in range(c):
            U_m = U[i] ** m
            V_new[i] = (X.T @ U_m) / U_m.sum()
        
        # Check convergence
        if np.linalg.norm(V_new - V) < tol:
            break
        
        V = V_new
    
    return U, V


def pcm(X, c, eta, V_init, m=2, max_iter=100, tol=1e-4):
    """
    Possibilistic C-Means clustering algorithm.
    
    Parameters:
    -----------
    X : ndarray, shape (n, d)
        Data points
    c : int
        Number of clusters
    eta : ndarray, shape (c,)
        Distance scale parameters for each cluster
    V_init : ndarray, shape (c, d)
        Initial cluster centers (from FCM)
    m : float
        Fuzziness parameter (default: 2, must be > 1)
    max_iter : int
        Maximum iterations
    tol : float
        Convergence tolerance
        
    Returns:
    --------
    U : ndarray, shape (c, n)
        Possibilistic partition matrix
    V : ndarray, shape (c, d)
        Cluster centers
    """
    assert m > 1, "Fuzziness parameter m must be > 1"
    
    n, d = X.shape
    
    # Initialize with FCM centers
    V = V_init.copy()
    
    for iteration in range(max_iter):
        V_old = V.copy()
        
        # Compute distances
        distances_sq = np.zeros((c, n))
        for i in range(c):
            distances_sq[i] = np.sum((X - V[i])**2, axis=1)
        
        # Update memberships (equation 8)
        U = np.zeros((c, n))
        for i in range(c):
            for k in range(n):
                U[i, k] = 1.0 / (1 + (distances_sq[i, k] / eta[i]) ** (1 / (m - 1)))
        
        # Update centers (equation 11)
        for i in range(c):
            U_m = U[i] ** m
            if U_m.sum() > 0:
                V[i] = (X.T @ U_m) / U_m.sum()
        
        # Check convergence
        if np.linalg.norm(V - V_old) < tol:
            break
    
    return U, V


def pcm_vanilla(X, c, m=2, K=1.0, max_iter=100, tol=1e-4, random_state=42):
    """
    Vanilla PCM: FCM-init + viv_ivi from Eq. (9) + single AO run.
    
    Parameters:
    -----------
    X : ndarray, shape (n, d)
        Data points
    c : int
        Number of clusters
    m : float
        Fuzziness parameter (default: 2, must be > 1)
    K : float
        Scaling constant for eta (default: 1.0)
    max_iter : int
        Maximum iterations for both FCM and PCM
    tol : float
        Convergence tolerance
    random_state : int, optional
        Random seed for reproducibility
        
    Returns:
    --------
    U : ndarray, shape (c, n)
        Possibilistic partition matrix
    V : ndarray, shape (c, d)
        Cluster centers
    eta : ndarray, shape (c,)
        Distance scale parameters
    """
    assert m > 1, "Fuzziness parameter m must be > 1"
    
    n, d = X.shape
    eps = 1e-10  # Small constant to prevent division by zero
    
    # Step 1: FCM initialization
    U_fcm, V_fcm = fcm(X, c, m, max_iter, tol, random_state)
    
    # Step 2: Estimate eta using equation (9): viv_ivi
    # η_i = K * (Σ u_ij^m * d_ij^2) / (Σ u_ij^m)
    eta = np.zeros(c)
    for i in range(c):
        # Compute squared distances from cluster i center
        distances_sq = np.sum((X - V_fcm[i])**2, axis=1)
        
        # Compute weighted average intra-cluster distance
        U_m = U_fcm[i] ** m
        numerator = np.sum(U_m * distances_sq)
        denominator = np.sum(U_m)
        
        if denominator > 0:
            eta[i] = K * (numerator / denominator)
        else:
            eta[i] = 1.0  # fallback
        
        # Protect against near-zero eta
        eta[i] = max(eta[i], eps)
    
    # Step 3: Single AO run of PCM with fixed eta
    U, V = pcm(X, c, eta, V_fcm, m, max_iter, tol)
    
    return U, V, eta


if __name__ == "__main__":
    # Test on two well-separated Gaussian clusters
    np.random.seed(42)
    
    mean1 = np.array([0, 0])
    mean2 = np.array([5, 5])
    cov = np.eye(2)
    
    X1 = np.random.multivariate_normal(mean1, cov, 100)
    X2 = np.random.multivariate_normal(mean2, cov, 100)
    X = np.vstack([X1, X2])
    
    # Run vanilla PCM
    U, V, eta = pcm_vanilla(X, c=2, m=2, K=1.0)
    
    print("Vanilla PCM Results")
    print("=" * 50)
    print(f"Cluster centers:\n{V}")
    print(f"\nEta values: {eta}")
    print(f"\nMembership statistics:")
    for i in range(2):
        print(f"  Cluster {i+1}:")
        print(f"    Mean membership: {U[i].mean():.4f}")
        print(f"    High members (u > 0.5): {(U[i] > 0.5).sum()}")
    
    # Test with noise
    print("\n" + "=" * 50)
    print("Test with noise points")
    print("=" * 50)
    
    noise = np.random.uniform(-5, 10, (20, 2))
    X_noisy = np.vstack([X, noise])
    
    U_noisy, V_noisy, eta_noisy = pcm_vanilla(X_noisy, c=2, m=2, K=1.0)
    
    print(f"Cluster centers:\n{V_noisy}")
    print(f"\nEta values: {eta_noisy}")
    print(f"\nMembership statistics:")
    for i in range(2):
        print(f"  Cluster {i+1}:")
        print(f"    Mean membership (all): {U_noisy[i].mean():.4f}")
        print(f"    High members (u > 0.5): {(U_noisy[i] > 0.5).sum()}")
        # Check noise points specifically
        noise_memberships = U_noisy[i, -20:]
        print(f"    Mean membership (noise): {noise_memberships.mean():.4f}")
