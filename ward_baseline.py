"""
Baseline Ward's Method Hierarchical Clustering
Agglomerative clustering minimizing within-cluster variance increase.
"""

import numpy as np


def ward(X, n_clusters=None):
    """
    Ward's method agglomerative clustering.
    
    Merges clusters to minimize the increase in total within-cluster variance.
    Uses the formula: delta(A,B) = (n_A * n_B)/(n_A + n_B) * ||c_A - c_B||^2
    
    Parameters
    ----------
    X : ndarray of shape (n, d)
        Data points.
    n_clusters : int or None
        Number of clusters to return. If None, returns full dendrogram info.
    
    Returns
    -------
    labels : ndarray of shape (n,) or None
        Cluster assignments if n_clusters specified.
    merge_history : list of tuples
        Each entry: (cluster_i, cluster_j, ward_distance, new_size)
    """
    n, d = X.shape
    
    # Initialize: each point is its own cluster
    # Store cluster info: points, centroid, size
    clusters = {}
    for i in range(n):
        clusters[i] = {
            'points': {i},
            'centroid': X[i].copy(),
            'size': 1
        }
    
    active = set(range(n))
    merge_history = []
    next_cluster_id = n
    
    # Precompute initial Ward distances
    # Ward distance: d_W(A,B) = (n_A * n_B)/(n_A + n_B) * ||c_A - c_B||^2
    def ward_distance(c1, c2):
        n1, n2 = clusters[c1]['size'], clusters[c2]['size']
        cent1, cent2 = clusters[c1]['centroid'], clusters[c2]['centroid']
        return (n1 * n2) / (n1 + n2) * np.sum((cent1 - cent2)**2)
    
    while len(active) > 1:
        if n_clusters is not None and len(active) == n_clusters:
            break
        
        # Find pair with minimum Ward distance
        min_dist = np.inf
        merge_i, merge_j = -1, -1
        active_list = list(active)
        
        for idx_i, i in enumerate(active_list):
            for j in active_list[idx_i + 1:]:
                d = ward_distance(i, j)
                if d < min_dist:
                    min_dist = d
                    merge_i, merge_j = i, j
        
        # Merge clusters
        c1, c2 = clusters[merge_i], clusters[merge_j]
        n1, n2 = c1['size'], c2['size']
        new_points = c1['points'] | c2['points']
        new_size = n1 + n2
        new_centroid = (n1 * c1['centroid'] + n2 * c2['centroid']) / new_size
        
        merge_history.append((merge_i, merge_j, min_dist, new_size))
        
        # Create new cluster
        clusters[next_cluster_id] = {
            'points': new_points,
            'centroid': new_centroid,
            'size': new_size
        }
        
        # Update active set
        active.remove(merge_i)
        active.remove(merge_j)
        active.add(next_cluster_id)
        
        next_cluster_id += 1
    
    # Generate labels if n_clusters specified
    labels = None
    if n_clusters is not None:
        labels = np.zeros(n, dtype=int)
        for label, cluster_id in enumerate(active):
            for point_idx in clusters[cluster_id]['points']:
                labels[point_idx] = label
    
    return labels, merge_history


if __name__ == "__main__":
    from sklearn.datasets import make_blobs
    
    X, y_true = make_blobs(n_samples=100, centers=3, cluster_std=0.5, random_state=42)
    labels, history = ward(X, n_clusters=3)
    
    print(f"Number of merges: {len(history)}")
    print(f"Unique labels: {np.unique(labels)}")
    print(f"Last 3 merges (ward distances): {[(h[2], h[3]) for h in history[-3:]]}")
