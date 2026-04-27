"""
Baseline Single Linkage Hierarchical Clustering
Naive agglomerative implementation with minimum inter-cluster distance.
"""

import numpy as np


def single_linkage(X, n_clusters=None):
    """
    Single linkage agglomerative clustering.
    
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
        Each entry: (cluster_i, cluster_j, distance, new_size)
        Merges in order they occurred.
    """
    n = X.shape[0]
    
    # Initialize: each point is its own cluster
    # clusters[i] = set of point indices in cluster i
    clusters = {i: {i} for i in range(n)}
    active = set(range(n))  # active cluster IDs
    
    # Precompute pairwise distances
    dist_matrix = np.zeros((n, n))
    for i in range(n):
        for j in range(i + 1, n):
            d = np.sqrt(np.sum((X[i] - X[j])**2))
            dist_matrix[i, j] = d
            dist_matrix[j, i] = d
    np.fill_diagonal(dist_matrix, np.inf)
    
    # Track inter-cluster distances
    # cluster_dist[i, j] = min distance between clusters i and j
    cluster_dist = dist_matrix.copy()
    
    merge_history = []
    next_cluster_id = n
    
    while len(active) > 1:
        if n_clusters is not None and len(active) == n_clusters:
            break
        
        # Find pair with minimum distance
        min_dist = np.inf
        merge_i, merge_j = -1, -1
        active_list = list(active)
        
        for idx_i, i in enumerate(active_list):
            for j in active_list[idx_i + 1:]:
                if cluster_dist[i, j] < min_dist:
                    min_dist = cluster_dist[i, j]
                    merge_i, merge_j = i, j
        
        # Merge clusters
        new_cluster = clusters[merge_i] | clusters[merge_j]
        new_size = len(new_cluster)
        merge_history.append((merge_i, merge_j, min_dist, new_size))
        
        # Update data structures
        clusters[next_cluster_id] = new_cluster
        active.remove(merge_i)
        active.remove(merge_j)
        active.add(next_cluster_id)
        
        # Expand distance matrix if needed
        if next_cluster_id >= cluster_dist.shape[0]:
            new_size_mat = cluster_dist.shape[0] + n
            new_mat = np.full((new_size_mat, new_size_mat), np.inf)
            new_mat[:cluster_dist.shape[0], :cluster_dist.shape[1]] = cluster_dist
            cluster_dist = new_mat
        
        # Compute distances from new cluster to all active clusters
        # Single linkage: min distance between any pair of points
        for k in active:
            if k == next_cluster_id:
                continue
            # Min of the two merged clusters' distances to k
            d = min(cluster_dist[merge_i, k], cluster_dist[merge_j, k])
            cluster_dist[next_cluster_id, k] = d
            cluster_dist[k, next_cluster_id] = d
        
        next_cluster_id += 1
    
    # Generate labels if n_clusters specified
    labels = None
    if n_clusters is not None:
        labels = np.zeros(n, dtype=int)
        for label, cluster_id in enumerate(active):
            for point_idx in clusters[cluster_id]:
                labels[point_idx] = label
    
    return labels, merge_history


if __name__ == "__main__":
    from sklearn.datasets import make_blobs
    
    X, y_true = make_blobs(n_samples=100, centers=3, cluster_std=0.5, random_state=42)
    labels, history = single_linkage(X, n_clusters=3)
    
    print(f"Number of merges: {len(history)}")
    print(f"Unique labels: {np.unique(labels)}")
    print(f"Last 3 merges: {history[-3:]}")
