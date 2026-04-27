"""
Comparison of HCM vs HPCM clustering algorithms.
"""

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
import seaborn as sns
import sys
# sys.path.insert(0, '/mnt/project')

from hcm_baseline import hcm
from hpcm import hpcm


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


def hcm_with_history(X, c, max_iter=100, tol=1e-6, random_state=None, init_centroids=None):
    """HCM with center history tracking."""
    rng = np.random.default_rng(random_state)
    n, d = X.shape
    
    if init_centroids is not None:
        centroids = init_centroids.copy()
    else:
        idx = rng.choice(n, size=c, replace=False)
        centroids = X[idx].copy()
    
    history = [centroids.copy()]
    labels = np.zeros(n, dtype=int)
    
    for iteration in range(max_iter):
        # Assignment
        distances = np.zeros((n, c))
        for j in range(c):
            distances[:, j] = np.sum((X - centroids[j])**2, axis=1)
        labels_new = np.argmin(distances, axis=1)
        
        # Update
        centroids_new = np.zeros((c, d))
        for j in range(c):
            mask = labels_new == j
            if np.sum(mask) > 0:
                centroids_new[j] = X[mask].mean(axis=0)
            else:
                centroids_new[j] = X[rng.choice(n)]
        
        history.append(centroids_new.copy())
        
        centroid_shift = np.max(np.sqrt(np.sum((centroids_new - centroids)**2, axis=1)))
        centroids = centroids_new
        labels = labels_new
        
        if centroid_shift < tol:
            break
    
    return labels, centroids, history


def hpcm_with_history(X, c, t_max=10, eta=None, init_center=None):
    """HPCM with center history tracking per cluster."""
    n, d = X.shape
    U = np.zeros((c, n), dtype=bool)
    V = np.zeros((c, d))
    histories = [[] for _ in range(c)]
    
    # Compute eta if not provided
    if eta is None:
        U[0, :] = True
        if init_center is not None:
            V[0, :] = init_center
        else:
            V[0, :] = X.mean(axis=0)
        eta = np.mean(np.sum((X - V[0, :])**2, axis=1))
    
    for i in range(c):
        # Initialize membership
        if i == 0:
            U[i, :] = True
        else:
            U[i, :] = U[:i, :].sum(axis=0) == 0
        
        # Set initial center
        if init_center is not None and i == 0:
            V[i, :] = init_center
        elif U[i, :].sum() > 0:
            V[i, :] = (X.T @ U[i, :]) / U[i, :].sum()
        else:
            if i > 0:
                min_dists = np.min([np.sum((X - V[j, :])**2, axis=1) for j in range(i)], axis=0)
                V[i, :] = X[np.argmax(min_dists), :]
        
        histories[i].append(V[i, :].copy())
        
        # Alternating optimization
        for t in range(t_max):
            if U[i, :].sum() > 0:
                V[i, :] = (X.T @ U[i, :]) / U[i, :].sum()
            else:
                if i > 0:
                    min_dists = np.min([np.sum((X - V[j, :])**2, axis=1) for j in range(i)], axis=0)
                    V[i, :] = X[np.argmax(min_dists), :]
            
            histories[i].append(V[i, :].copy())
            
            distances_sq = np.sum((X - V[i, :])**2, axis=1)
            U[i, :] = distances_sq <= eta
    
    return U.astype(int), V, histories, eta


# =============================================================================
# Task 1: Two clusters with subtle differences in convergence behavior
# =============================================================================
def task1():
    print("=" * 60)
    print("TASK 1: Two clusters - convergence behavior comparison")
    print("=" * 60)
    
    setup_publication_style()
    np.random.seed(42)
    
    # Two well-separated clusters with different spreads
    # Key insight: HPCM uses distance threshold, so cluster spread matters
    n1, n2 = 80, 120
    cluster1 = np.random.randn(n1, 2) * 0.7 + np.array([-3, 0])
    cluster2 = np.random.randn(n2, 2) * 1.0 + np.array([3, 0])
    X = np.vstack([cluster1, cluster2])
    true_labels = np.array([0]*n1 + [1]*n2)
    
    # Use same initial centers for fair comparison
    init_centers = np.array([[-4.0, 1.5], [4.5, -1.0]])
    
    # Run HCM
    hcm_labels, hcm_centers, hcm_history = hcm_with_history(
        X, c=2, max_iter=50, init_centroids=init_centers.copy()
    )
    
    # Run HPCM with controlled eta (based on smaller cluster variance)
    # This shows how HPCM can miss points in larger-spread cluster
    cluster1_var = np.mean(np.sum((cluster1 - cluster1.mean(axis=0))**2, axis=1))
    eta_fixed = cluster1_var * 2.5  # Tuned to show partial assignment
    
    hpcm_U, hpcm_centers, hpcm_histories, eta = hpcm_with_history(
        X, c=2, t_max=10, init_center=init_centers[0].copy(), eta=eta_fixed
    )
    hpcm_labels = np.argmax(hpcm_U, axis=0)
    hpcm_labels[hpcm_U.sum(axis=0) == 0] = -1  # unassigned
    
    # Darker color palette for publication
    palette = [
        (0.12, 0.47, 0.71),  # blue
        (0.84, 0.37, 0.00),  # orange
    ]
    noise_color = (0.4, 0.4, 0.4)
    membership_sum = hpcm_U.sum(axis=0)
    overlap = membership_sum > 1
    unassigned = membership_sum == 0
    
    # Plot 1: HCM scatter
    fig, ax = plt.subplots(figsize=(2.5, 2.5))
    for i in range(2):
        mask = hcm_labels == i
        ax.scatter(X[mask, 0], X[mask, 1], c=[palette[i]], alpha=0.7, s=12, edgecolors='none')
    ax.scatter(hcm_centers[:, 0], hcm_centers[:, 1], c='black', marker='x', s=50, 
               linewidths=1.5, zorder=5)
    ax.set_xlabel('$x_1$')
    ax.set_ylabel('$x_2$')
    ax.set_aspect('equal', adjustable='box')
    ax.grid(True, alpha=0.3, linewidth=0.5)
    ax.tick_params(direction='in')
    plt.savefig('plots/phase2/task1_hcm_scatter.pdf', format='pdf')
    plt.close()
    
    # Plot 2: HPCM scatter
    fig, ax = plt.subplots(figsize=(2.5, 2.5))
    for i in range(2):
        mask = (hpcm_U[i] == 1) & (membership_sum == 1)
        ax.scatter(X[mask, 0], X[mask, 1], c=[palette[i]], alpha=0.7, s=12, edgecolors='none')
    if overlap.any():
        ax.scatter(X[overlap, 0], X[overlap, 1], c='purple', alpha=0.7, s=15, edgecolors='none')
    if unassigned.any():
        ax.scatter(X[unassigned, 0], X[unassigned, 1], c=[noise_color], alpha=0.7, s=12, edgecolors='none')
    ax.scatter(hpcm_centers[:, 0], hpcm_centers[:, 1], c='black', marker='x', s=50,
               linewidths=1.5, zorder=5)
    ax.set_xlabel('$x_1$')
    ax.set_ylabel('$x_2$')
    ax.set_aspect('equal', adjustable='box')
    ax.grid(True, alpha=0.3, linewidth=0.5)
    ax.tick_params(direction='in')
    plt.savefig('plots/phase2/task1_hpcm_scatter.pdf', format='pdf')
    plt.close()
    
    # Plot 3: HCM center trajectories
    fig, ax = plt.subplots(figsize=(2.5, 2.5))
    hcm_hist = np.array(hcm_history)
    for i in range(2):
        traj = hcm_hist[:, i, :]
        ax.plot(traj[:, 0], traj[:, 1], 'o-', color=palette[i], markersize=4, 
                linewidth=1.0)
        ax.scatter(traj[0, 0], traj[0, 1], c=[palette[i]], marker='s', s=50, edgecolors='black', zorder=5)
        ax.scatter(traj[-1, 0], traj[-1, 1], c=[palette[i]], marker='*', s=100, edgecolors='black', zorder=5)
    ax.scatter(X[:, 0], X[:, 1], c='lightgray', alpha=0.3, s=8, edgecolors='none')
    ax.set_xlabel('$x_1$')
    ax.set_ylabel('$x_2$')
    ax.set_aspect('equal', adjustable='box')
    ax.grid(True, alpha=0.3, linewidth=0.5)
    ax.tick_params(direction='in')
    plt.savefig('plots/phase2/task1_hcm_trajectory.pdf', format='pdf')
    plt.close()
    
    # Plot 4: HPCM center trajectories
    fig, ax = plt.subplots(figsize=(2.5, 2.5))
    for i in range(2):
        traj = np.array(hpcm_histories[i])
        ax.plot(traj[:, 0], traj[:, 1], 'o-', color=palette[i], markersize=4,
                linewidth=1.0)
        ax.scatter(traj[0, 0], traj[0, 1], c=[palette[i]], marker='s', s=50, edgecolors='black', zorder=5)
        ax.scatter(traj[-1, 0], traj[-1, 1], c=[palette[i]], marker='*', s=100, edgecolors='black', zorder=5)
    ax.scatter(X[:, 0], X[:, 1], c='lightgray', alpha=0.3, s=8, edgecolors='none')
    ax.set_xlabel('$x_1$')
    ax.set_ylabel('$x_2$')
    ax.set_aspect('equal', adjustable='box')
    ax.grid(True, alpha=0.3, linewidth=0.5)
    ax.tick_params(direction='in')
    plt.savefig('plots/phase2/task1_hpcm_trajectory.pdf', format='pdf')
    plt.close()
    
    print(f"HCM: Cluster sizes = {[(hcm_labels==i).sum() for i in range(2)]}")
    print(f"HPCM: Cluster sizes = {[hpcm_U[i].sum() for i in range(2)]}")
    print(f"HPCM: Overlap = {overlap.sum()}, Unassigned = {unassigned.sum()}")
    print(f"HPCM eta = {eta:.4f}")
    print("Saved: task1_hcm_scatter.pdf, task1_hpcm_scatter.pdf, task1_hcm_trajectory.pdf, task1_hpcm_trajectory.pdf\n")


# =============================================================================
# Task 2: Two clusters with uniform background noise
# =============================================================================
def task2():
    print("=" * 60)
    print("TASK 2: Two clusters with background noise")
    print("=" * 60)
    
    setup_publication_style()
    np.random.seed(123)
    
    # Two compact, well-separated clusters
    n1, n2 = 200, 200
    cluster1 = np.random.randn(n1, 2) * 0.8 + np.array([-4, 0])
    cluster2 = np.random.randn(n2, 2) * 0.8 + np.array([4, 0])
    
    # Sparse uniform background noise (away from clusters)
    n_noise = 80
    noise = np.random.uniform(-8, 8, (n_noise, 2))
    # Filter out noise that's too close to clusters
    dist_to_c1 = np.sqrt(np.sum((noise - np.array([-4, 0]))**2, axis=1))
    dist_to_c2 = np.sqrt(np.sum((noise - np.array([4, 0]))**2, axis=1))
    keep = (dist_to_c1 > 3.0) & (dist_to_c2 > 3.0)
    noise = noise[keep][:35]  # Keep exactly 35 noise points
    
    X = np.vstack([cluster1, cluster2, noise])
    true_labels = np.array([0]*n1 + [1]*n2 + [-1]*len(noise))
    
    # Run HCM
    hcm_labels, hcm_centers, _ = hcm(X, c=2, random_state=42)
    
    # Run HPCM with Bezdek's auto-computed eta (no tuning)
    hpcm_U, hpcm_centers, _, eta = hpcm_with_history(X, c=2, t_max=15)
    
    # Darker color palette for publication
    palette = [
        (0.12, 0.47, 0.71),  # blue
        (0.84, 0.37, 0.00),  # orange
    ]
    
    membership_sum = hpcm_U.sum(axis=0)
    unassigned = membership_sum == 0
    
    # Plot 1: HCM result
    fig, ax = plt.subplots(figsize=(2.5, 2.5))
    for i in range(2):
        mask = hcm_labels == i
        ax.scatter(X[mask, 0], X[mask, 1], c=[palette[i]], alpha=0.7, s=12, edgecolors='none')
    ax.scatter(hcm_centers[:, 0], hcm_centers[:, 1], c='black', marker='x', s=50,
               linewidths=1.5, zorder=5)
    ax.set_xlabel('$x_1$')
    ax.set_ylabel('$x_2$')
    ax.set_aspect('equal', adjustable='box')
    ax.grid(True, alpha=0.3, linewidth=0.5)
    ax.tick_params(direction='in')
    ax.set_xlim(-9, 9)
    ax.set_ylim(-9, 9)
    plt.savefig('plots/phase2/task2_hcm.pdf', format='pdf')
    plt.close()
    
    # Plot 2: HPCM result
    fig, ax = plt.subplots(figsize=(2.5, 2.5))
    for i in range(2):
        mask = (hpcm_U[i] == 1) & (membership_sum >= 1)
        ax.scatter(X[mask, 0], X[mask, 1], c=[palette[i]], alpha=0.7, s=12, edgecolors='none')
    if unassigned.any():
        ax.scatter(X[unassigned, 0], X[unassigned, 1], c='gray', alpha=0.7, s=12, 
                   marker='x')
    # Draw eta circles
    for i in range(2):
        circle = plt.Circle(hpcm_centers[i], np.sqrt(eta), fill=False, 
                           color=palette[i], linestyle='--', linewidth=1.0, alpha=0.7)
        ax.add_patch(circle)
    ax.scatter(hpcm_centers[:, 0], hpcm_centers[:, 1], c='black', marker='x', s=50,
               linewidths=1.5, zorder=5)
    ax.set_xlabel('$x_1$')
    ax.set_ylabel('$x_2$')
    ax.set_aspect('equal', adjustable='box')
    ax.grid(True, alpha=0.3, linewidth=0.5)
    ax.tick_params(direction='in')
    ax.set_xlim(-9, 9)
    ax.set_ylim(-9, 9)
    plt.savefig('plots/phase2/task2_hpcm.pdf', format='pdf')
    plt.close()
    
    # Count how many noise points were correctly rejected by HPCM
    actual_noise_mask = true_labels == -1
    hpcm_rejected = membership_sum == 0
    correctly_rejected = (actual_noise_mask & hpcm_rejected).sum()
    
    print(f"True noise points: {actual_noise_mask.sum()}")
    print(f"HCM: All {len(X)} points assigned to clusters")
    print(f"HPCM: {hpcm_rejected.sum()} points rejected as noise")
    print(f"HPCM: Correctly rejected {correctly_rejected}/{actual_noise_mask.sum()} noise points")
    print(f"HPCM eta = {eta:.4f}")
    print("Saved: task2_hcm.pdf, task2_hpcm.pdf\n")


# =============================================================================
# Task 3: Synthetic image with salt-and-pepper noise
# =============================================================================
def task3():
    print("=" * 60)
    print("TASK 3: Synthetic image with salt-and-pepper noise")
    print("=" * 60)
    
    setup_publication_style()
    np.random.seed(42)
    
    # Create synthetic image: 4 colored regions
    h, w = 100, 100
    img = np.zeros((h, w, 3), dtype=np.uint8)
    
    # Region 1: Red (top-left)
    img[:50, :50] = [200, 50, 50]
    # Region 2: Green (top-right)
    img[:50, 50:] = [50, 180, 50]
    # Region 3: Blue (bottom-left)
    img[50:, :50] = [50, 50, 200]
    # Region 4: Yellow (bottom-right)
    img[50:, 50:] = [220, 220, 50]
    
    # Add some variation within regions
    for i in range(h):
        for j in range(w):
            noise = np.random.randint(-20, 20, 3)
            img[i, j] = np.clip(img[i, j].astype(int) + noise, 0, 255).astype(np.uint8)
    
    img_clean = img.copy()
    
    # Add salt-and-pepper noise
    noise_fraction = 0.08
    n_noisy = int(h * w * noise_fraction)
    noise_coords = np.random.choice(h * w, n_noisy, replace=False)
    noise_y, noise_x = np.unravel_index(noise_coords, (h, w))
    noise_vals = np.random.choice([0, 255], n_noisy)
    
    img_noisy = img_clean.copy()
    for y, x, v in zip(noise_y, noise_x, noise_vals):
        img_noisy[y, x] = [v, v, v]
    
    # Create noise mask for visualization
    noise_mask = np.zeros((h, w), dtype=bool)
    noise_mask[noise_y, noise_x] = True
    
    X = img_noisy.reshape(-1, 3).astype(float)
    n_clusters = 4
    
    # Run HCM
    hcm_labels, hcm_centers, _ = hcm(X, c=n_clusters, random_state=42)
    hcm_img = hcm_centers[hcm_labels].reshape(h, w, 3).astype(np.uint8)
    
    # Run HPCM with Bezdek's auto-computed eta
    hpcm_U, hpcm_V, _, eta = hpcm_with_history(X, c=n_clusters, t_max=20)
    
    membership_sum = hpcm_U.sum(axis=0)
    hpcm_labels_arr = np.argmax(hpcm_U, axis=0)
    unassigned = membership_sum == 0
    overlap = membership_sum > 1
    
    # Reconstruct HPCM image (gray for unassigned)
    hpcm_img = np.zeros((h * w, 3), dtype=np.uint8)
    hpcm_img[~unassigned] = hpcm_V[hpcm_labels_arr[~unassigned]].astype(np.uint8)
    hpcm_img[unassigned] = [128, 128, 128]
    hpcm_img = hpcm_img.reshape(h, w, 3)
    
    # Create recovery visualization: original clean with assigned pixels only
    recovery_img = img_clean.copy()
    unassigned_2d = unassigned.reshape(h, w)
    recovery_img[unassigned_2d] = [128, 128, 128]  # Gray out unassigned
    
    # Calculate recovery percentage
    assigned_pixels = (~unassigned).sum()
    total_pixels = h * w
    recovery_pct = (assigned_pixels / total_pixels) * 100
    
    # Plot 1: Original
    fig, ax = plt.subplots(figsize=(2.5, 2.5))
    ax.imshow(img_clean)
    ax.axis('off')
    plt.savefig('plots/phase2/task3_original.pdf', format='pdf', bbox_inches='tight', pad_inches=0)
    plt.close()
    
    # Plot 2: Noisy
    fig, ax = plt.subplots(figsize=(2.5, 2.5))
    ax.imshow(img_noisy)
    ax.axis('off')
    plt.savefig('plots/phase2/task3_noisy.pdf', format='pdf', bbox_inches='tight', pad_inches=0)
    plt.close()
    
    # Plot 3: Noise mask
    fig, ax = plt.subplots(figsize=(2.5, 2.5))
    ax.imshow(noise_mask, cmap='Reds')
    ax.axis('off')
    plt.savefig('plots/phase2/task3_noise_mask.pdf', format='pdf', bbox_inches='tight', pad_inches=0)
    plt.close()
    
    # Plot 4: HCM result
    fig, ax = plt.subplots(figsize=(2.5, 2.5))
    ax.imshow(hcm_img)
    ax.axis('off')
    plt.savefig('plots/phase2/task3_hcm.pdf', format='pdf', bbox_inches='tight', pad_inches=0)
    plt.close()
    
    # Plot 5: HPCM result
    fig, ax = plt.subplots(figsize=(2.5, 2.5))
    ax.imshow(hpcm_img)
    ax.axis('off')
    plt.savefig('plots/phase2/task3_hpcm.pdf', format='pdf', bbox_inches='tight', pad_inches=0)
    plt.close()
    
    # Plot 6: Recovery
    fig, ax = plt.subplots(figsize=(2.5, 2.5))
    ax.imshow(recovery_img)
    ax.axis('off')
    plt.savefig('plots/phase2/task3_recovery.pdf', format='pdf', bbox_inches='tight', pad_inches=0)
    plt.close()
    
    # Plot 7: Unassigned mask
    fig, ax = plt.subplots(figsize=(2.5, 2.5))
    ax.imshow(unassigned_2d, cmap='Reds')
    ax.axis('off')
    plt.savefig('plots/phase2/task3_unassigned.pdf', format='pdf', bbox_inches='tight', pad_inches=0)
    plt.close()
    
    # Plot 8: Overlap mask
    fig, ax = plt.subplots(figsize=(2.5, 2.5))
    overlap_img = overlap.reshape(h, w)
    ax.imshow(overlap_img, cmap='Blues')
    ax.axis('off')
    plt.savefig('plots/phase2/task3_overlap.pdf', format='pdf', bbox_inches='tight', pad_inches=0)
    plt.close()
    
    # Calculate stats
    actual_noise = noise_mask.flatten()
    correctly_rejected = (actual_noise & unassigned).sum()
    false_rejections = (~actual_noise & unassigned).sum()
    
    print(f"Image: 100x100, 4 regions (R/G/B/Y), {n_clusters} clusters")
    print(f"Noise: {n_noisy} pixels ({noise_fraction*100:.0f}%)")
    print(f"HPCM eta (Bezdek auto): {eta:.1f}")
    print(f"HPCM unassigned: {unassigned.sum()} ({unassigned.sum()/(h*w)*100:.1f}%)")
    print(f"HPCM overlap: {overlap.sum()} ({overlap.sum()/(h*w)*100:.1f}%)")
    print(f"Noise correctly detected: {correctly_rejected}/{n_noisy} ({correctly_rejected/n_noisy*100:.1f}%)")
    print(f"False rejections: {false_rejections}")
    print(f"Recovery: {assigned_pixels}/{total_pixels} pixels ({recovery_pct:.1f}%)")
    print("Saved: task3_original.pdf, task3_noisy.pdf, task3_noise_mask.pdf, task3_hcm.pdf,")
    print("       task3_hpcm.pdf, task3_recovery.pdf, task3_unassigned.pdf, task3_overlap.pdf\n")


if __name__ == "__main__":
    task1()
    task2()
    task3()
