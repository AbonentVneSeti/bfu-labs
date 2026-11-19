import numpy as np
import matplotlib.pyplot as plt
from scipy.stats import linregress
from typing import Tuple

def generate_attractor(matrices: np.ndarray, vectors: np.ndarray, num_points: int, drop_first: int = 500) -> np.ndarray:
    points = np.zeros((num_points, 2))
    current_point = np.array([0.0, 0.0])
    
    num_transforms = len(matrices)
    choices = np.random.choice(num_transforms, size=num_points + drop_first)
    
    for i in range(num_points + drop_first):
        choice = choices[i]
        current_point = matrices[choice] @ current_point + vectors[choice]
        
        if i >= drop_first:
            points[i - drop_first] = current_point
            
    return points

def calc_box_counting_dimension(points: np.ndarray, num_scales: int = 40) -> Tuple[float, float, float, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    min_p, max_p = np.min(points, axis=0), np.max(points, axis=0)
    max_range = np.max(max_p - min_p)
    
    epsilons = max_range / np.logspace(np.log10(1.5), np.log10(500), num_scales)
    
    N_boxes = []
    for eps in epsilons:
        boxes = np.floor(points / eps)
        unique_boxes = np.unique(boxes, axis=0)
        N_boxes.append(len(unique_boxes))
        
    epsilons = np.array(epsilons)
    N_boxes = np.array(N_boxes)
    
    log_sizes = np.log(1.0 / epsilons)
    log_counts = np.log(N_boxes)
    
    valid_mask = (epsilons <= max_range / 4.0) & (epsilons >= max_range / 150.0) & (N_boxes <= len(points) * 0.15)
    valid_indices = np.where(valid_mask)[0]
    
    if len(valid_indices) < 8:
        valid_indices = np.arange(len(log_sizes))
        
    start_idx = valid_indices[0]
    end_idx = valid_indices[-1] + 1
    
    best_len = 0
    best_start, best_end = start_idx, end_idx
    best_r2 = 0.0
    
    target_r2_levels = [0.9995, 0.999, 0.998, 0.995, 0.99]
    
    for target_r2 in target_r2_levels:
        for start in range(start_idx, end_idx - 5):
            for end in range(start + 6, end_idx + 1):
                ls_window = log_sizes[start:end]
                lc_window = log_counts[start:end]
                
                slope, intercept, r_value, _, _ = linregress(ls_window, lc_window)
                r2 = r_value ** 2
                
                if r2 >= target_r2:
                    window_len = end - start
                    if window_len > best_len or (window_len == best_len and r2 > best_r2):
                        best_len = window_len
                        best_start = start
                        best_end = end
                        best_r2 = r2
                        
        if best_len >= (end_idx - start_idx) * 0.4:
            break
            
    if best_len == 0:
        best_start, best_end = start_idx, end_idx
        
    inlier_ls = log_sizes[best_start:best_end]
    inlier_lc = log_counts[best_start:best_end]
    
    mask = np.ones(len(log_sizes), dtype=bool)
    mask[best_start:best_end] = False
    outlier_ls = log_sizes[mask]
    outlier_lc = log_counts[mask]
    
    if len(inlier_ls) > 1:
        slope, intercept, r_value, _, _ = linregress(inlier_ls, inlier_lc)
        r2 = r_value ** 2
    else:
        slope, intercept, r2 = 0.0, 0.0, 0.0

    return slope, intercept, r2, inlier_ls, inlier_lc, outlier_ls, outlier_lc

def main():
    MATRICES = np.array([
        [[-0.231, -0.092], [0.196, 0.800]],
        [[0.857, -0.196], [0.348, -0.144]],
        [[-0.331, -0.020], [-0.276, 0.768]]
    ])
    
    VECTORS = np.array([
        [35.723, -68.830],
        [11.678, 35.113],
        [-47.715, 45.252]
    ])
    
    DROP_FIRST = 500
    NUM_SCALES = 40
    
    RUN_CONFIGS = [
        {"num_points": 10_000,  "marker_size": 1.5,  "alpha": 0.8, "color": "#1f77b4"},
        {"num_points": 50_000,  "marker_size": 0.5,  "alpha": 0.6, "color": "#2ca02c"},
        {"num_points": 250_000, "marker_size": 0.05, "alpha": 0.4, "color": "#9467bd"}
    ]
    
    num_runs = len(RUN_CONFIGS)
    fig, axes = plt.subplots(num_runs, 2, figsize=(14, 5 * num_runs))
    
    if num_runs == 1:
        axes = np.array([axes])
    
    for i, config in enumerate(RUN_CONFIGS):
        points = generate_attractor(MATRICES, VECTORS, config['num_points'], DROP_FIRST)
        
        dimension, intercept, r_squared, in_ls, in_lc, out_ls, out_lc = calc_box_counting_dimension(points, NUM_SCALES)
        
        ax_attractor = axes[i, 0]
        ax_dimension = axes[i, 1]
        
        ax_attractor.scatter(points[:, 0], points[:, 1], 
                             s=config['marker_size'], 
                             c=config['color'], 
                             alpha=config['alpha'], 
                             linewidths=0)
        ax_attractor.set_title(f"Точек: {config['num_points']:,}")
        ax_attractor.set_xlabel("X")
        ax_attractor.set_ylabel("Y")
        ax_attractor.axis('equal')
        ax_attractor.grid(True, linestyle='--', alpha=0.5)
        
        if len(out_ls) > 0:
            ax_dimension.scatter(out_ls, out_lc, color='gray', marker='x', label="Отброшенные точки (выбросы)")
            
        ax_dimension.scatter(in_ls, in_lc, color='blue', label="Рабочие точки (Inliers)")
        
        trend_line = dimension * in_ls + intercept
        ax_dimension.plot(in_ls, trend_line, color='red', linestyle='-', 
                          linewidth=2, label=f'Размерность D ≈ {dimension:.3f}\n$R^2$ = {r_squared:.4f}')
        
        ax_dimension.set_title(f"Box-Counting ({config['num_points']:,} точек)")
        ax_dimension.set_xlabel("log(1/ε)")
        ax_dimension.set_ylabel("log(N(ε))")
        ax_dimension.legend()
        ax_dimension.grid(True, linestyle='--', alpha=0.5)
        
    plt.tight_layout()
    plt.show()

if __name__ == "__main__":
    main()