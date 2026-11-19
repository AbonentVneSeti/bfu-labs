import numpy as np
import matplotlib.pyplot as plt
from scipy.stats import linregress
import math

def simulate_dla(num_particles, max_steps, spawn_margin, kill_margin):
    cluster = {(0, 0)}
    points_history = [(0, 0)]
    r_max = 0

    moves = [(1, 1), (1, -1), (-1, 1), (-1, -1)]

    particles_added = 0
    while particles_added < num_particles:
        angle = np.random.uniform(0, 2 * np.pi)
        r_spawn = r_max + spawn_margin
        x = int(r_spawn * np.cos(angle))
        y = int(r_spawn * np.sin(angle))
        
        if (x + y) % 2 != 0:
            x += 1

        r_kill = r_max + kill_margin
        steps_taken = 0

        while True:
            if steps_taken >= max_steps:
                break

            stuck = False
            for dx, dy in moves:
                if (x + dx, y + dy) in cluster:
                    stuck = True
                    break
            
            if stuck:
                cluster.add((x, y))
                points_history.append((x, y))
                r_max = max(r_max, math.hypot(x, y))
                particles_added += 1
                break
            
            step = moves[np.random.randint(0, 4)]
            x += step[0]
            y += step[1]
            steps_taken += 1

            if math.hypot(x, y) > r_kill:
                break

    return np.array(points_history)


import numpy as np
import matplotlib.pyplot as plt
from scipy.stats import linregress
from matplotlib.colors import LinearSegmentedColormap
import math

def simulate_dla(num_particles, max_steps, spawn_margin, kill_margin):
    cluster = {(0, 0)}
    points_history = [(0, 0)]
    r_max = 0
    moves = [(1, 1), (1, -1), (-1, 1), (-1, -1)]
    particles_added = 0

    while particles_added < num_particles:
        angle = np.random.uniform(0, 2 * np.pi)
        r_spawn = r_max + spawn_margin
        x = int(r_spawn * np.cos(angle))
        y = int(r_spawn * np.sin(angle))
        
        if (x + y) % 2 != 0:
            x += 1

        r_kill = r_max + kill_margin
        steps_taken = 0

        while True:
            if steps_taken >= max_steps:
                break

            stuck = False
            for dx, dy in moves:
                if (x + dx, y + dy) in cluster:
                    stuck = True
                    break
            
            if stuck:
                cluster.add((x, y))
                points_history.append((x, y))
                r_max = max(r_max, math.hypot(x, y))
                particles_added += 1
                break
            
            step = moves[np.random.randint(0, 4)]
            x += step[0]
            y += step[1]
            steps_taken += 1

            if math.hypot(x, y) > r_kill:
                break

    return np.array(points_history)


def select_scaling_window(log_sizes, log_counts, kappa=2.0, min_len=3):
    d = np.diff(log_counts) / np.diff(log_sizes)

    m = np.median(d)
    mad = np.median(np.abs(d - m))
    
    sigma = 1.4826 * mad
    if sigma < 1e-9:
        sigma = max(0.05 * abs(m), 1e-6)

    in_scaling = np.abs(d - m) <= kappa * sigma

    best_start, best_len = 0, 0
    cur_start, cur_len = None, 0
    for k, ok in enumerate(in_scaling):
        if ok:
            if cur_start is None:
                cur_start = k
            cur_len += 1
            if cur_len > best_len:
                best_start = cur_start
                best_len = cur_len
        else:
            cur_start, cur_len = None, 0

    if best_len >= min_len:
        return best_start, best_start + best_len
    return 0, len(log_sizes) - 1


def calculate_metric_dimension(points):
    x, y = points[:, 0], points[:, 1]
    
    x = x - np.min(x)
    y = y - np.min(y)
    max_range = max(np.max(x), np.max(y))
    
    scales = np.logspace(0.0, np.log10(max_range), num=35, endpoint=False)
    sizes = np.unique(np.floor(scales)).astype(int)
    sizes = sizes[sizes > 0]
    
    counts = []
    for size in sizes:
        bins_x = np.arange(0, max_range + size, size)
        bins_y = np.arange(0, max_range + size, size)
        H, _, _ = np.histogram2d(x, y, bins=(bins_x, bins_y))
        counts.append(np.sum(H > 0))
        
    log_sizes = np.log(1.0 / sizes)
    log_counts = np.log(np.asarray(counts, dtype=float))
    
    valid_indices = np.where((sizes >= 3) & (sizes <= max_range / 4))[0]
    
    best_score = -float('inf')
    best_start, best_end = 0, len(sizes)
    
    if len(valid_indices) >= 5:
        start_idx = valid_indices[0]
        end_idx = valid_indices[-1] + 1
        
        min_window = max(5, int((end_idx - start_idx) * 0.5)) 
        
        for start in range(start_idx, end_idx - min_window + 1):
            for end in range(start + min_window, end_idx + 1):
                ls_window = log_sizes[start:end]
                lc_window = log_counts[start:end]
                
                slope, intercept, r_value, _, _ = linregress(ls_window, lc_window)
                r2 = r_value ** 2
                
                penalty = 0.005 * ((end_idx - start_idx) - (end - start))
                score = r2 - penalty
                
                if score > best_score:
                    best_score = score
                    best_start = start
                    best_end = end
    else:
        best_start, best_end = 0, len(sizes)
        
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
        slope, intercept, r2 = 0, 0, 0

    return slope, intercept, r2, inlier_ls, inlier_lc, outlier_ls, outlier_lc


def visualize_results(results):
    num_runs = len(results)
    fig, axs = plt.subplots(2, num_runs, figsize=(6 * num_runs, 10))
    
    if num_runs == 1:
        axs = np.array([[axs[0]], [axs[1]]])

    cmap = LinearSegmentedColormap.from_list('blue_black', ['blue', 'black'])

    for col, res in enumerate(results):
        pts = res['points']
        n_pts, n_stps = res['n_points'], res['n_steps']
        s_margin, k_margin = res['spawn_margin'], res['kill_margin']

        ax_top = axs[0, col]
        sc = ax_top.scatter(pts[:, 0], pts[:, 1], c=range(len(pts)), cmap=cmap, s=5, marker='s')
        ax_top.set_title(f"DLA: {n_pts} точек\n(Шагов: {n_stps}, Spawn: +{s_margin}, Kill: +{k_margin})")
        ax_top.set_aspect('equal')
        plt.colorbar(sc, ax=ax_top, label="Время прилипания")

        ax_bot = axs[1, col]
        
        in_ls, in_lc = res['inlier_ls'], res['inlier_lc']
        out_ls, out_lc = res['outlier_ls'], res['outlier_lc']
        intercept, r2 = res['intercept'], res['r2']
        dim = res['dimension']
        
        if len(out_ls) > 0:
            ax_bot.plot(out_ls, out_lc, 'x', color='gray', label="Отброшенные точки")
            
        ax_bot.plot(in_ls, in_lc, 'o', color='blue', label="Рабочие точки")
        ax_bot.plot(in_ls, intercept + dim * in_ls, 'r-', label=f"Регрессия\n$D = {dim:.3f}$\n$R^2 = {r2:.4f}$")
        
        ax_bot.set_title(f"Оценка размерности (Запуск {col+1})")
        ax_bot.set_xlabel("log(1 / размер ячейки)")
        ax_bot.set_ylabel("log(кол-во непустых ячеек)")
        ax_bot.legend()
        ax_bot.grid(True)

    plt.tight_layout()
    plt.show()


def main():
    spawn_margin = 5
    kill_margin = 20

    runs = [
        [1000, 1000],
        [1000, 2000],
        [2000, 1000],
        [2000, 2000]
    ]

    results_data = []

    for idx, (n_points, n_steps) in enumerate(runs):
        print(f"[{idx+1}/{len(runs)}] Генерация {n_points} точек (лимит шагов: {n_steps})")

        points = simulate_dla(n_points, n_steps, spawn_margin, kill_margin)
        dim, intercept, r2, in_ls, in_lc, out_ls, out_lc = calculate_metric_dimension(points)
        
        results_data.append({
            'n_points': n_points,
            'n_steps': n_steps,
            'spawn_margin': spawn_margin,
            'kill_margin': kill_margin,
            'points': points,
            'dimension': dim,
            'intercept': intercept,
            'r2': r2,
            'inlier_ls': in_ls,
            'inlier_lc': in_lc,
            'outlier_ls': out_ls,
            'outlier_lc': out_lc
        })
    
    visualize_results(results_data)


if __name__ == "__main__":
    main()