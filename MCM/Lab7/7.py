import numpy as np
import matplotlib.pyplot as plt
from scipy.integrate import odeint


def lotka_volterra(state, t, r, a, q, f):
    N, C = state
    dN_dt = r * N - a * C * N
    dC_dt = f * a * C * N - q * C
    return [dN_dt, dC_dt]


r = 5.0
a = 0.1
q = 2.0
N0, C0 = 100.0, 6.0

scenarios = [
    {'f': 0.1, 'title': '1. f = 0.1'},
    {'f': 0.15, 'title': '2. f = 0.15'},
    {'f': 0.2, 'title': '3. f = 0.2'},
    {'f': 0.5, 'title': '4. f = 0.5'},
    {'f': 2.0, 'title': '5. f = 2.0'}
]

t = np.linspace(0, 8, 2000)

for scenario in scenarios:
    f = scenario['f']
    n_star = q / (f * a)
    c_star = r / a

    solution = odeint(lotka_volterra, [N0, C0], t, args=(r, a, q, f), rtol=1e-9, atol=1e-9)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 6))
    fig.suptitle(scenario['title'], fontsize=15, fontweight='bold')

    ax1.plot(t, solution[:, 0], 'b-', linewidth=1.8, label='Жертвы (N)')
    ax1.plot(t, solution[:, 1], 'r-', linewidth=1.8, label='Хищники (C)')
    ax1.axhline(n_star, color='b', linestyle=':', alpha=0.6, label=f'N* = {n_star:.1f}')
    ax1.axhline(c_star, color='r', linestyle=':', alpha=0.6, label=f'C* = {c_star:.1f}')
    ax1.set_xlabel('Время (t)')
    ax1.set_ylabel('Численность')
    ax1.set_title('Зависимость численности от времени')
    ax1.grid(True, linestyle='--', alpha=0.6)
    ax1.legend(loc='upper right')

    n_max_plot = max(np.max(solution[:, 0]), n_star, N0) * 1.15
    c_max_plot = max(np.max(solution[:, 1]), c_star, C0) * 1.15

    N_grid, C_grid = np.meshgrid(
        np.linspace(0, n_max_plot, 20),
        np.linspace(0, c_max_plot, 20)
    )

    u, v = np.zeros(N_grid.shape), np.zeros(C_grid.shape)
    for i in range(N_grid.shape[0]):
        for j in range(N_grid.shape[1]):
            rates = lotka_volterra([N_grid[i, j], C_grid[i, j]], 0, r, a, q, f)
            u[i, j] = rates[0]
            v[i, j] = rates[1]

    norm = np.hypot(u, v)
    norm[norm == 0] = 1
    u = u / norm
    v = v / norm

    ax2.quiver(N_grid, C_grid, u, v, color='gray', alpha=0.5, scale=30)

    ax2.axhline(c_star, color='b', linestyle='--', linewidth=2, label=f'Изоклина dN/dt = 0 (C* = {c_star:.0f})')
    ax2.axvline(n_star, color='r', linestyle='--', linewidth=2, label=f'Изоклина dC/dt = 0 (N* = {n_star:.1f})')
    ax2.axhline(0, color='gray', linewidth=0.8, alpha=0.6)
    ax2.axvline(0, color='gray', linewidth=0.8, alpha=0.6)

    ax2.plot(solution[:, 0], solution[:, 1], 'k-', linewidth=1.6, label='Фазовая траектория')
    ax2.plot(N0, C0, 'go', markersize=7, zorder=5, label='Начальная точка (100; 6)')

    arrow_indices = [80, 220, 380, 540]
    for idx in arrow_indices:
        ax2.annotate(
            '',
            xy=(solution[idx + 1, 0], solution[idx + 1, 1]),
            xytext=(solution[idx, 0], solution[idx, 1]),
            arrowprops=dict(arrowstyle='->', color='k', lw=2, mutation_scale=15)
        )

    singular_points = [(0, 0), (n_star, c_star)]
    for idx_sp, sp in enumerate(singular_points):
        lbl = 'Особые точки O(0;0), M*(N*;C*)' if idx_sp == 0 else None
        ax2.plot(sp[0], sp[1], 'ro', markersize=8, markeredgecolor='black', zorder=6, label=lbl)

    ax2.set_xlim(-0.03 * n_max_plot, n_max_plot)
    ax2.set_ylim(-0.03 * c_max_plot, c_max_plot)
    ax2.set_xlabel('Численность жертв (N)')
    ax2.set_ylabel('Численность хищников (C)')
    ax2.set_title('Фазовый портрет')
    ax2.grid(True, linestyle='--', alpha=0.6)
    ax2.legend(loc='upper right')

    plt.tight_layout()
    plt.show()