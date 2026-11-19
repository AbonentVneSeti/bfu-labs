import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path


def initial_u(x):
    return x ** 2


def initial_ut(x):
    return 1.0


def left_boundary(t):
    return 0.0


def right_boundary(t):
    return 1.0


def make_initial_layers(x_vals, t_vals, dt, courant_sq):
    nt = len(t_vals) - 1
    nx = len(x_vals) - 1
    U = np.zeros((nt + 1, nx + 1))

    U[0, :] = initial_u(x_vals)
    U[0, 0] = left_boundary(t_vals[0])
    U[0, nx] = right_boundary(t_vals[0])

    U[1, 1:-1] = U[0, 1:-1] + dt * initial_ut(x_vals[1:-1])
    U[1, 0] = left_boundary(t_vals[1])
    U[1, nx] = right_boundary(t_vals[1])
    return U


def tridiagonal_solver(diag_low, diag_up, diag_center, rhs, bc_left, bc_right):
    n = len(rhs) + 1
    N = len(rhs) + 1
    alpha = np.zeros(N + 1)
    beta = np.zeros(N + 1)

    alpha[1] = 0.0
    beta[1] = bc_left
    for i in range(1, N):
        denom = diag_center - diag_low * alpha[i]
        alpha[i + 1] = diag_up / denom
        beta[i + 1] = (rhs[i - 1] + diag_low * beta[i]) / denom

    u = np.empty(N + 1)
    u[N] = bc_right
    for i in range(N - 1, 0, -1):
        u[i] = alpha[i + 1] * u[i + 1] + beta[i + 1]
    u[0] = bc_left
    return u


def explicit_cross_scheme(x_vals, t_vals, dt, dx, courant_sq):
    nt = len(t_vals) - 1
    nx = len(x_vals) - 1
    U = make_initial_layers(x_vals, t_vals, dt, courant_sq)

    for j in range(1, nt):
        i = np.arange(1, nx)
        U[j + 1, i] = (2 * U[j, i] - U[j - 1, i] +
                       courant_sq * (U[j, i + 1] - 2 * U[j, i] + U[j, i - 1]))
        U[j + 1, 0] = left_boundary(t_vals[j + 1])
        U[j + 1, nx] = right_boundary(t_vals[j + 1])
    return U


def implicit_standard(x_vals, t_vals, dt, dx, courant_sq):
    nt = len(t_vals) - 1
    nx = len(x_vals) - 1
    A = courant_sq
    C = 1.0 + 2.0 * courant_sq
    U = make_initial_layers(x_vals, t_vals, dt, courant_sq)

    for j in range(1, nt):
        rhs = 2 * U[j, 1:-1] - U[j - 1, 1:-1]
        bl = left_boundary(t_vals[j + 1])
        br = right_boundary(t_vals[j + 1])
        rhs[0] += A * bl
        rhs[-1] += A * br
        U[j + 1, :] = tridiagonal_solver(A, A, C, rhs, bl, br)
    return U


def implicit_weighted(x_vals, t_vals, dt, dx, courant_sq, sigma=0.25):
    nt = len(t_vals) - 1
    nx = len(x_vals) - 1
    A = sigma * courant_sq
    C = 1.0 + 2.0 * sigma * courant_sq
    U = make_initial_layers(x_vals, t_vals, dt, courant_sq)

    for j in range(1, nt):
        lapl_j = U[j, 2:] - 2 * U[j, 1:-1] + U[j, :-2]
        lapl_jm1 = U[j - 1, 2:] - 2 * U[j - 1, 1:-1] + U[j - 1, :-2]

        rhs = (2 * U[j, 1:-1] - U[j - 1, 1:-1] +
               (1 - 2 * sigma) * courant_sq * lapl_j +
               sigma * courant_sq * lapl_jm1)

        bl = left_boundary(t_vals[j + 1])
        br = right_boundary(t_vals[j + 1])
        rhs[0] += A * bl
        rhs[-1] += A * br
        U[j + 1, :] = tridiagonal_solver(A, A, C, rhs, bl, br)
    return U


def save_plots(solution, time_grid, space_grid, method_name, output_dir):
    times_to_plot = [0, 2, 4, 6, 8, 10]
    indices = [np.argmin(np.abs(time_grid - tc)) for tc in times_to_plot]

    plt.figure(figsize=(10, 6))
    for tt, idx in zip(times_to_plot, indices):
        plt.plot(space_grid, solution[idx], label=f"t = {tt}")
    plt.title(f"{method_name} (2D)")
    plt.xlabel("x")
    plt.ylabel("U(x,t)")
    plt.grid(True)
    plt.legend()
    plt.savefig(output_dir / f"{method_name.replace(' ', '_')}_2d.png")
    plt.close()

    X, T = np.meshgrid(space_grid, time_grid)
    fig = plt.figure(figsize=(12, 8))
    ax = fig.add_subplot(111, projection='3d')
    surf = ax.plot_surface(X, T, solution, rstride=1, cstride=1, cmap='plasma', edgecolor='none')
    ax.set_xlabel("x")
    ax.set_ylabel("t")
    ax.set_zlabel("U")
    #fig.colorbar(surf, ax=ax, shrink=0.5, aspect=5)
    ax.set_title(f"{method_name} (3D)")
    plt.savefig(output_dir / f"{method_name.replace(' ', '_')}_3d.png")
    plt.close()


def main():
    D = 1.0
    L = 1.0
    T_max = 10.0
    Nx = 20
    dx = L / Nx

    dt = dx / D
    Nt = int(np.ceil(T_max / dt))
    dt = T_max / Nt
    courant_sq = (D * dt / dx) ** 2

    x_vals = np.linspace(0.0, L, Nx + 1)
    t_vals = np.linspace(0.0, T_max, Nt + 1)

    sol_explicit = explicit_cross_scheme(x_vals, t_vals, dt, dx, courant_sq)
    sol_implicit1 = implicit_standard(x_vals, t_vals, dt, dx, courant_sq)
    sol_implicit2 = implicit_weighted(x_vals, t_vals, dt, dx, courant_sq, sigma=0.25)

    work_dir = Path(__file__).parent
    results_dir = work_dir / "Results"
    results_dir.mkdir(exist_ok=True)

    save_plots(sol_explicit, t_vals, x_vals, "Явный метод", results_dir)
    save_plots(sol_implicit1, t_vals, x_vals, "Неявный метод 1", results_dir)
    save_plots(sol_implicit2, t_vals, x_vals, "Неявный метод 2", results_dir)

    print(f"Графики сохранены в {results_dir}")

if __name__ == "__main__":
    main()