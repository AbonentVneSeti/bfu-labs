import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
import pandas as pd

WORKDIR = Path(__file__).parent
if not Path.exists(Path(fr'{WORKDIR}\Results')):
    Path.mkdir(Path(fr'{WORKDIR}\Results'))

U_left = 1.0
U_right = 0.0
shock_speed = (U_left + U_right) / 2.0


def initial_condition(x: np.ndarray) -> np.ndarray:
    return np.where(x < 0.5, U_left, U_right)


def exact_solution(x: np.ndarray, t: float) -> np.ndarray:
    shock_pos = 0.5 + shock_speed * t
    if shock_pos <= 1.0:
        return np.where(x < shock_pos, U_left, U_right)
    return np.full_like(x, U_left)


def flux(u: float) -> float:
    return 0.5 * u ** 2


def solve_viscosity(nu: float = 0.01) -> np.ndarray:
    U = initial_condition(x)
    for _ in range(nt):
        U_new = U.copy()
        for i in range(1, nx - 1):
            convection = (flux(U[i + 1]) - flux(U[i - 1])) / (2 * dx)
            diffusion = nu * (U[i + 1] - 2 * U[i] + U[i - 1]) / dx ** 2
            U_new[i] = U[i] - dt * convection + dt * diffusion
        U_new[0] = U_new[1]
        U_new[-1] = U_new[-2]
        if np.any(np.isnan(U_new)) or np.any(np.isinf(U_new)):
            raise RuntimeError("Неустойчивость в методе вязкости")
        U = U_new.copy()
    return U


def solve_conservative() -> np.ndarray:
    U = initial_condition(x)
    for _ in range(nt):
        U_new = U.copy()
        for i in range(1, nx - 1):
            U_new[i] = 0.5 * (U[i + 1] + U[i - 1]) \
                       - dt / (2 * dx) * (flux(U[i + 1]) - flux(U[i - 1]))
        U_new[0] = U_new[1]
        U_new[-1] = U_new[-2]
        if np.any(np.isnan(U_new)) or np.any(np.isinf(U_new)):
            raise RuntimeError("Неустойчивость в консервативной схеме")
        U = U_new.copy()
    return U


def solve_viscosity_3d(nu: float = 0.01) -> np.ndarray:
    U = initial_condition(x)
    history = [U.copy()]
    for step in range(nt):
        U_new = U.copy()
        for i in range(1, nx - 1):
            convection = (flux(U[i + 1]) - flux(U[i - 1])) / (2 * dx)
            diffusion = nu * (U[i + 1] - 2 * U[i] + U[i - 1]) / dx ** 2
            U_new[i] = U[i] - dt * convection + dt * diffusion
        U_new[0] = U_new[1]
        U_new[-1] = U_new[-2]
        if np.any(np.isnan(U_new)) or np.any(np.isinf(U_new)):
            raise RuntimeError("Неустойчивость в 3D вязкости")
        U = U_new.copy()
        history.append(U.copy())
    return np.array(history)


def solve_conservative_3d() -> np.ndarray:
    U = initial_condition(x)
    history = [U.copy()]
    for step in range(nt):
        U_new = U.copy()
        for i in range(1, nx - 1):
            U_new[i] = 0.5 * (U[i + 1] + U[i - 1]) \
                       - dt / (2 * dx) * (flux(U[i + 1]) - flux(U[i - 1]))
        U_new[0] = U_new[1]
        U_new[-1] = U_new[-2]
        if np.any(np.isnan(U_new)) or np.any(np.isinf(U_new)):
            raise RuntimeError("Неустойчивость в 3D консервативной")
        U = U_new.copy()
        history.append(U.copy())
    return np.array(history)


def plot(U_init: np.ndarray, U_con: np.ndarray, u_exact: np.ndarray, title: str, filename: str) -> None:
    plt.figure(figsize=(8, 5))
    plt.plot(x, U_init, '--', label="Начальное условие")
    plt.plot(x, U_con, label=title)
    plt.plot(x, u_exact, 'b-', lw=2, label='Точное решение')
    plt.title(title)
    plt.xlabel("x")
    plt.ylabel("U")
    plt.grid()
    plt.legend()
    plt.savefig(f"{WORKDIR}/Results/{filename}.png", dpi=150)
    plt.close()


def plot3d(U_3d: np.ndarray, title: str, filename: str) -> None:
    t_vals = np.linspace(0, total_time, nt + 1)
    X, T = np.meshgrid(x, t_vals)
    fig = plt.figure(figsize=(10, 6))
    ax = fig.add_subplot(111, projection='3d')
    ax.plot_surface(X, T, U_3d, cmap='plasma', edgecolor='none', alpha=0.9)
    ax.set_title(f"{title} (3D)")
    ax.set_xlabel("x")
    ax.set_ylabel("t")
    ax.set_zlabel("U")
    plt.savefig(f"{WORKDIR}/Results/{filename}3d.png", dpi=150)
    plt.close()


def table(U_3d: np.ndarray, filename: str) -> None:
    t_desired = np.arange(0.0, 1.01, 0.1)
    x_desired = np.arange(0.0, 1.01, 0.1)

    t_actual = np.linspace(0, total_time, nt + 1)
    x_actual = np.linspace(x_start, x_end, nx)

    t_indices = [np.argmin(np.abs(t_actual - t_val)) for t_val in t_desired]
    x_indices = [np.argmin(np.abs(x_actual - x_val)) for x_val in x_desired]

    U_sub = U_3d[t_indices, :][:, x_indices]

    df = pd.DataFrame(U_sub,
                      columns=[f"{x:.3f}".rjust(7, ' ') for x in x_desired],
                      index=[f"{t:.3f}" for t in t_desired])
    df.to_csv(f"{WORKDIR}/Results/{filename}.csv", sep='\t', float_format="%.3f")


if __name__ == "__main__":
    nx = 200
    x_start, x_end = 0, 1
    x = np.linspace(x_start, x_end, nx)
    dx = (x_end - x_start) / nx
    Umax = max(U_left, U_right)
    dt = 0.001
    total_time = 1.0
    nt = int(total_time / dt)

    nu_visc = 0.01

    print(f"dx = {dx:.5f}, dt = {dt:.5f}, nt = {nt}, nu = {nu_visc}")

    U_visc = solve_viscosity(nu=nu_visc)
    U_con = solve_conservative()

    U_init = initial_condition(x)
    U_exact = exact_solution(x, total_time)

    U_visc_3d = solve_viscosity_3d(nu=nu_visc)
    U_con_3d = solve_conservative_3d()

    plot(U_init, U_con, U_exact, "Консервативная схема", "conservative")
    plot(U_init, U_visc, U_exact, "Искусственная вязкость", "viscosity")
    plot3d(U_con_3d, "Консервативная схема", "conservative")
    plot3d(U_visc_3d, "Искусственная вязкость", "viscosity")

    table(U_con_3d, "conservative_3d")
    table(U_visc_3d, "viscosity_3d")

    print("Расчёт завершён успешно")

    err_con = np.max(np.abs(U_con - exact_solution(x, total_time)))
    err_visc = np.max(np.abs(U_visc - exact_solution(x, total_time)))
    print(f"Погрешность консервативной: {err_con:.5f}, вязкости: {err_visc:.5f}")