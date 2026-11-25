import numpy as np
import matplotlib.pyplot as plt
from matplotlib.widgets import Slider


def get_diffusivity(x):
    return x ** 2 + 1.0


def get_initial_condition(x):
    return (x ** 2) * ((10.0 - x) ** 2)


def get_initial_velocity(x):
    return np.zeros_like(x)


def calculate_t_max(x_min, x_max):
    integral_val = (x_max ** 3 / 3.0 + x_max) - (x_min ** 3 / 3.0 + x_min)
    d_avg = integral_val / (x_max - x_min)
    return float(30.0 / np.sqrt(d_avg))


def build_grid(nx, nt, x_min, x_max, t_min, t_max):
    x = np.linspace(x_min, x_max, nx + 1)
    t = np.linspace(t_min, t_max, nt + 1)
    h = float(x[1] - x[0])
    tau = float(t[1] - t[0])
    return x, t, h, tau


def solve_wave_explicit(x, t, h, tau, d_arr, u0, v0, bc_left, bc_right, clip_lim):
    nx = len(x) - 1
    nt = len(t) - 1

    u = np.zeros((nt + 1, nx + 1))
    u[0, :] = u0
    u[:, 0] = bc_left
    u[:, -1] = bc_right

    d_in = d_arr[1:-1]
    x_in = x[1:-1]
    u_xx0 = (u[0, 2:] - 2.0 * u[0, 1:-1] + u[0, :-2]) / (h ** 2)
    u[1, 1:-1] = u[0, 1:-1] + tau * v0[1:-1] + 0.5 * (tau ** 2) * (d_in * u_xx0 - x_in * u[0, 1:-1])

    r = (tau ** 2) * d_in / (h ** 2)
    c_mid = 2.0 - 2.0 * r - (tau ** 2) * x_in

    for n in range(1, nt):
        u_next = r * u[n, 2:] + c_mid * u[n, 1:-1] + r * u[n, :-2] - u[n - 1, 1:-1]
        u[n + 1, 1:-1] = np.clip(u_next, -clip_lim, clip_lim)

    tau_lim = 2.0 * h / np.sqrt(4.0 * np.max(d_arr) + np.max(x) * (h ** 2))
    c_max = float(tau / tau_lim)
    return u, c_max


def calculate_l2_norm(diff_arr):
    return float(np.sqrt(np.mean(diff_arr ** 2)))


def calculate_l1_norm(diff_arr):
    return float(np.mean(np.abs(diff_arr)))


def run_all_variants(grid_variants, t_max, cfg):
    results = []

    for var in grid_variants:
        nx, nt = var["nx"], var["nt"]
        x, t, h, tau = build_grid(nx, nt, cfg["x_min"], cfg["x_max"], cfg["t_min"], t_max)

        u_num, c_max = solve_wave_explicit(
            x, t, h, tau,
            get_diffusivity(x), get_initial_condition(x), get_initial_velocity(x),
            0.0, 0.0, cfg["max_abs_clip"]
        )

        is_stable = c_max < cfg["courant_limit"]

        results.append({
            "name": var["name"],
            "nx": nx,
            "nt": nt,
            "x": x,
            "t": t,
            "h": h,
            "tau": tau,
            "c_max": c_max,
            "is_stable": is_stable,
            "u_num": u_num,
        })

    return results


def compute_runge_convergence(results):
    stable_nested = [r for r in results if r["is_stable"]]

    pairs = []
    for k in range(len(stable_nested) - 1):
        r_coarse = stable_nested[k]
        r_fine = stable_nested[k + 1]

        step_x = r_fine["nx"] // r_coarse["nx"]
        step_t = r_fine["nt"] // r_coarse["nt"]

        diff = np.abs(r_coarse["u_num"] - r_fine["u_num"][::step_t, ::step_x])
        err_l1 = calculate_l1_norm(diff)
        err_l2 = calculate_l2_norm(diff)
        err_inf = float(np.max(diff))

        pairs.append({
            "pair_name": f"{r_coarse['name']} -> {r_fine['name']}",
            "nx_coarse": r_coarse["nx"],
            "nx_fine": r_fine["nx"],
            "h_coarse": r_coarse["h"],
            "tau_coarse": r_coarse["tau"],
            "err_l1": err_l1,
            "err_l2": err_l2,
            "err_inf": err_inf,
            "p_l1": None,
            "p_l2": None,
            "p_inf": None,
        })

    for k in range(1, len(pairs)):
        pairs[k]["p_l1"] = float(np.log2(pairs[k - 1]["err_l1"] / pairs[k]["err_l1"]))
        pairs[k]["p_l2"] = float(np.log2(pairs[k - 1]["err_l2"] / pairs[k]["err_l2"]))
        pairs[k]["p_inf"] = float(np.log2(pairs[k - 1]["err_inf"] / pairs[k]["err_inf"]))

    return pairs


def print_summary_table(results, runge_pairs, t_max, cfg):
    print(f"Время моделирования: t_max = {t_max:.6f} с")
    print(f"Условие устойчивости явной схемы: C_max < {cfg['courant_limit']}\n")

    header = (
        f"{'Вариант':<12} | {'Nx':<5} | {'Nt':<5} | {'h':<7} | {'tau':<8} | "
        f"{'C_max':<6} | {'Устойчивость':<14} | {'max|U|':<10}"
    )
    print(header)
    print("-" * len(header))

    for r in results:
        status = "Устойчива" if r["is_stable"] else "НЕУСТОЙЧИВА"
        max_val = float(np.max(np.abs(r["u_num"])))
        print(
            f"{r['name']:<12} | {r['nx']:<5d} | {r['nt']:<5d} | {r['h']:<7.4f} | "
            f"{r['tau']:<8.5f} | {r['c_max']:<6.3f} | {status:<14} | {max_val:<10.2f}"
        )

    print("\nПроверка порядка аппроксимации методом Рунге (вложенные устойчивые сетки):")
    r_header = (
        f"{'Пара сеток':<24} | {'h_груб':<7} | {'eps_L1':<11} | {'p_L1':<6} | "
        f"{'eps_L2':<11} | {'p_L2':<6} | {'eps_Inf':<11} | {'p_Inf':<6}"
    )
    print(r_header)
    print("-" * len(r_header))

    for p in runge_pairs:
        p1_str = f"{p['p_l1']:.3f}" if p["p_l1"] is not None else "  -   "
        p2_str = f"{p['p_l2']:.3f}" if p["p_l2"] is not None else "  -   "
        pi_str = f"{p['p_inf']:.3f}" if p["p_inf"] is not None else "  -   "
        print(
            f"{p['pair_name']:<24} | {p['h_coarse']:<7.4f} | {p['err_l1']:<11.4e} | {p1_str:<6} | "
            f"{p['err_l2']:<11.4e} | {p2_str:<6} | {p['err_inf']:<11.4e} | {pi_str:<6}"
        )


def plot_direct_and_runge_interactive(results, runge_pairs, t_max, cfg):
    plt.rcParams.update({"font.size": 9.5})
    fig, (ax_sol, ax_runge) = plt.subplots(1, 2, figsize=cfg["fig_size"])
    plt.subplots_adjust(left=0.06, right=0.98, top=0.86, bottom=0.18, wspace=0.22)

    t_init = cfg["t_initial_slider"]
    fig.suptitle(
        "Прямая задача: сравнение всех сеток на одном графике и проверка аппроксимации по Рунге",
        fontsize=13,
        fontweight="bold",
    )

    styles = [
        {"ls": ":",  "lw": 1.6, "color": "#1f77b4"},
        {"ls": "--", "lw": 1.7, "color": "#2ca02c"},
        {"ls": "-.", "lw": 1.8, "color": "#9467bd"},
        {"ls": "-",  "lw": 2.2, "color": "#111111"},
        {"ls": "--", "lw": 1.3, "color": "#d62728"},
    ]

    lines = []
    for i, r in enumerate(results):
        idx = int(np.argmin(np.abs(r["t"] - t_init)))
        status_tag = "уст." if r["is_stable"] else "НЕУСТ."
        lbl = f"{r['name']} (Nx={r['nx']}, h={r['h']:.3f}, C={r['c_max']:.2f}, {status_tag})"
        st = styles[i % len(styles)]
        line, = ax_sol.plot(
            r["x"], r["u_num"][idx, :],
            ls=st["ls"], lw=st["lw"], color=st["color"], label=lbl
        )
        lines.append(line)

    ax_sol.set_title(f"Профили решения U(t, x) при t = {t_init:.2f} с")
    ax_sol.set_xlabel("Координата x")
    ax_sol.set_ylabel("U(t, x)")
    ax_sol.set_xlim(cfg["x_min"], cfg["x_max"])
    ax_sol.set_ylim(cfg["sol_ylim"])
    ax_sol.grid(True, alpha=0.4)
    ax_sol.legend(loc="upper right", fontsize=8)

    h_arr = np.array([p["h_coarse"] for p in runge_pairs])
    eps_l1_arr = np.array([p["err_l1"] for p in runge_pairs])
    eps_l2_arr = np.array([p["err_l2"] for p in runge_pairs])
    ref_line = eps_l2_arr[0] * ((h_arr / h_arr[0]) ** 2)

    valid_p1 = [p["p_l1"] for p in runge_pairs if p["p_l1"] is not None]
    valid_p2 = [p["p_l2"] for p in runge_pairs if p["p_l2"] is not None]
    p1_mean = float(np.mean(valid_p1))
    p2_mean = float(np.mean(valid_p2))

    ax_runge.loglog(h_arr, eps_l1_arr, "go-", lw=2.0, markersize=7, label=f"Рунге L1-норма (p ≈ {p1_mean:.2f})")
    ax_runge.loglog(h_arr, eps_l2_arr, "bs-", lw=2.0, markersize=7, label=f"Рунге L2-норма (p ≈ {p2_mean:.2f})")
    ax_runge.loglog(h_arr, ref_line, "k--", lw=1.6, label="Теория O(h²), наклон = 2")

    ax_runge.set_title("Подтверждение порядка аппроксимации методом Рунге")
    ax_runge.set_xlabel("Шаг сетки h (логарифмическая шкала)")
    ax_runge.set_ylabel("Разность вложенных сеток ||u_h - u_{h/2}||")
    ax_runge.grid(True, which="both", alpha=0.4)
    ax_runge.legend(loc="upper left", fontsize=8.5)

    ax_slider = fig.add_axes(cfg["slider_rect"])
    time_slider = Slider(
        ax=ax_slider,
        label="Время t (с): ",
        valmin=cfg["t_min"],
        valmax=t_max,
        valinit=t_init,
        valstep=cfg["slider_step"],
        color="#2ca02c",
    )

    def update(t_val):
        for i, r in enumerate(results):
            idx = int(np.argmin(np.abs(r["t"] - t_val)))
            lines[i].set_ydata(r["u_num"][idx, :])
        ax_sol.set_title(f"Профили решения U(t, x) при t = {t_val:.2f} с")
        fig.canvas.draw_idle()

    time_slider.on_changed(update)
    return fig, time_slider


def main():
    config = {
        "x_min": 0.0,
        "x_max": 10.0,
        "t_min": 0.0,
        "courant_limit": 1.0,
        "max_abs_clip": 2000.0,
        "sol_ylim": (-750.0, 750.0),
        "t_initial_slider": 1.10,
        "slider_step": 0.02,
        "slider_rect": [0.18, 0.04, 0.65, 0.035],
        "fig_size": (16, 7.2),
    }

    grid_variants = [
        {"name": "Вариант 1", "nx": 25,  "nt": 150},
        {"name": "Вариант 2", "nx": 50,  "nt": 300},
        {"name": "Вариант 3", "nx": 100, "nt": 600},
        {"name": "Вариант 4", "nx": 200, "nt": 1200},
        {"name": "Вариант 5", "nx": 100, "nt": 480},
    ]

    t_max = calculate_t_max(config["x_min"], config["x_max"])
    results = run_all_variants(grid_variants, t_max, config)
    runge_pairs = compute_runge_convergence(results)

    print_summary_table(results, runge_pairs, t_max, config)
    fig, slider = plot_direct_and_runge_interactive(results, runge_pairs, t_max, config)

    plt.show()


if __name__ == "__main__":
    main()