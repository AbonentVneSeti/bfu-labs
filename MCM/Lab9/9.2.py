import numpy as np
import matplotlib.pyplot as plt


def get_diffusivity(x):
    return x ** 2 + 1.0


def get_initial_condition(x):
    return (x ** 2) * ((10.0 - x) ** 2)


def get_initial_velocity(x):
    return np.zeros_like(x)


def get_boundary_regime_true(t, t_max):
    return 120.0 * np.sin(2.0 * np.pi * t / t_max) * (np.sin(np.pi * t / t_max) ** 2)


def calculate_t_max(x_min, x_max):
    integral_val = (x_max ** 3 / 3.0 + x_max) - (x_min ** 3 / 3.0 + x_min)
    d_avg = integral_val / (x_max - x_min)
    return float(30.0 / np.sqrt(d_avg))


def calculate_travel_delay(x_sensor, x_max):
    num = x_max + np.sqrt(x_max ** 2 + 1.0)
    den = x_sensor + np.sqrt(x_sensor ** 2 + 1.0)
    return float(np.log(num / den))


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

    return u


def compute_final_velocity(u, x, h, tau, d_arr):
    f2 = np.zeros_like(x)
    u_xx_m = (u[-1, 2:] - 2.0 * u[-1, 1:-1] + u[-1, :-2]) / (h ** 2)
    f2[1:-1] = (u[-1, 1:-1] - u[-2, 1:-1]) / tau + 0.5 * tau * (d_arr[1:-1] * u_xx_m - x[1:-1] * u[-1, 1:-1])
    return f2


def solve_inverse_retrospective(x, t, h, tau, d_arr, f1, f2, clip_lim):
    nt = len(t) - 1
    u_back = np.zeros((nt + 1, len(x)))
    u_back[-1, :] = f1
    u_back[:, 0] = 0.0
    u_back[:, -1] = 0.0

    d_in = d_arr[1:-1]
    x_in = x[1:-1]
    u_xx_m = (u_back[-1, 2:] - 2.0 * u_back[-1, 1:-1] + u_back[-1, :-2]) / (h ** 2)
    u_back[-2, 1:-1] = (
        u_back[-1, 1:-1]
        - tau * f2[1:-1]
        + 0.5 * (tau ** 2) * (d_in * u_xx_m - x_in * u_back[-1, 1:-1])
    )

    r = (tau ** 2) * d_in / (h ** 2)
    c_mid = 2.0 - 2.0 * r - (tau ** 2) * x_in

    for n in range(nt - 1, 0, -1):
        u_prev = r * u_back[n, 2:] + c_mid * u_back[n, 1:-1] + r * u_back[n, :-2] - u_back[n + 1, 1:-1]
        u_back[n - 1, 1:-1] = np.clip(u_prev, -clip_lim, clip_lim)

    u_xx0 = (u_back[0, 2:] - 2.0 * u_back[0, 1:-1] + u_back[0, :-2]) / (h ** 2)
    v0_rec = np.zeros_like(x)
    v0_rec[1:-1] = (u_back[1, 1:-1] - u_back[0, 1:-1]) / tau - 0.5 * tau * (d_in * u_xx0 - x_in * u_back[0, 1:-1])
    return u_back[0, :], v0_rec


def solve_inverse_coefficient(x, h, tau, u_meas, noise_std, beta_reg):
    nx = len(x) - 1
    nt = u_meas.shape[0] - 1

    u_tt = (u_meas[2:, 1:-1] - 2.0 * u_meas[1:-1, 1:-1] + u_meas[:-2, 1:-1]) / (tau ** 2)
    u_xx = (u_meas[1:-1, 2:] - 2.0 * u_meas[1:-1, 1:-1] + u_meas[1:-1, :-2]) / (h ** 2)
    rhs_term = u_tt + x[1:-1][None, :] * u_meas[1:-1, 1:-1]

    num = np.sum(rhs_term * u_xx, axis=0)
    den = np.sum(u_xx ** 2, axis=0)

    d_unreg = np.zeros(nx + 1)
    d_unreg[1:-1] = num / np.maximum(den, 1e-12)
    d_unreg[0] = 2.0 * d_unreg[1] - d_unreg[2]
    d_unreg[-1] = 2.0 * d_unreg[-2] - d_unreg[-3]

    num_corr = num - (nt - 1) * 4.0 * (noise_std ** 2) / ((tau ** 2) * (h ** 2))
    den_corr = np.maximum(den - (nt - 1) * 6.0 * (noise_std ** 2) / (h ** 4), 1e-6)

    w_diag = np.zeros(nx + 1)
    b_vec = np.zeros(nx + 1)
    w_diag[1:-1] = den_corr
    b_vec[1:-1] = num_corr

    l2 = np.zeros((nx - 1, nx + 1))
    for j in range(nx - 1):
        l2[j, j] = 1.0 / (h ** 2)
        l2[j, j + 1] = -2.0 / (h ** 2)
        l2[j, j + 2] = 1.0 / (h ** 2)

    mat = np.diag(w_diag) + beta_reg * (l2.T @ l2)
    d_reg = np.linalg.solve(mat, b_vec)
    return d_unreg, d_reg


def solve_inverse_boundary(x, t, h, tau, d_arr, u0, v0, j_sensor, g_meas, alpha_reg, clip_lim):
    nt = len(t) - 1
    u_zero = solve_wave_explicit(x, t, h, tau, d_arr, u0, v0, 0.0, 0.0, clip_lim)
    g_tilde = g_meas[1:] - u_zero[1:, j_sensor]

    bc_imp = np.zeros(nt + 1)
    bc_imp[1] = 1.0
    w_imp = solve_wave_explicit(x, t, h, tau, d_arr, np.zeros_like(x), np.zeros_like(x), 0.0, bc_imp, clip_lim)
    h_resp = w_imp[1:, j_sensor]

    idx = np.arange(nt)
    diff_idx = idx[:, None] - idx[None, :]
    mat_a = np.where(diff_idx >= 0, h_resp[np.maximum(diff_idx, 0)], 0.0)

    l1 = np.zeros((nt, nt))
    for n in range(nt):
        l1[n, n] = 1.0 / tau
        if n > 0:
            l1[n, n - 1] = -1.0 / tau

    reg_op = l1.T @ l1
    ata = mat_a.T @ mat_a
    atg = mat_a.T @ g_tilde

    mu_raw = np.linalg.solve(ata + 1e-10 * reg_op, atg)
    mu_reg = np.linalg.solve(ata + alpha_reg * reg_op, atg)

    return np.concatenate(([0.0], mu_raw)), np.concatenate(([0.0], mu_reg)), u_zero[:, j_sensor]


def calculate_rmse(arr_a, arr_b):
    return float(np.sqrt(np.mean((arr_a - arr_b) ** 2)))


def solve_all_inverse_problems(t_max, cfg):
    x, t, h, tau = build_grid(
        cfg["nx"], cfg["nt"], cfg["x_min"], cfg["x_max"], cfg["t_min"], t_max
    )
    d_true = get_diffusivity(x)
    u0_true = get_initial_condition(x)
    v0_true = get_initial_velocity(x)

    u_dir = solve_wave_explicit(x, t, h, tau, d_true, u0_true, v0_true, 0.0, 0.0, cfg["max_abs_clip"])
    f1_exact = u_dir[-1, :].copy()
    f2_exact = compute_final_velocity(u_dir, x, h, tau, d_true)

    rng = np.random.default_rng(cfg["rng_seed"])

    u0_rec_exact, v0_rec_exact = solve_inverse_retrospective(
        x, t, h, tau, d_true, f1_exact, f2_exact, cfg["max_abs_clip"]
    )

    f1_noisy = f1_exact + rng.normal(0.0, cfg["inv1_noise_f1"], size=f1_exact.shape)
    f1_noisy[0] = 0.0
    f1_noisy[-1] = 0.0
    f2_noisy = f2_exact + rng.normal(0.0, cfg["inv1_noise_f2"], size=f2_exact.shape)
    f2_noisy[0] = 0.0
    f2_noisy[-1] = 0.0
    u0_rec_noisy, v0_rec_noisy = solve_inverse_retrospective(
        x, t, h, tau, d_true, f1_noisy, f2_noisy, cfg["max_abs_clip"]
    )

    u_meas_noisy = u_dir + rng.normal(0.0, cfg["inv2_noise_u"], size=u_dir.shape)
    u_meas_noisy[:, 0] = 0.0
    u_meas_noisy[:, -1] = 0.0
    d_unreg, d_reg = solve_inverse_coefficient(
        x, h, tau, u_meas_noisy, cfg["inv2_noise_u"], cfg["inv2_beta_reg"]
    )

    j_sensor = cfg["inv3_sensor_idx"]
    x_sensor = float(x[j_sensor])
    t_delay = calculate_travel_delay(x_sensor, cfg["x_max"])
    t_obs = t_max - t_delay

    mu_true = get_boundary_regime_true(t, t_max)
    u_with_bc = solve_wave_explicit(x, t, h, tau, d_true, u0_true, v0_true, 0.0, mu_true, cfg["max_abs_clip"])
    g_noisy = u_with_bc[:, j_sensor] + rng.normal(0.0, cfg["inv3_noise_g"], size=len(t))

    mu_raw, mu_reg, g_zero = solve_inverse_boundary(
        x, t, h, tau, d_true, u0_true, v0_true, j_sensor, g_noisy, cfg["inv3_alpha_reg"], cfg["max_abs_clip"]
    )

    return {
        "x": x,
        "t": t,
        "d_true": d_true,
        "u0_true": u0_true,
        "v0_true": v0_true,
        "u0_rec_exact": u0_rec_exact,
        "v0_rec_exact": v0_rec_exact,
        "u0_rec_noisy": u0_rec_noisy,
        "v0_rec_noisy": v0_rec_noisy,
        "d_unreg": d_unreg,
        "d_reg": d_reg,
        "x_sensor": x_sensor,
        "t_delay": t_delay,
        "t_obs": t_obs,
        "mu_true": mu_true,
        "mu_raw": mu_raw,
        "mu_reg": mu_reg,
        "g_noisy": g_noisy,
        "g_zero": g_zero,
    }


def print_inverse_summary(inv_data, t_max):
    obs_mask = inv_data["t"] <= inv_data["t_obs"]

    print(f"Время моделирования: t_max = {t_max:.6f} с")
    print(f"Время запаздывания сигнала до датчика (x*={inv_data['x_sensor']:.1f}): t_зап = {inv_data['t_delay']:.6f} с")
    print(f"Граница интервала наблюдаемости: t_набл = {inv_data['t_obs']:.6f} с\n")

    header = f"{'Обратная задача':<32} | {'Статус по Адамару':<18} | {'Метод':<24} | {'СКО (RMSE)':<12} | {'Max ошибка':<12}"
    print(header)
    print("-" * len(header))

    rows = [
        ("1. Ретроспективная (без шума)", "КОРРЕКТНА", "Обратный ход по времени",
         calculate_rmse(inv_data["u0_rec_exact"], inv_data["u0_true"]),
         float(np.max(np.abs(inv_data["u0_rec_exact"] - inv_data["u0_true"])))),
        ("1. Ретроспективная (с шумом)", "КОРРЕКТНА", "Обратный ход по времени",
         calculate_rmse(inv_data["u0_rec_noisy"], inv_data["u0_true"]),
         float(np.max(np.abs(inv_data["u0_rec_noisy"] - inv_data["u0_true"])))),
        ("2. Коэффициентная D(x)", "НЕКОРРЕКТНА", "МНК без регуляризации",
         calculate_rmse(inv_data["d_unreg"], inv_data["d_true"]),
         float(np.max(np.abs(inv_data["d_unreg"] - inv_data["d_true"])))),
        ("2. Коэффициентная D(x)", "НЕКОРРЕКТНА", "Регуляризация Тихонова",
         calculate_rmse(inv_data["d_reg"], inv_data["d_true"]),
         float(np.max(np.abs(inv_data["d_reg"] - inv_data["d_true"])))),
        ("3. Граничная mu(t) [набл.]", "НЕКОРРЕКТНА", "СЛАУ без регуляризации",
         calculate_rmse(inv_data["mu_raw"][obs_mask], inv_data["mu_true"][obs_mask]),
         float(np.max(np.abs(inv_data["mu_raw"][obs_mask] - inv_data["mu_true"][obs_mask])))),
        ("3. Граничная mu(t) [набл.]", "НЕКОРРЕКТНА", "Регуляризация Тихонова",
         calculate_rmse(inv_data["mu_reg"][obs_mask], inv_data["mu_true"][obs_mask]),
         float(np.max(np.abs(inv_data["mu_reg"][obs_mask] - inv_data["mu_true"][obs_mask])))),
    ]

    for name, status, method, rmse_val, max_val in rows:
        print(f"{name:<32} | {status:<18} | {method:<24} | {rmse_val:<12.4e} | {max_val:<12.4e}")


def plot_inverse_problems(inv_data, cfg):
    plt.rcParams.update({"font.size": 9.5})
    fig, axes = plt.subplots(2, 2, figsize=cfg["fig_size"])
    plt.subplots_adjust(left=0.06, right=0.98, top=0.90, bottom=0.08, hspace=0.34, wspace=0.22)

    fig.suptitle(
        "Решение трёх существенно различных обратных задач и исследование их корректности",
        fontsize=13,
        fontweight="bold",
    )

    x = inv_data["x"]
    t = inv_data["t"]

    ax1 = axes[0, 0]
    ax1.plot(x, inv_data["u0_true"], "k-", lw=2.2, label="Истинное U(0, x)")
    ax1.plot(x, inv_data["u0_rec_exact"], "g--", lw=1.8, label="Обратный ход (точные f1, f2)")
    ax1.plot(x, inv_data["u0_rec_noisy"], "b-.", lw=1.5, label="Обратный ход (шум в f1, f2)")
    ax1.set_title("Задача 1: Ретроспективная (КОРРЕКТНА по Адамару)", fontsize=10.5)
    ax1.set_xlabel("Координата x")
    ax1.set_ylabel("Начальный профиль U(0, x)")
    ax1.grid(True, alpha=0.4)
    ax1.legend(loc="upper right", fontsize=8.5)

    ax2 = axes[0, 1]
    ax2.plot(x, inv_data["d_true"], "k-", lw=2.2, label="Истинный коэффициент D(x) = x² + 1")
    ax2.plot(x, inv_data["d_unreg"], "r:", lw=1.2, alpha=0.85, label="Без регуляризации (взрыв от шума)")
    ax2.plot(x, inv_data["d_reg"], "b--", lw=2.0, label="Регуляризация Тихонова")
    ax2.set_ylim(cfg["inv2_ylim"])
    ax2.set_title("Задача 2: Коэффициентная D(x) (НЕКОРРЕКТНА по Адамару)", fontsize=10.5)
    ax2.set_xlabel("Координата x")
    ax2.set_ylabel("Коэффициент D(x)")
    ax2.grid(True, alpha=0.4)
    ax2.legend(loc="upper left", fontsize=8.5)

    ax3 = axes[1, 0]
    t_obs = inv_data["t_obs"]
    ax3.plot(t, inv_data["mu_true"], "k-", lw=2.2, label="Истинный режим μ(t) = U(t, 10)")
    ax3.plot(t, inv_data["mu_raw"], "r:", lw=1.1, alpha=0.8, label="Без регуляризации")
    ax3.plot(t, inv_data["mu_reg"], "b--", lw=2.0, label="Регуляризация Тихонова")
    ax3.axvline(t_obs, color="#ff7f0e", ls="-.", lw=1.7, label=f"t_набл = t_max - t_зап ({t_obs:.2f} с)")
    ax3.axvspan(t_obs, t[-1], color="#ff7f0e", alpha=0.12, label="Зона ненаблюдаемости (нет единств.)")
    ax3.set_ylim(cfg["inv3_ylim"])
    ax3.set_title(f"Задача 3: Граничная μ(t), датчик x*={inv_data['x_sensor']:.1f} (НЕКОРРЕКТНА)", fontsize=10.5)
    ax3.set_xlabel("Время t (с)")
    ax3.set_ylabel("Граничный режим μ(t)")
    ax3.grid(True, alpha=0.4)
    ax3.legend(loc="lower left", fontsize=8)

    ax4 = axes[1, 1]
    ax4.plot(t, inv_data["g_zero"], "k--", lw=1.6, label="Отклик при μ(t) ≡ 0: U0(t, x*)")
    ax4.plot(t, inv_data["g_noisy"], "m-", lw=1.6, label="Показания датчика g_изм(t) = U(t, x*) + шум")
    ax4.axvline(inv_data["t_delay"], color="#2ca02c", ls="-.", lw=1.7, label=f"Время прихода волны t_зап ({inv_data['t_delay']:.2f} с)")
    ax4.set_title(f"Показания внутреннего датчика в точке x* = {inv_data['x_sensor']:.1f}", fontsize=10.5)
    ax4.set_xlabel("Время t (с)")
    ax4.set_ylabel("Смещение U(t, x*)")
    ax4.grid(True, alpha=0.4)
    ax4.legend(loc="upper right", fontsize=8.5)

    return fig


def main():
    config = {
        "x_min": 0.0,
        "x_max": 10.0,
        "t_min": 0.0,
        "nx": 100,
        "nt": 700,
        "max_abs_clip": 2000.0,
        "rng_seed": 42,
        "inv1_noise_f1": 5.0,
        "inv1_noise_f2": 15.0,
        "inv2_noise_u": 0.08,
        "inv2_beta_reg": 2e6,
        "inv2_ylim": (-20.0, 130.0),
        "inv3_sensor_idx": 50,
        "inv3_noise_g": 0.3,
        "inv3_alpha_reg": 2e-4,
        "inv3_ylim": (-160.0, 160.0),
        "fig_size": (16, 9.5),
    }

    t_max = calculate_t_max(config["x_min"], config["x_max"])
    inv_data = solve_all_inverse_problems(t_max, config)

    print_inverse_summary(inv_data, t_max)
    fig = plot_inverse_problems(inv_data, config)

    plt.show()


if __name__ == "__main__":
    main()