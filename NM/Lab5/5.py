import numpy as np
import pandas as pd

EPSILON = 1e-3
a, b = 0.0, 0.5


def f1(x, y):
    return 2 + 1.2 * y * np.sin(x) - y**2


def f2_system(x, Y):
    y1, y2 = Y
    dy1 = y2
    dy2 = np.cos(x + y1) + 2.5 * (x - y1)
    return np.array([dy1, dy2])


def euler_cauchy(f, n):
    h = (b - a) / n
    x = np.linspace(a, b, n + 1)
    y = np.zeros(n + 1)
    for i in range(n):
        k1 = f(x[i], y[i])
        y_pred = y[i] + h * k1
        k2 = f(x[i] + h, y_pred)
        y[i + 1] = y[i] + h * (k1 + k2) / 2
    return x, y


def runge_kutta4(f, n):
    h = (b - a) / n
    x = np.linspace(a, b, n + 1)
    y = np.zeros(n + 1)
    for i in range(n):
        k1 = h * f(x[i], y[i])
        k2 = h * f(x[i] + h/2, y[i] + k1/2)
        k3 = h * f(x[i] + h/2, y[i] + k2/2)
        k4 = h * f(x[i] + h, y[i] + k3)
        y[i + 1] = y[i] + (k1 + 2*k2 + 2*k3 + k4) / 6
    return x, y


def rk4_system(f, n):
    h = (b - a) / n
    x = np.linspace(a, b, n + 1)
    Y = np.zeros((n + 1, 2))
    Y[0] = [0, 1]
    for i in range(n):
        k1 = h * f(x[i], Y[i])
        k2 = h * f(x[i] + h/2, Y[i] + k1/2)
        k3 = h * f(x[i] + h/2, Y[i] + k2/2)
        k4 = h * f(x[i] + h, Y[i] + k3)
        Y[i + 1] = Y[i] + (k1 + 2*k2 + 2*k3 + k4) / 6
    return x, Y


def adams3(f, n):
    h = (b - a) / n
    x, Y = rk4_system(f, n)
    for i in range(2, n):
        f_i  = f(x[i], Y[i])
        f_i1 = f(x[i-1], Y[i-1])
        f_i2 = f(x[i-2], Y[i-2])
        Y[i+1] = Y[i] + h * (23*f_i - 16*f_i1 + 5*f_i2) / 12
    return x, Y[:, 0]


def adams4(f, n):
    h = (b - a) / n
    x, Y = rk4_system(f, n)
    for i in range(3, n):
        f_i  = f(x[i], Y[i])
        f_i1 = f(x[i-1], Y[i-1])
        f_i2 = f(x[i-2], Y[i-2])
        f_i3 = f(x[i-3], Y[i-3])
        Y[i+1] = Y[i] + h * (55*f_i - 59*f_i1 + 37*f_i2 - 9*f_i3) / 24
    return x, Y[:, 0]


def double_recalculation(method, f):
    n = 2

    while True:
        x_prev, y_prev = method(f, n-1)
        x_last, y_last = method(f, 2 * n-1)
        y_last_match = y_last[1::2]
        diff = np.max(np.abs(y_prev - y_last_match))

        if diff < EPSILON:
            return n, x_prev, y_prev, 2*n, x_last, y_last, diff

        n = 2*n


def print_table(method_name, n_prev, x_prev, y_prev, n_last, x_last, y_last):
    print("\n" + "="*60)
    print(f"Метод: {method_name}")
    print(f"Число точек разбиения последней итерации: {n_last}")
    print("="*60)

    n_points = min(16, len(x_last))
    start_idx = len(x_last) - n_points
    data = []

    for i in range(start_idx, len(x_last)):
        x_val = x_last[i]
        y_last_val = y_last[i]

        if i % 2 == 0:
            j = i // 2
            if j < len(y_prev):
                y_prev_val = y_prev[j]
                diff_val = abs(y_last_val - y_prev_val)
                data.append([
                    f"{x_val:.4f}",
                    f"{y_last_val:.4f}",
                    f"{y_prev_val:.4f}",
                    f"{diff_val}"
                ])
            else:
                data.append([f"{x_val:.4f}", f"{y_last_val:.4f}", "-", "-"])
        else:
            data.append([f"{x_val:.4f}", f"{y_last_val:.4f}", "-", "-"])

    df = pd.DataFrame(data, columns=["x_k", "y_last", "y_prev", "difference"])
    print("\nПоследние до 16 точек последней сетки с сравнением:")
    print(df.to_string(index=False))
    print("="*60)


def main():
    n_prev, x_prev, y_prev, n_last, x_last, y_last, diff = double_recalculation(euler_cauchy, f1)
    print_table("Эйлер-Коши (уравнение 1)", n_prev, x_prev, y_prev, n_last, x_last, y_last)

    n_prev, x_prev, y_prev, n_last, x_last, y_last, diff = double_recalculation(runge_kutta4, f1)
    print_table("Рунге-Кутта 4-го порядка (уравнение 1)", n_prev, x_prev, y_prev, n_last, x_last, y_last)

    n_prev, x_prev, y_prev, n_last, x_last, y_last, diff = double_recalculation(adams3, f2_system)
    print_table("Адамс 3-го порядка (система)", n_prev, x_prev, y_prev, n_last, x_last, y_last)

    n_prev, x_prev, y_prev, n_last, x_last, y_last, diff = double_recalculation(adams4, f2_system)
    print_table("Адамс 4-го порядка (система)", n_prev, x_prev, y_prev, n_last, x_last, y_last)


if __name__ == "__main__":
    main()