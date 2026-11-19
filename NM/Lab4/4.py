import math
import numpy as np
from math import factorial
from typing import Callable
import pandas as pd


def format_poly(p: np.poly1d, decimals: int = 4) -> str:
    coeffs = p.coefficients
    degree = len(coeffs) - 1
    terms = []
    for i, c in enumerate(coeffs):
        power = degree - i
        if abs(c) < 1e-12:
            continue
        c_round = round(c, decimals)
        sign = '+' if c_round > 0 and terms else '-' if c_round < 0 else ''
        abs_c = abs(c_round)
        if power == 0:
            term = f"{abs_c:.{decimals}f}"
        elif power == 1:
            term = f"{abs_c:.{decimals}f} x" if abs_c != 1 else "x"
        else:
            term = f"{abs_c:.{decimals}f} x^{power}" if abs_c != 1 else f"x^{power}"
        terms.append(f"{sign} {term}" if sign else term)
    if not terms:
        return "0"

    result = " ".join(terms)
    if result.startswith("+ "):
        result = result[2:]
    return result


def interpolate(y: Callable, y4: Callable, x: float, xk: list[float]):
    yk = [round(y(xi), 4) for xi in xk]
    n = len(xk)
    li_polynomials = []
    L_poly = np.poly1d([0])

    for i in range(n):
        numerator = np.poly1d([1])
        denominator = 1
        for j in range(n):
            if i != j:
                numerator *= np.poly1d([1, -xk[j]])  # (x - xj)
                denominator *= (xk[i] - xk[j])
        li = numerator / denominator
        li_polynomials.append(li)
        L_poly += yk[i] * li

    y_interp = L_poly(x)
    y_exact = y(x)
    abs_error = abs(y_interp - y_exact)
    xs = np.linspace(xk[0], xk[-1], 1000)
    M = max(abs(y4(xi)) for xi in xs)

    omega = 1.0
    for xi in xk:
        omega *= (x - xi)

    R = (M / factorial(n)) * abs(omega)

    print("Интерполяция\n")
    print("Узлы:")
    for i in range(n):
        print(f"x{i} = {xk[i]:.2f}, y{i} = {yk[i]:.4f}")
    print("\nБазисные многочлены l_i(x):")
    for i, li in enumerate(li_polynomials):
        print(f"l_{i}(x) = {format_poly(li, 8)}\n")
    print("Итоговый многочлен Лагранжа:")
    print(f"L_{n-1}(x) = {format_poly(L_poly, 8)}\n")
    print(f"L({x}) = {y_interp:.7f}")
    print(f"Exact value = {y_exact:.7f}")
    print(f"Absolute error = {abs_error:.7f}")
    print(f"Theoretical estimate = {R:.7e}\n")

    return L_poly


def differentiate(f, f1, f2, a, b, n):
    h = (b - a) / (n - 1)
    x_vals = [a + i * h for i in range(n)]
    y_vals = [f(xi) for xi in x_vals]
    left, right, central, second = [], [], [], []

    for i in range(n):
        if i == 0:
            left.append(None)
            right.append((y_vals[i+1] - y_vals[i]) / h)
            central.append(None)
            second.append(None)
        elif i == n - 1:
            left.append((y_vals[i] - y_vals[i-1]) / h)
            right.append(None)
            central.append(None)
            second.append(None)
        else:
            left.append((y_vals[i] - y_vals[i-1]) / h)
            right.append((y_vals[i+1] - y_vals[i]) / h)
            central.append((y_vals[i+1] - y_vals[i-1]) / (2*h))
            second.append((y_vals[i-1] - 2*y_vals[i] + y_vals[i+1]) / h**2)

    df = pd.DataFrame({
        "x": np.round(x_vals, 4),
        "Left": left,
        "Right": right,
        "Central": central,
        "Second": second,
        "Exact f'(x)": [f1(xi) for xi in x_vals],
        "Exact f''(x)": [f2(xi) for xi in x_vals]
    })

    print("\nЧисленное дифференцирование")
    print("Таблица значений производных:\n")
    print(df.to_string(index=False, na_rep='-', float_format="%.8f"))

    errors_data = []
    for i in range(n):
        row = {
            "x_k, m": f"{x_vals[i]:.3f}, {i}",
            "f'(x) left": abs(left[i] - f1(x_vals[i])) if left[i] is not None else None,
            "f'(x) right": abs(right[i] - f1(x_vals[i])) if right[i] is not None else None,
            "f'(x) mid": abs(central[i] - f1(x_vals[i])) if central[i] is not None else None,
            "f''(x) numeric": abs(second[i] - f2(x_vals[i])) if second[i] is not None else None,
        }
        errors_data.append(row)
    errors_df = pd.DataFrame(errors_data)

    print("\nПогрешности численного дифференцирования:\n")
    def format_val(x):
        if pd.isna(x) or x is None:
            return '-'
        return f"{x:.5f}"
    for col in errors_df.columns[1:]:
        errors_df[col] = errors_df[col].apply(format_val)
    print(errors_df.to_string(index=False))

    return df


if __name__ == "__main__":
    y = lambda x: math.log(x)
    y4 = lambda x: -6 / x**4
    x_point = 3.4
    xk = [3.0, 3.5, 4.0, 4.5]
    interpolate(y, y4, x_point, xk)

    f = lambda x: math.cos(x)**3
    f1 = lambda x: -3*(math.cos(x)**2)*(math.sin(x))
    f2 = lambda x: 6*math.cos(x)*(math.sin(x)**2)-3*(math.cos(x)**3)
    differentiate(f, f1, f2, 0, 1, 5)

    print("\nВычисления завершены. Результаты выведены в консоль.")