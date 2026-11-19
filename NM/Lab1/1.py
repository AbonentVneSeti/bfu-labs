import numpy as np
import matplotlib.pyplot as plt

import pandas as pd
pd.options.display.float_format = '{:.8f}'.format


# параметры
FUNC = 'ln(2x) - 5/x^2'
PLOT_A = 1.5
PLOT_B = 2.5

A = 1.5
B = 2.5
STEP = 0.1
EPSILON = 5e-8
H = 1e-2
THETA = 0.5
MAX_ITER = 1000


# функция и её производные
def f(x):
    return  np.log(2*x) - (5/(x**2))

def df(x):
    return 1/x + 10/(x**3)

def ddf(x):
    return -1/(x**2)-30/(x**4)


# построение графика
def plot_function(a, b, step):
    x_smooth = np.linspace(a, b, 1000)
    y_smooth = f(x_smooth)

    plt.figure(figsize=(10, 6))

    plt.plot(x_smooth, y_smooth, 'b-', linewidth=2, label=f'f(x) = {FUNC}')

    plt.axhline(y=0, color='k', linestyle='-', linewidth=0.5)

    plt.title(f'График функции f(x) = {FUNC}')
    plt.xlabel('x')
    plt.ylabel('f(x)')
    plt.grid(visible= True, linestyle='--', alpha=0.7)
    plt.gca().set_xticks(np.arange(a, b + step, step))
    plt.gca().set_xticklabels([f'{x:.1f}' for x in np.arange(a, b + step, step)], rotation=45)

    plt.show()

    x_points = np.arange(a, b + step, step)
    y_points = f(x_points)

    return pd.DataFrame(
        data = {
            'x' : x_points,
            'y' : y_points
        }
    )


# реализация методов
def newton(a, b, epsilon):
    """
    Метод Ньютона (касательных)
    """
    if f(a) * ddf(a) > 0:
        x = a
    else:
        x = b

    iterations = [x]

    while abs(f(x)) > epsilon:
        x = x - f(x) / df(x)
        iterations.append(x)

    return pd.DataFrame({
        'Итерация': range(len(iterations)),
        'x_k': iterations,
    })


def chords(a, b, epsilon):
    """
    Метод хорд
    """
    if f(a) * ddf(a) > 0:
        x_fixed = a
        x = b

        def next_x(x):
            return x - f(x) * (x - x_fixed) / (f(x) - f(x_fixed))
    else:
        x_fixed = b
        x = a

        def next_x(x):
            return x - f(x) * (x_fixed - x) / (f(x_fixed) - f(x))

    iterations = [x]

    while abs(f(x)) > epsilon:
        x = next_x(x)
        iterations.append(x)

    return pd.DataFrame({
        'Итерация': range(len(iterations)),
        'x_k': iterations,
    })


def secants(a, b, epsilon):
    """
    Метод секущих
    """
    x0, x1 = a, b
    iterations = [x0, x1]

    while abs(f(x1)) > epsilon:
        x2 = x1 - f(x1) * (x1 - x0) / (f(x1) - f(x0))
        x0, x1 = x1, x2
        iterations.append(x2)

    return pd.DataFrame({
        'Итерация': range(len(iterations)),
        'x_k': iterations,
    })


def finite_newton(a, b, epsilon):
    """
    Конечноразностный метод Ньютона
    """
    if f(a) * ddf(a) > 0:
        x = a
    else:
        x = b

    iterations = [x]

    while abs(f(x)) > epsilon:
        df_approx = (f(x + H) - f(x)) / H
        x = x - f(x) / df_approx
        iterations.append(x)

    return pd.DataFrame({
        'Итерация': range(len(iterations)),
        'x_k': iterations,
    })


def steffensen(a, b, epsilon):
    """
    Метод Стеффенсена
    """
    x = (a + b) / 2
    iterations = [x]

    while abs(f(x)) > epsilon:
        x = x - f(x) ** 2 / (f(x + f(x)) - f(x))
        iterations.append(x)

    return pd.DataFrame({
        'Итерация': range(len(iterations)),
        'x_k': iterations,
    })


def relax(b,theta, epsilon, max_iter):
    """
    Метод релаксации
    """
    x = b
    iterations = [x]

    for i in range(max_iter):
        x_new = x - theta * f(x)
        iterations.append(x_new)

        if abs(x_new - x) < epsilon:
            break
        x = x_new

    return pd.DataFrame({
        'Итерация': range(len(iterations)),
        'x_k': iterations,
    })


def main():
    # построение графика
    plot_data = plot_function(a = PLOT_A, b =PLOT_B, step= STEP)
    print("="*100)
    print("Таблица значений:")
    print(plot_data.to_string())
    print("="*100)
    print()

    # применение методов
    methods = [
        ("Метод Ньютона", lambda: newton(A, B, EPSILON)),
        ("Метод хорд", lambda: chords(A, B, EPSILON)),
        ("Метод секущих", lambda: secants(A, B, EPSILON)),
        ("Конечноразностный метод Ньютона", lambda: finite_newton(A, B, EPSILON)),
        ("Метод Стеффенсена", lambda: steffensen(A,B, EPSILON)),
        ("Метод релаксации", lambda: relax(B,THETA, EPSILON, MAX_ITER))
    ]

    # Таблица для итоговых результатов
    results_summary = []

    for method_name, method_func in methods:
        print(f"\n{method_name}:")
        print("-" * 100)

        try:
            result_df = method_func()
            print(result_df.to_string(index=False))

            final_x = result_df['x_k'].iloc[-1]
            iterations_count = len(result_df)

            results_summary.append({
                'Метод решения': method_name,
                'Выбранный интервал [a,b]': f'[{A}, {B}]',
                'Полученное решение': final_x,
                'Количество итераций': iterations_count
            })

        except Exception as e:
            print(f"Ошибка при выполнении {method_name}: {e}")

    print("\n" + "=" * 100)
    print("Итоговая таблица")
    print("=" * 100)
    summary_df = pd.DataFrame(results_summary)
    print(summary_df.to_string(index=False))

if __name__ == "__main__":
    main()