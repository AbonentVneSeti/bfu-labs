import numpy as np

# Параметры
EPSILON = 1e-4
INTERVAL = [1.0, 2.0]

OUTPUT_EPSILON = lambda x: f"{x:.7f}".rstrip('0').rstrip('.') if '.' in f"{x:.7f}" else f"{x:.7f}"
SCI_EPSILON = lambda x: f"{x:.5e}"


# функция, её первообразная и производные
def f(x):
    return x * np.sqrt((x**2 - 1)**3)


def F(x):
    return np.sqrt((x**2 - 1)**5) / 5


def d1f(x):
    return np.sqrt(x**2 - 1) * (4 * x**2 - 1)


def d2f(x):
    return (3 * x * (4 * x**2 - 3)) / np.sqrt(x**2 - 1)


def d4f(x):
    return (24 * x**5 - 60 * x**3 + 45 * x) / ((x**2 - 1)**(5/2))


# максимум на интервале
def max_on_interval(deriv, a, b, num_points):
    x_vals = np.linspace(a, b, num_points)
    return np.max(np.abs(deriv(x_vals)))


# численные методы
def left_rectangles(eps=EPSILON):
    """Левые прямоугольники"""
    a, b = INTERVAL
    n = 2
    I_prev = -float('inf')
    I = float('inf')
    iterations = 0
    h=0

    while abs(I - I_prev) > eps:
        n *= 2
        iterations += 1
        I_prev = I
        h = (b - a) / n
        x_left = [a + i * h for i in range(n)]
        I = h * sum(f(xi) for xi in x_left)

    I_exact = F(b) - F(a)
    proximity = abs(I_exact - I)
    rel_error = proximity / abs(I_exact) * 100

    # max_f1 = max_on_interval(d1f, a+h, b-h, num_points= n)
    # delta = max_f1 / 2 * (b - a) * h

    max_f2 = max_on_interval(d2f, a+h, b-h, num_points= n)
    delta = max_f2 / 24 * (b - a) * h**2

    return {
        'method': 'Левые прямоугольники',
        'I': I,
        'h': h,
        'n': n,
        'delta': delta,
        'rel_error': rel_error,
        'iterations': iterations,
        'proximity' : proximity
    }


def right_rectangles(eps=EPSILON):
    """Правые прямоугольники"""
    a, b = INTERVAL
    n = 2
    I_prev = -float('inf')
    I = float('inf')
    iterations = 0
    h=0

    while abs(I - I_prev) > eps:
        n *= 2
        iterations += 1
        I_prev = I
        h = (b - a) / n
        x_right = [a + i * h for i in range(1, n + 1)]
        I = h * sum(f(xi) for xi in x_right)

    I_exact = F(b) - F(a)
    proximity = abs(I_exact - I)
    rel_error = proximity / abs(I_exact) * 100

    # max_f1 = max_on_interval(d1f, a+h, b-h, num_points= n)
    # delta = max_f1 / 2 * (b - a) * h

    max_f2 = max_on_interval(d2f, a+h, b-h, num_points= n)
    delta = max_f2 / 24 * (b - a) * h**2

    return {
        'method': 'Правые прямоугольники',
        'I': I,
        'h': h,
        'n': n,
        'delta': delta,
        'rel_error': rel_error,
        'iterations': iterations,
        'proximity' : proximity
    }


def mid_rectangles(eps=EPSILON):
    """Средние прямоугольники"""
    a, b = INTERVAL
    n = 2
    I_prev = -float('inf')
    I = float('inf')
    iterations = 0
    h=0

    while abs(I - I_prev) > eps:
        n *= 2
        iterations += 1
        I_prev = I
        h = (b - a) / n
        x_mid = [a + h / 2 + i * h for i in range(n)]
        I = h * sum(f(xi) for xi in x_mid)

    I_exact = F(b) - F(a)
    proximity = abs(I_exact - I)
    rel_error = proximity / abs(I_exact) * 100

    max_f2 = max_on_interval(d2f, a+h, b-h, num_points= n)
    delta = (max_f2 / 24) * (b - a) * (h**2)

    return {
        'method': 'Средние прямоугольники',
        'I': I,
        'h': h,
        'n': n,
        'delta': delta,
        'rel_error': rel_error,
        'iterations': iterations,
        'proximity' : proximity
    }


def trapezoids(eps=EPSILON):
    """Метод трапеций"""
    a, b = INTERVAL
    n = 2
    I_prev = -float('inf')
    I = float('inf')
    iterations = 0
    h=0

    while abs(I - I_prev) > eps:
        n *= 2
        iterations += 1
        I_prev = I
        h = (b - a) / n
        x_inner = [a + i * h for i in range(1, n)]
        I = h * ((f(a) + f(b)) / 2 + sum(f(xi) for xi in x_inner))

    I_exact = F(b) - F(a)
    proximity = abs(I_exact - I)
    rel_error = proximity / abs(I_exact) * 100

    max_f2 = max_on_interval(d2f, a+h, b-h, num_points= n)
    delta = (max_f2 / 12) * (b - a) * (h**2)

    return {
        'method': 'Трапеций',
        'I': I,
        'h': h,
        'n': n,
        'delta': delta,
        'rel_error': rel_error,
        'iterations': iterations,
        'proximity' : proximity
    }


def simpson(eps=EPSILON):
    """Метод Симпсона"""
    a, b = INTERVAL
    n = 2
    I_prev = -float('inf')
    I = float('inf')
    iterations = 0
    h = 0

    while abs(I - I_prev) > eps:
        n *= 2
        iterations += 1
        I_prev = I
        h = (b - a) / n

        sum_odd = sum(f(a + i * h) for i in range(1, n, 2))
        sum_even = sum(f(a + i * h) for i in range(2, n, 2))
        I = h / 3 * (f(a) + f(b) + 4 * sum_odd + 2 * sum_even)

    I_exact = F(b) - F(a)
    proximity = abs(I_exact - I)
    rel_error = proximity / abs(I_exact) * 100

    max_f4 = max_on_interval(d4f, a+h, b-h, num_points= n)
    delta = max_f4 * (b - a) / 2880 * (h**4)

    return {
        'method': 'Симпсона',
        'I': I,
        'h': h,
        'n': n,
        'delta': delta,
        'rel_error': rel_error,
        'iterations': iterations,
        'proximity' : proximity
    }


def main():
    I_exact = F(INTERVAL[1]) - F(INTERVAL[0])
    print(f"Подынтегральная функция: f(x) = x * sqrt((x^2 - 1)^3)")
    print(f"Отрезок интегрирования: [{INTERVAL[0]}, {INTERVAL[1]}]")
    print(f"Точное значение интеграла: {OUTPUT_EPSILON(I_exact)}")
    print(f"Заданная точность: {EPSILON}")
    print("-" * 120)

    header = (f"{'Метод':<25} {'I':<15} {'h':<12} {'n':<8} {'Δ (оценка)':<15}"
              f"{"Погр. вычисл." : <15} {'Отн. погр. (%)':<15} {'Итераций':<8}")
    print(header)
    print("-" * 120)

    methods = [
        left_rectangles,
        right_rectangles,
        mid_rectangles,
        trapezoids,
        simpson
    ]

    for method in methods:
        res = method(EPSILON)
        line = (f"{res['method']:<25} "
                f"{OUTPUT_EPSILON(res['I']):<15} "
                f"{OUTPUT_EPSILON(res['h']):<12} "
                f"{res['n']:<8} "
                f"{SCI_EPSILON(res['delta']):<15} "
                f"{OUTPUT_EPSILON(res['proximity']):<15} "
                f"{OUTPUT_EPSILON(res['rel_error']):<15} "
                f"{res['iterations']:<8}")
        print(line)

    print("=" * 120)

if __name__ == "__main__":
    main()