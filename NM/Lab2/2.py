import numpy as np
import pandas as pd

# Параметры
A = np.array([
    [0.15, 2.11, 3.75, 8.14],
    [0.64, 1.21, 2.05, -0.99],
    [3.21, 1.53, -1.04, -3.18],
    [0.77, 1.22, 1.18, 2.25]
], float)
B = np.array([-6.35, 2.47, 3.82, -1.52], float)
ANSWER = np.array([1, -1, 1, -1], int)
EPSILON = 5e-3


# Преобразование матрицы(конкретно для моего 21-го варианта) для удовлетворения условия достаточной сходимости метода Зейделя
def transform_for_seidel(a, b) -> tuple[np.array, np.array]:
    a = a.copy()
    b = b.copy()

    a[0] = a[0] + 2 * a[2] - a[3]
    a[1] = a[1] + a[1] - a[2]
    a[3] = a[3] - a[2]
    a[2] = a[2] + 9 * (5 * a[0] - 16 * a[2] - 9 * a[3])

    a[1], a[2] = a[2].copy(), a[1].copy()

    b[0] = b[0] + 2 * b[2] - b[3]
    b[1] = b[1] + b[1] - b[2]
    b[3] = b[3] - b[2]
    b[2] = b[2] + 9 * (5 * b[0] - 16 * b[2] - 9 * b[3])

    b[1], b[2] = b[2].copy(), b[1].copy()

    return a, b


# Форматирует число с точностью EPSILON + 1 знак
def format_number(x, epsilon=EPSILON):
    precision = int(np.ceil(-np.log10(epsilon))) + 1
    return f"{x:.{precision}f}"


# Форматирует массив чисел
def format_array(arr, epsilon=EPSILON):
    return [format_number(x, epsilon) for x in arr]


# Форматирует матрицу
def format_matrix(mat, epsilon=EPSILON):
    return [[format_number(x, epsilon) for x in row] for row in mat]


# Метод Гаусса с выбором главного элемента
def gauss_with_pivot(A, b):
    A = A.copy()
    b = b.copy()
    n = len(b)

    for k in range(n - 1):
        p = np.argmax(np.abs(A[k:, k])) + k
        A[[k, p]] = A[[p, k]]
        b[[k, p]] = b[[p, k]]

        for i in range(k + 1, n):
            m = A[i, k] / A[k, k]
            A[i, k:] -= m * A[k, k:]
            b[i] -= m * b[k]

    x = np.zeros(n)
    for i in range(n - 1, -1, -1):
        x[i] = (b[i] - A[i, i + 1:] @ x[i + 1:]) / A[i, i]

    return x, A, b


# Проверка достаточного условия сходимости метода Зейделя
def check_seidel_convergence(A):
    n = len(A)
    print("Проверка достаточного условия сходимости метода Зейделя:")
    print("-" * 50)

    for i in range(n):
        diag = abs(A[i][i])
        row_sum = sum(abs(A[i][j]) for j in range(n) if j != i)
        condition = ": True" if diag >= row_sum else ": False"
        row_sum_str = " + ".join([f"|{A[i][j]:.3f}|" for j in range(n) if j != i])
        print(f"Строка {i + 1}: |{diag:.3f}| >= {row_sum_str} = {row_sum:.3f} {condition}")

    all_ok = all(abs(A[i][i]) >= sum(abs(A[i][j]) for j in range(n) if j != i) for i in range(n))
    return all_ok


#Метод Зейделя
def seidel_method(A, b, eps=EPSILON, max_iter=1000):
    n = len(b)
    x = np.zeros(n)

    iteration_numbers = []
    x_values = []
    errors = []

    for k in range(max_iter):
        x_new = x.copy()
        for i in range(n):
            s1 = A[i, :i] @ x_new[:i]
            s2 = A[i, i + 1:] @ x[i + 1:]
            x_new[i] = (b[i] - s1 - s2) / A[i, i]

        error = np.linalg.norm(x_new - x, np.inf)

        iteration_numbers.append(k + 1)
        x_values.append(x_new.copy())
        errors.append(error)

        if error < eps:
            return x_new, k + 1, error, iteration_numbers, x_values, errors

        x = x_new

    return x_new, max_iter, error, iteration_numbers, x_values, errors


def main():
    precision = 2

    print("\nИСХОДНЫЕ ДАННЫЕ:")
    print(f"Матрица A:\n{np.array_str(A, precision=precision, suppress_small=True)}")
    print(f"\nВектор B: {B}")
    print(f"Точное решение x*: {ANSWER}")
    print(f"Точность ε = {EPSILON}")

    # Метод Гаусса
    print("\n" + "=" * 80)
    print("МЕТОД ГАУССА С ВЫБОРОМ ГЛАВНОГО ЭЛЕМЕНТА")
    print("=" * 80)

    x_gauss, A_triangular, B_triangular = gauss_with_pivot(A, B)

    print(f"\nРешение методом Гаусса: {format_array(x_gauss)}")

    print("\nТреугольная матрица (после прямого хода):")
    print("Матрица A:")
    print(np.array_str(A_triangular, precision=precision, suppress_small=True))
    print(f"\nВектор B: {format_array(B_triangular)}")

    # Метод Зейделя
    print("\n" + "=" * 80)
    print("МЕТОД ЗЕЙДЕЛЯ")
    print("=" * 80)

    if not check_seidel_convergence(A):
        print("\nУсловие сходимости не выполнено. Преобразуем матрицу...")
        A_transformed, B_transformed = transform_for_seidel(A, B)

        print("\nПРЕОБРАЗОВАННАЯ МАТРИЦА:")
        print("Матрица A:")
        print(np.array_str(A_transformed, precision=precision, suppress_small=True))
        print(f"\nВектор B: {B_transformed}")

        print("\n" + "=" * 80)
        print("ПРОВЕРКА СХОДИМОСТИ ДЛЯ ПРЕОБРАЗОВАННОЙ МАТРИЦЫ")
        print("=" * 80)
        check_seidel_convergence(A_transformed)

        A_seidel = A_transformed
        B_seidel = B_transformed
    else:
        print("\nУсловие сходимости выполнено.")
        A_seidel = A
        B_seidel = B

    x_seidel, iterations, final_error, iter_nums, x_vals, err_vals = seidel_method(
        A_seidel, B_seidel, eps=EPSILON
    )

    print("\n" + "=" * 80)
    print("РЕШЕНИЕ МЕТОДОМ ЗЕЙДЕЛЯ")
    print("=" * 80)
    print(f"Решение: {format_array(x_seidel)}")
    print(f"Количество итераций: {iterations}")
    print(f"Конечная погрешность (max|x^{iterations} - x^{iterations - 1}|): {format_number(final_error)}")
    print(f"Достигнута ли точность < {EPSILON}: {'Да' if final_error < EPSILON else 'Нет'}")

    print("\n" + "=" * 80)
    print("ТАБЛИЦА ИТЕРАЦИЙ МЕТОДА ЗЕЙДЕЛЯ")
    print("=" * 80)

    table_data = []
    for i in range(iterations):
        row_data = {
            'Итер.': iter_nums[i],
            'x1': format_number(x_vals[i][0]),
            'x2': format_number(x_vals[i][1]),
            'x3': format_number(x_vals[i][2]),
            'x4': format_number(x_vals[i][3]),
            'Погрешность ε': format_number(err_vals[i])
        }
        table_data.append(row_data)

    df = pd.DataFrame(table_data)
    print(df.to_string(index=False))

    seidel_abs_error = np.max(np.abs(x_seidel - ANSWER))
    print(f"Максимальная абсолютная погрешность (относительно x*): {format_number(seidel_abs_error)}")


if __name__ == "__main__":
    main()