import numpy as np
import os
import matplotlib.pyplot as plt

save_folder = 'Results'
os.makedirs(save_folder, exist_ok=True)

x_left, x_right = 0, 10
y_bottom, y_top = 0, 10
tolerance = 0.01

def source_term(x, y):
    return y * (10 - 2 * x)

def build_grid_and_bc(n_cells):
    x_vals = np.linspace(x_left, x_right, n_cells + 1)
    y_vals = np.linspace(y_bottom, y_top, n_cells + 1)
    solution = np.zeros((n_cells + 1, n_cells + 1))
    for i in range(n_cells + 1):
        solution[i, 0] = x_vals[i] + y_bottom
        solution[i, -1] = x_vals[i] + y_top
    for j in range(n_cells + 1):
        solution[0, j] = x_left + y_vals[j]
        solution[-1, j] = x_right + y_vals[j]
    return x_vals, y_vals, solution

def iterative_solver(n_cells, scheme='jacobi'):
    x_vals, y_vals, solution = build_grid_and_bc(n_cells)
    step = (x_right - x_left) / n_cells
    rhs = np.zeros((n_cells + 1, n_cells + 1))
    for i in range(1, n_cells):
        for j in range(1, n_cells):
            rhs[i, j] = source_term(x_vals[i], y_vals[j]) * step ** 2

    iteration = 0
    while True:
        max_error = 0

        if scheme == 'jacobi':
            new_solution = solution.copy()
            for i in range(1, n_cells):
                for j in range(1, n_cells):
                    new_solution[i, j] = 0.25 * (
                        solution[i + 1, j] + solution[i - 1, j] +
                        solution[i, j + 1] + solution[i, j - 1] - rhs[i, j]
                    )
            max_error = np.max(np.abs(new_solution - solution))
            solution = new_solution.copy()

        elif scheme == 'gauss_seidel':
            for i in range(1, n_cells):
                for j in range(1, n_cells):
                    old_val = solution[i, j]
                    solution[i, j] = 0.25 * (
                        solution[i + 1, j] + solution[i - 1, j] +
                        solution[i, j + 1] + solution[i, j - 1] - rhs[i, j]
                    )
                    max_error = max(max_error, abs(solution[i, j] - old_val))

        iteration += 1
        if max_error < tolerance:
            break

    return x_vals, y_vals, solution, iteration

if __name__ == '__main__':
    mesh_sizes = [5, 10]
    schemes = ['jacobi', 'gauss_seidel']

    report_file = os.path.join(save_folder, 'report.txt')
    with open(report_file, 'w', encoding='utf-8') as out:
        out.write("Результаты для варианта 21 (f(x,y) = y(10-2x))\n\n")

        for n in mesh_sizes:
            out.write(f"--- Сетка {n}x{n} ячеек ---\n")
            fig_3d = plt.figure(figsize=(12, 5))
            fig_2d = plt.figure(figsize=(12, 5))

            for idx, method in enumerate(schemes):
                xs, ys, sol, it = iterative_solver(n, scheme=method)
                method_label = "Простая итерация" if method == 'jacobi' else "Метод Зейделя"
                out.write(f"Метод: {method_label}\n")
                out.write(f"Количество итераций до достижения погрешности {tolerance}: {it}\n")
                out.write("Центральное сечение матрицы U (строка N//2):\n")
                out.write(str(np.round(sol[:, n // 2], 3)) + "\n\n")

                X_grid, Y_grid = np.meshgrid(xs, ys)

                ax3 = fig_3d.add_subplot(1, 2, idx + 1, projection='3d')
                ax3.plot_surface(X_grid, Y_grid, sol.T, cmap='plasma', edgecolor='none')
                ax3.set_title(f"{method_label} 3D ({n}x{n})")
                ax3.set_xlabel('X')
                ax3.set_ylabel('Y')
                ax3.set_zlabel('U(x,y)')

                ax2 = fig_2d.add_subplot(1, 2, idx + 1)
                cntr = ax2.contourf(X_grid, Y_grid, sol.T, cmap='plasma')
                fig_2d.colorbar(cntr, ax=ax2)
                ax2.set_title(f"{method_label} 2D ({n}x{n})")
                ax2.set_xlabel('X')
                ax2.set_ylabel('Y')

            fig_3d.tight_layout()
            fig_3d.savefig(os.path.join(save_folder, f'plot_3d_{n}x{n}.png'))
            plt.close(fig_3d)

            fig_2d.tight_layout()
            fig_2d.savefig(os.path.join(save_folder, f'plot_2d_{n}x{n}.png'))
            plt.close(fig_2d)

            out.write("\n")

    print(f"Все результаты и графики сохранены в папку: {save_folder}")