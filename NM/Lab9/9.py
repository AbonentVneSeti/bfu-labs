import numpy as np
import matplotlib.pyplot as plt
import os


def ic(x):
    return 2.0 - x


def bc_left(t):
    return 2.0


def bc_right(t):
    return 1.0


def tdma(arr, s):
    A = -s * r
    B = -s * r
    C = 1.0 + 2.0 * s * r
    for n in range(nt):
        alp = np.zeros(nx + 1)
        bet = np.zeros(nx + 1)
        alp[0] = 0.0
        bet[0] = bc_left(t_grid[n+1])
        for j in range(1, nx):
            rhs = arr[n, j] + (1.0 - s) * r * (arr[n, j+1] - 2*arr[n, j] + arr[n, j-1])
            den = C + A * alp[j-1]
            alp[j] = -B / den
            bet[j] = (rhs - A * bet[j-1]) / den
        arr[n+1, nx] = bc_right(t_grid[n+1])
        for j in range(nx-1, -1, -1):
            arr[n+1, j] = alp[j] * arr[n+1, j+1] + bet[j]


def save_2d(data, label):
    times = [0, 2, 4, 6, 8, 10]
    idx = [np.argmin(np.abs(t_grid - tt)) for tt in times]
    plt.figure(figsize=(10,6))
    for tt, i in zip(times, idx):
        plt.plot(x_grid, data[i], label=f't = {tt}')
    plt.title(label)
    plt.xlabel('x')
    plt.ylabel('U(x,t)')
    plt.grid(True)
    plt.legend()
    plt.savefig(os.path.join('Results_9_lab', f'{label.replace(" ", "_")}_2d.png'), dpi=300, bbox_inches='tight')
    plt.close()


def save_3d(data, label):
    X, T = np.meshgrid(x_grid, t_grid)
    fig = plt.figure(figsize=(12,8))
    ax = fig.add_subplot(111, projection='3d')
    stride = max(1, nt // 100)
    ax.plot_surface(X, T, data, rstride=stride, cstride=1, cmap='plasma', edgecolor='none')
    ax.set_title(label)
    ax.set_xlabel('x')
    ax.set_ylabel('t')
    ax.set_zlabel('U(x,t)')
    plt.savefig(os.path.join('Results_9_lab', f'{label.replace(" ", "_")}_3d.png'), dpi=300, bbox_inches='tight')
    plt.close()


if __name__ == "__main__":
    os.makedirs("Results_9_lab", exist_ok=True)

    xL, xR = 0.0, 1.0
    tL, tR = 0.0, 10.0
    k = 1.0

    nx = 20
    dx = (xR - xL) / nx
    dt_max = dx ** 2 / (2.0 * k)
    nt = int(np.ceil((tR - tL) / dt_max)) + 50
    dt = (tR - tL) / nt
    x_grid = np.linspace(xL, xR, nx + 1)
    t_grid = np.linspace(tL, tR, nt + 1)
    r = k * dt / dx ** 2

    fe = np.zeros((nt + 1, nx + 1))
    fi = np.zeros((nt + 1, nx + 1))
    cn = np.zeros((nt + 1, nx + 1))

    for j in range(nx + 1):
        fe[0, j] = ic(x_grid[j])
        fi[0, j] = ic(x_grid[j])
        cn[0, j] = ic(x_grid[j])

    for n in range(nt):
        for j in range(1, nx):
            fe[n + 1, j] = fe[n, j] + r * (fe[n, j + 1] - 2 * fe[n, j] + fe[n, j - 1])
        fe[n + 1, 0] = bc_left(t_grid[n + 1])
        fe[n + 1, nx] = bc_right(t_grid[n + 1])

    tdma(fi, 1.0)
    tdma(cn, 0.5)

    save_2d(fe, 'Explicit method')
    save_2d(fi, 'Implicit method ')
    save_2d(cn, 'Crank-Nicolson')
    save_3d(fe, 'Explicit method')
    save_3d(fi, 'Implicit method')
    save_3d(cn, 'Crank-Nicolson')
    print('Graphs saved')