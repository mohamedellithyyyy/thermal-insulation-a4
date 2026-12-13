"""Метод конечных объёмов: неявная схема Эйлера, Кранк–Николсон, алгоритм Томаса.

Полудискретная задача:  C dT/dt = -K T + b(t),  где K — трёхдиагональная
симметричная матрица проводимостей, b = [G_L T_L, 0, ..., 0, G_R T_R].
Тета-схема:
    (C/dt + θK) T^{n+1} = (C/dt - (1-θ)K) T^n + b,
θ = 1 — неявный Эйлер, θ = 1/2 — Кранк–Николсон.
Температура среды кусочно-постоянна, а момент скачка всегда является узлом
временной сетки, поэтому b на каждом шаге берётся на самом этом интервале.

Поток q положителен в направлении +x.
"""
from dataclasses import dataclass, field

import numpy as np
from scipy.linalg import solve_banded

import config as cfg
from .geometry import System

SCHEMES = ("BE", "CN", "CN-R")


# ---------------------------------------------------------------------------
# Алгоритм Томаса
# ---------------------------------------------------------------------------
class Thomas:
    """Прогонка для трёхдиагональной системы с повторным использованием прямого хода.

    lower[i] связывает строку i со столбцом i-1 (lower[0] не используется),
    upper[i] — со столбцом i+1 (upper[-1] не используется).
    Массивы формы (N,) или (N, M): во втором случае решается M независимых систем.
    Выбора главного элемента нет: метод рассчитан на матрицы с диагональным
    преобладанием (такими являются матрицы неявных схем МКО).
    """

    def __init__(self, lower, diag, upper):
        lower, diag, upper = (np.asarray(a, dtype=float) for a in (lower, diag, upper))
        n = diag.shape[0]
        c = np.zeros_like(diag)
        inv = np.zeros_like(diag)
        inv[0] = 1.0 / diag[0]
        c[0] = upper[0] * inv[0]
        for i in range(1, n):
            inv[i] = 1.0 / (diag[i] - lower[i] * c[i - 1])
            c[i] = upper[i] * inv[i]
        self.n = n
        self.single = diag.ndim == 1 or diag.shape[1] == 1
        self.lower, self.c, self.inv = lower, c, inv
        if self.single:  # для одной системы списки Python заметно быстрее
            self._l = lower.ravel().tolist()
            self._c = c.ravel().tolist()
            self._i = inv.ravel().tolist()

    def solve(self, rhs):
        rhs = np.asarray(rhs, dtype=float)
        n = self.n
        if self.single:
            d = rhs.ravel().tolist()
            l, c, inv = self._l, self._c, self._i
            d[0] *= inv[0]
            for i in range(1, n):
                d[i] = (d[i] - l[i] * d[i - 1]) * inv[i]
            for i in range(n - 2, -1, -1):
                d[i] -= c[i] * d[i + 1]
            return np.array(d).reshape(rhs.shape)
        d = np.empty_like(rhs)
        d[0] = rhs[0] * self.inv[0]
        for i in range(1, n):
            d[i] = (rhs[i] - self.lower[i] * d[i - 1]) * self.inv[i]
        for i in range(n - 2, -1, -1):
            d[i] -= self.c[i] * d[i + 1]
        return d


class Banded:
    """Независимый эталонный решатель (LAPACK, ленточная матрица) — только для сверки."""

    def __init__(self, lower, diag, upper):
        self.ab = []
        M = diag.shape[1]
        for j in range(M):
            ab = np.zeros((3, diag.shape[0]))
            ab[0, 1:] = upper[:-1, j]
            ab[1] = diag[:, j]
            ab[2, :-1] = lower[1:, j]
            self.ab.append(ab)

    def solve(self, rhs):
        return np.column_stack(
            [solve_banded((1, 1), ab, rhs[:, j]) for j, ab in enumerate(self.ab)])


# ---------------------------------------------------------------------------
# Временная сетка
# ---------------------------------------------------------------------------
def time_steps(t_start, t_stop, dt):
    """Узлы от t_start до t_stop с шагом dt; последний шаг при необходимости короче."""
    n = int(np.floor((t_stop - t_start) / dt + 1e-9))
    t = t_start + dt * np.arange(n + 1)
    if t_stop - t[-1] > 1e-9:
        t = np.append(t, t_stop)
    else:
        t[-1] = t_stop
    return t


# ---------------------------------------------------------------------------
# Результат
# ---------------------------------------------------------------------------
@dataclass
class Result:
    system: System
    t: np.ndarray               # моменты времени, с
    T_sR: np.ndarray            # температура правой поверхности, (nt, M)
    T_sL: np.ndarray            # температура левой поверхности, (nt, M)
    max_excess: np.ndarray      # max_i |T_i - T_init|, (nt, M)
    T_min: np.ndarray           # минимум по всем ячейкам и временам, (M,)
    T_max: np.ndarray           # максимум, (M,)
    t_cool: np.ndarray          # первый узел t > T_PULSE с выполненным критерием (NaN, если нет)
    T_final: np.ndarray         # поле в последний момент, (N, M)
    snapshots: dict = field(default_factory=dict)   # {t: поле (N, M)}
    field_t: np.ndarray = None  # полная история поля (только по запросу)
    energy: np.ndarray = None   # E(t), Дж/м², (nt, M)
    heat_in: np.ndarray = None  # накопленный приток тепла через границы, (nt, M)

    def peak(self, j=0):
        """Максимум T_sR и его время с параболическим уточнением по трём узлам."""
        y, t = self.T_sR[:, j], self.t
        i = int(np.argmax(y))
        if i == 0 or i == len(y) - 1:
            return float(y[i]), float(t[i])
        t0, t1, t2 = t[i - 1:i + 2]
        y0, y1, y2 = y[i - 1:i + 2]
        d1 = (y1 - y0) / (t1 - t0)
        d2 = (y2 - y1) / (t2 - t1)
        a = (d2 - d1) / (t2 - t0)
        if a >= 0:
            return float(y1), float(t1)
        tv = 0.5 * (t0 + t1) - d1 / (2 * a)
        yv = y0 + d1 * (tv - t0) + a * (tv - t0) * (tv - t1)
        return float(yv), float(tv)

    def at(self, t, j=0):
        """T_sR в заданный момент (линейная интерполяция между узлами)."""
        return float(np.interp(t, self.t, self.T_sR[:, j]))

    def cooling_time_interp(self, j=0, tol=cfg.COOL_TOL):
        """Интерполированный момент достижения критерия (для исследования сходимости)."""
        e = self.max_excess[:, j]
        idx = np.where((self.t > cfg.T_PULSE) & (e < tol))[0]
        if idx.size == 0:
            return np.nan
        i = idx[0]
        # избыток затухает почти экспоненциально — интерполируем его логарифм
        w = (np.log(e[i - 1]) - np.log(tol)) / (np.log(e[i - 1]) - np.log(e[i]))
        return float(self.t[i - 1] + w * (self.t[i] - self.t[i - 1]))


def interface_temperatures(system: System, T, T_left, T_right, j=0):
    """Температуры по обе стороны контакта: (T_-, T_+, q)."""
    i = system.i_face[j]                      # грань между ячейками i-1 и i
    G, dx, k = system.G[:, j], system.dx[:, j], system.k[:, j]
    q = G[i] * (T[i - 1] - T[i])
    T_minus = T[i - 1] - q * dx[i - 1] / (2 * k[i - 1])
    T_plus = T[i] + q * dx[i] / (2 * k[i])
    return float(T_minus), float(T_plus), float(q)


def face_fluxes(system: System, T, T_left, T_right):
    """Потоки через все грани (N+1, M), положительные в направлении +x."""
    ext = np.vstack([np.full(system.M, T_left), T, np.full(system.M, T_right)])
    return system.G * (ext[:-1] - ext[1:])


# ---------------------------------------------------------------------------
# Основной интегратор
# ---------------------------------------------------------------------------
def simulate(system: System, dt=cfg.DT, scheme=cfg.SCHEME, *,
             T0=cfg.T_INIT, T_hot=cfg.T_HOT, T_cold=cfg.T_COLD,
             t_pulse=cfg.T_PULSE, t_end=cfg.T_END, until_cool=True,
             snapshot_times=(), store_field=False, linear_solver="thomas"):
    """Интегрирует нестационарную задачу.

    t_pulse=None — левая среда всё время имеет температуру T_hot (для проверок).
    until_cool — продлевать расчёт после t_end, пока все варианты не остынут.
    """
    if scheme not in SCHEMES:
        raise ValueError(f"Неизвестная схема: {scheme}")
    N, M = system.N, system.M
    G, C, dx, k = system.G, system.C, system.dx, system.k
    theta_main = 1.0 if scheme == "BE" else 0.5
    T = np.broadcast_to(np.asarray(T0, dtype=float).reshape(-1, 1), (N, M)).copy()

    lower_K = np.zeros((N, M))
    upper_K = np.zeros((N, M))
    lower_K[1:] = -G[1:-1]
    upper_K[:-1] = -G[1:-1]
    diag_K = G[:-1] + G[1:]

    cache = {}

    def factor(h, theta):
        key = (round(h, 10), theta)
        if key not in cache:
            cls = Thomas if linear_solver == "thomas" else Banded
            cache[key] = cls(theta * lower_K, C / h + theta * diag_K, theta * upper_K)
        return cache[key]

    def surfaces(T, T_left):
        left = T[0] + G[0] * (T_left - T[0]) * dx[0] / (2 * k[0])
        right = T[-1] - G[-1] * (T[-1] - T_cold) * dx[-1] / (2 * k[-1])
        return left, right

    times, sR, sL, excess, energy, heat = [], [], [], [], [], []
    fields = []
    snapshots = {}
    pending = sorted(snapshot_times)
    T_min, T_max = T.min(axis=0), T.max(axis=0)
    t_cool = np.full(M, np.nan)
    heat_acc = np.zeros(M)

    def record(t, T_left):
        nonlocal T_min, T_max
        left, right = surfaces(T, T_left)
        times.append(t)
        sL.append(left)
        sR.append(right)
        excess.append(np.abs(T - cfg.T_INIT).max(axis=0))
        energy.append((C * T).sum(axis=0))
        heat.append(heat_acc.copy())
        T_min = np.minimum(T_min, T.min(axis=0))
        T_max = np.maximum(T_max, T.max(axis=0))
        if store_field:
            fields.append(T.copy())
        while pending and t >= pending[0] - 1e-9:
            snapshots[pending.pop(0)] = T.copy()

    t = 0.0
    record(t, T_hot)

    # Отрезки с постоянной температурой левой среды
    if t_pulse is None:
        segments = [(0.0, t_end, T_hot)]
    else:
        segments = [(0.0, min(t_pulse, t_end), T_hot)]
        if t_end > t_pulse:
            segments.append((t_pulse, t_end, T_cold))

    def advance(a, b, T_left):
        nonlocal T, t, heat_acc
        nodes = time_steps(a, b, dt)
        steps = []
        for n in range(len(nodes) - 1):
            h = nodes[n + 1] - nodes[n]
            # Раннахер: два первых шага после скачка — четыре полушага неявного Эйлера
            is_jump = a == 0.0 or (t_pulse is not None and abs(a - t_pulse) < 1e-9)
            if scheme == "CN-R" and is_jump and n < 2:
                steps += [(nodes[n] + h / 2, h / 2, 1.0), (nodes[n + 1], h / 2, 1.0)]
            else:
                steps.append((nodes[n + 1], h, theta_main))
        bL, bR = G[0] * T_left, G[-1] * T_cold
        for t_new, h, theta in steps:
            rhs = C / h * T
            if theta < 1.0:
                KT = diag_K * T
                KT[1:] += lower_K[1:] * T[:-1]
                KT[:-1] += upper_K[:-1] * T[1:]
                rhs -= (1 - theta) * KT
            rhs[0] += bL
            rhs[-1] += bR
            T_new = factor(h, theta).solve(rhs)
            T_theta = theta * T_new + (1 - theta) * T
            # дискретный баланс: ΔE = dt (q_L - q_R)
            heat_acc = heat_acc + h * (G[0] * (T_left - T_theta[0])
                                       - G[-1] * (T_theta[-1] - T_cold))
            T, t = T_new, float(t_new)
            record(t, T_left)
            if t_pulse is not None and t > t_pulse:
                done = np.isnan(t_cool) & (excess[-1] < cfg.COOL_TOL)
                t_cool[done] = t

    for a, b, T_left in segments:
        advance(a, b, T_left)

    # продление горизонта, если критерий остывания ещё не выполнен
    while until_cool and t_pulse is not None and np.isnan(t_cool).any():
        if t >= cfg.T_END_MAX:
            raise RuntimeError("Критерий остывания не достигнут до T_END_MAX")
        advance(t, t + 1000.0, T_cold)

    return Result(system=system, t=np.array(times), T_sR=np.array(sR), T_sL=np.array(sL),
                  max_excess=np.array(excess), T_min=T_min, T_max=T_max, t_cool=t_cool,
                  T_final=T, snapshots=snapshots,
                  field_t=np.array(fields) if store_field else None,
                  energy=np.array(energy), heat_in=np.array(heat))
