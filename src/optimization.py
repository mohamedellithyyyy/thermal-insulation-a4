"""Оптимизация толщины слоёв: грубый перебор по L1 и последовательное уточнение.

Критерий: J = max по всей истории T_sR(t).  Пакет вариантов считается одновременно.
"""
from dataclasses import replace

import numpy as np
from scipy.optimize import minimize_scalar

import config as cfg
from .geometry import Design, build_system
from .solver import simulate

BATCH = 800  # максимальный размер пакета


def evaluate(designs, dt=cfg.DT, scheme=cfg.SCHEME, tag=""):
    """Считает список вариантов и возвращает список строк-записей."""
    rows = []
    for start in range(0, len(designs), BATCH):
        part = designs[start:start + BATCH]
        res = simulate(build_system(part), dt, scheme)
        for j, d in enumerate(part):
            J, t_peak = res.peak(j)
            rows.append({
                "эксперимент": tag, "порядок": d.order,
                "L1, мм": d.L1 * 1e3, "L2, мм": d.L2 * 1e3,
                "h_L": d.h_L, "h_R": d.h_R, "R_c": d.R_c,
                "J = max T_sR, К": J, "t пика, с": t_peak,
                "T_sR(300 с), К": res.at(cfg.T_PULSE, j),
                "t остывания, с": res.t_cool[j],
                "max|T-293| в конце, К": res.max_excess[-1, j],
                "|T_sR-293| при остывании, К": abs(
                    np.interp(res.t_cool[j], res.t, res.T_sR[:, j]) - cfg.T_INIT),
                "схема": scheme, "N1": d.n1, "N2": d.n2, "dt, с": dt,
                "солвер СЛАУ": "Томас",
            })
    return rows


def coarse_grid():
    n = int(round((cfg.L1_MAX - cfg.L1_MIN) / cfg.COARSE_STEP))
    return np.linspace(cfg.L1_MIN, cfg.L1_MAX, n + 1)


def local_minima(y):
    """Индексы локальных минимумов, включая концы отрезка."""
    out = []
    for i in range(len(y)):
        left = i == 0 or y[i] <= y[i - 1]
        right = i == len(y) - 1 or y[i] < y[i + 1]
        if left and right:
            out.append(i)
    return out


def classify(L1, tol=1e-6):
    if abs(L1 - cfg.L1_MIN) < tol:
        return "граница L1 = 2 мм"
    if abs(L1 - cfg.L1_MAX) < tol:
        return "граница L1 = 18 мм"
    return "внутренний"


def optimize_many(cases, dt=cfg.DT, scheme=cfg.SCHEME, tag=""):
    """Оптимизирует L1 для каждого случая из cases (объекты Design; L1 игнорируется).

    Возвращает (список оптимальных записей, все просчитанные записи).
    """
    grid = coarse_grid()
    coarse = evaluate([replace(c, L1=float(v)) for c in cases for v in grid], dt, scheme, tag)
    all_rows = list(coarse)
    n = len(grid)
    # кандидаты: все локальные минимумы грубого перебора
    cands = []
    for ic in range(len(cases)):
        J = [r["J = max T_sR, К"] for r in coarse[ic * n:(ic + 1) * n]]
        cands.append([(float(grid[i]), J[i]) for i in local_minima(J)])
    step = cfg.COARSE_STEP
    for _ in range(cfg.REFINE_LEVELS):
        designs, owners = [], []
        for ic, c in enumerate(cases):
            for jc, (center, _) in enumerate(cands[ic]):
                lo = max(cfg.L1_MIN, center - step)
                hi = min(cfg.L1_MAX, center + step)
                for v in np.linspace(lo, hi, 21):
                    designs.append(replace(c, L1=float(v)))
                    owners.append((ic, jc))
        rows = evaluate(designs, dt, scheme, tag)
        all_rows += rows
        for d, r, (ic, jc) in zip(designs, rows, owners):
            if r["J = max T_sR, К"] < cands[ic][jc][1]:
                cands[ic][jc] = (d.L1, r["J = max T_sR, К"])
        step /= 10.0
    best_designs = [replace(c, L1=min(cands[i], key=lambda p: p[1])[0])
                    for i, c in enumerate(cases)]
    best = evaluate(best_designs, dt, scheme, tag)
    for row, d, cand in zip(best, best_designs, cands):
        row["положение минимума"] = classify(d.L1)
        row["локальные минимумы L1, мм"] = "; ".join(f"{v * 1e3:.3f}" for v, _ in cand)
    return best, all_rows


def scipy_check(case: Design, dt=cfg.DT, scheme=cfg.SCHEME):
    """Независимая проверка оптимума методом Брента (scipy)."""
    def J(L1):
        res = simulate(build_system(replace(case, L1=float(L1))), dt, scheme)
        return res.peak()[0]

    sol = minimize_scalar(J, bounds=(cfg.L1_MIN, cfg.L1_MAX), method="bounded",
                          options={"xatol": 1e-6})
    return float(sol.x), float(sol.fun)
