"""Исследовательские эксперименты: базовый, h_L/h_R, R_c, толщина."""
from dataclasses import replace

import numpy as np
import pandas as pd

import config as cfg
from .geometry import Design, build_system, stationary_flux
from .optimization import evaluate, optimize_many
from .solver import simulate

ORDERS = ("A", "B")


def baseline():
    """Оптимизация обоих порядков при базовых h_L, h_R, R_c."""
    best, rows = optimize_many([Design(order=o) for o in ORDERS], tag="базовый")
    return pd.DataFrame(best), pd.DataFrame(rows)


def histories(best):
    """Полные истории (с полем температуры) для оптимумов и конструкции L1 = 10 мм."""
    out = {}
    for o in ORDERS:
        L1_opt = float(best.loc[best["порядок"] == o, "L1, мм"].iloc[0]) / 1e3
        for label, L1 in (("opt", L1_opt), ("base", cfg.L1_BASE)):
            d = Design(order=o, L1=L1)
            res = simulate(build_system(d), store_field=True,
                           snapshot_times=(100, 300, 500, 1000, 2000))
            out[o, label] = (d, res)
    return out


def convection():
    """Все сочетания h_L × h_R."""
    cases = [Design(order=o, h_L=hl, h_R=hr)
             for hl in cfg.H_L_VALUES for hr in cfg.H_R_VALUES for o in ORDERS]
    best, rows = optimize_many(cases, tag="теплообмен")
    return pd.DataFrame(best), pd.DataFrame(rows)


def contact():
    """Оптимизация при заданных значениях R_c."""
    cases = [Design(order=o, R_c=rc) for rc in cfg.R_C_VALUES for o in ORDERS]
    best, rows = optimize_many(cases, tag="контакт")
    best = pd.DataFrame(best)
    # стационарная характеристика той же конструкции (для сравнения, не модель расчёта)
    q = [stationary_flux(Design(order=r["порядок"], L1=r["L1, мм"] / 1e3, R_c=r["R_c"]),
                         cfg.T_HOT, cfg.T_COLD) for _, r in best.iterrows()]
    best["q_ст, Вт/м²"] = q
    best["T_sR стационарная, К"] = cfg.T_COLD + best["q_ст, Вт/м²"] / best["h_R"]
    return best, pd.DataFrame(rows)


def contact_fixed_thickness():
    """Влияние R_c при фиксированной толщине L1 = 10 мм."""
    designs = [Design(order=o, R_c=rc) for rc in cfg.R_C_VALUES for o in ORDERS]
    df = pd.DataFrame(evaluate(designs, tag="контакт, L1 = 10 мм"))
    df["q_ст, Вт/м²"] = [stationary_flux(d, cfg.T_HOT, cfg.T_COLD) for d in designs]
    df["T_sR стационарная, К"] = cfg.T_COLD + df["q_ст, Вт/м²"] / df["h_R"]
    return df


def heatmap():
    """J(L1, R_c) на плотной сетке параметров для обоих порядков."""
    L1 = np.linspace(cfg.L1_MIN, cfg.L1_MAX, 65)
    Rc = np.linspace(cfg.R_C_VALUES[0], cfg.R_C_VALUES[-1], 41)
    frames = []
    for o in ORDERS:
        designs = [Design(order=o, L1=float(a), R_c=float(r)) for r in Rc for a in L1]
        frames.append(pd.DataFrame(evaluate(designs, tag="карта L1-Rc")))
    return pd.concat(frames, ignore_index=True)
