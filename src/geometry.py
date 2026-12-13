"""Конструкция стенки, сетка конечных объёмов и тепловые сопротивления.

Порядок "A": горячая среда | материал 1 | материал 2 | холодная среда.
Порядок "B": горячая среда | материал 2 | материал 1 | холодная среда.
Толщина и число ячеек «принадлежат» материалу и переезжают вместе с ним.
Коэффициенты h_L и h_R «принадлежат» поверхностям и не переставляются.
Граница материалов всегда совпадает с гранью сетки.
"""
from dataclasses import dataclass

import numpy as np

import config as cfg
from .materials import M1, M2, Material


@dataclass(frozen=True)
class Design:
    """Один расчётный вариант."""
    L1: float = cfg.L1_BASE
    order: str = "A"
    h_L: float = cfg.H_L
    h_R: float = cfg.H_R
    R_c: float = cfg.R_C_BASE
    n1: int = cfg.N1
    n2: int = cfg.N2
    m1: Material = M1
    m2: Material = M2
    L_total: float = cfg.L_TOTAL

    @property
    def L2(self) -> float:
        return self.L_total - self.L1

    def layers(self):
        """Список слоёв слева направо: (материал, толщина, число ячеек)."""
        a = (self.m1, self.L1, self.n1)
        b = (self.m2, self.L2, self.n2)
        if self.order == "A":
            return [a, b]
        if self.order == "B":
            return [b, a]
        raise ValueError(f"Неизвестный порядок слоёв: {self.order}")


@dataclass
class System:
    """Дискретная система для пакета из M вариантов с одинаковым числом ячеек N.

    Все массивы имеют форму (N, M) или (N+1, M) для граней.
    """
    dx: np.ndarray      # ширины ячеек, м
    x: np.ndarray       # центры ячеек, м
    k: np.ndarray       # теплопроводность в ячейках
    C: np.ndarray       # теплоёмкость ячейки на 1 м², Дж/(м²·К)
    G: np.ndarray       # проводимости граней, Вт/(м²·К); G[0] = G_L, G[N] = G_R
    i_face: np.ndarray  # номер грани контакта (0..N) для каждого варианта
    R_c: np.ndarray     # контактное сопротивление для каждого варианта

    @property
    def N(self):
        return self.C.shape[0]

    @property
    def M(self):
        return self.C.shape[1]


def build_system(designs) -> System:
    """Собирает сетку и сопротивления для списка вариантов."""
    if isinstance(designs, Design):
        designs = [designs]
    cols = []
    for d in designs:
        if not (0.0 < d.L1 < d.L_total):
            raise ValueError("Толщина слоя должна лежать внутри (0, L)")
        dx, k, rc = [], [], []
        for mat, thickness, n in d.layers():
            dx += [thickness / n] * n
            k += [mat.k] * n
            rc += [mat.rho_cp] * n
        cols.append((np.array(dx), np.array(k), np.array(rc), d.layers()[0][2]))
    if len({c[0].size for c in cols}) != 1:
        raise ValueError("В пакете все варианты должны иметь одинаковое число ячеек")

    dx = np.column_stack([c[0] for c in cols])
    k = np.column_stack([c[1] for c in cols])
    C = np.column_stack([c[2] for c in cols]) * dx
    i_face = np.array([c[3] for c in cols])
    R_c = np.array([d.R_c for d in designs], dtype=float)
    h_L = np.array([d.h_L for d in designs], dtype=float)
    h_R = np.array([d.h_R for d in designs], dtype=float)

    N, M = dx.shape
    half = dx / (2.0 * k)                      # сопротивления половин ячеек
    G = np.zeros((N + 1, M))
    R_int = half[:-1] + half[1:]               # обычные внутренние грани
    R_int[i_face - 1, np.arange(M)] += R_c     # контактное сопротивление — только здесь
    G[1:-1] = 1.0 / R_int
    # G = 1/(dx/2k + 1/h); такая запись допускает и h = 0 (адиабатическая граница)
    G[0] = h_L / (1.0 + h_L * half[0])
    G[-1] = h_R / (1.0 + h_R * half[-1])
    x = np.cumsum(dx, axis=0) - dx / 2.0
    return System(dx=dx, x=x, k=k, C=C, G=G, i_face=i_face, R_c=R_c)


def stationary_flux(d: Design, T_left: float, T_right: float) -> float:
    """Стационарный поток по схеме последовательных сопротивлений (только проверка)."""
    R = 1.0 / d.h_L + d.L1 / d.m1.k + d.L2 / d.m2.k + d.R_c + 1.0 / d.h_R
    return (T_left - T_right) / R
