"""Контрольные эксперименты и проверки решателя."""
from dataclasses import replace

import numpy as np
import pandas as pd
from scipy.linalg import eigh_tridiagonal
from scipy.optimize import brentq
from scipy.sparse import diags
from scipy.sparse.linalg import cg

import config as cfg
from .geometry import Design, build_system, stationary_flux
from .materials import M1, M2
from .optimization import evaluate, optimize_many
from .solver import Thomas, face_fluxes, interface_temperatures, simulate


# ---------------------------------------------------------------------------
# Независимый эталон по времени: точное решение полудискретной системы
# ---------------------------------------------------------------------------
class Modal:
    """Разложение по собственным векторам для C dT/dt = -K T + b (один вариант).

    Не использует ни алгоритм Томаса, ни разностные схемы по времени.
    """

    def __init__(self, design):
        s = build_system(design)
        self.s = s
        C, G = s.C[:, 0], s.G[:, 0]
        self.sq = np.sqrt(C)
        lam, V = eigh_tridiagonal((G[:-1] + G[1:]) / C,
                                  -G[1:-1] / (self.sq[:-1] * self.sq[1:]))
        self.lam, self.V = lam, V
        b = np.zeros(C.size)
        b[0] = G[0] * (cfg.T_HOT - cfg.T_COLD)
        # стационарный избыток температуры при нагреве
        self.u_ss = V @ ((V.T @ (b / self.sq)) / lam) / self.sq

    def field(self, t):
        """Избыток температуры u = T - 293 в моменты t, форма (len(t), N)."""
        t = np.atleast_1d(np.asarray(t, dtype=float))
        a = self.V.T @ (self.sq * self.u_ss)
        heat_t = np.minimum(t, cfg.T_PULSE)
        # коэффициенты к концу нагрева, затем свободное остывание
        coef = a * (1.0 - np.exp(-np.outer(heat_t, self.lam)))
        coef *= np.exp(-np.outer(np.maximum(t - cfg.T_PULSE, 0.0), self.lam))
        return coef @ self.V.T / self.sq

    def surface(self, t):
        s = self.s
        factor = 1.0 - s.G[-1, 0] * s.dx[-1, 0] / (2 * s.k[-1, 0])
        return cfg.T_COLD + factor * self.field(t)[:, -1]

    def peak(self):
        """Точный максимум T_sR полудискретной задачи."""
        t = np.linspace(0, cfg.T_END, 5001)
        i = int(np.argmax(self.surface(t)))
        for half in (1.0, 0.01):
            tt = np.linspace(max(t[i] - half, 0), t[i] + half, 201)
            y = self.surface(tt)
            t, i = tt, int(np.argmax(y))
        return float(y[i]), float(t[i])

    def cooling_time(self):
        lo, hi = cfg.T_PULSE, 1.0e5
        return brentq(lambda t: np.abs(self.field(t)).max() - cfg.COOL_TOL, lo, hi,
                      xtol=1e-6)


# ---------------------------------------------------------------------------
# 1. Алгоритм Томаса против LAPACK и модального решения
# ---------------------------------------------------------------------------
def solver_comparison(L1_values=(0.004, 0.00665, 0.010)):
    rows = []
    for order in ("A", "B"):
        for L1 in L1_values:
            d = Design(order=order, L1=L1)
            s = build_system(d)
            a = simulate(s, store_field=True)
            b = simulate(s, store_field=True, linear_solver="banded")
            m = Modal(d)
            J_m, tp_m = m.peak()
            rows.append({
                "порядок": order, "L1, мм": L1 * 1e3,
                "max|T_Томас - T_LAPACK|, К": np.abs(a.field_t - b.field_t).max(),
                "J (CN-R, dt=1 с), К": a.peak()[0], "J (модальное), К": J_m,
                "разность J, К": a.peak()[0] - J_m,
                "разность t пика, с": a.peak()[1] - tp_m,
            })
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# 2. Стационарная проверка
# ---------------------------------------------------------------------------
def stationary():
    rows = []
    for L1, R_c, hl, hr in ((0.010, 0.01, 25, 10), (0.004, 0.02, 25, 10),
                            (0.016, 0.0, 50, 20), (0.010, 0.01, 10, 10)):
        for order in ("A", "B"):
            d = Design(order=order, L1=L1, R_c=R_c, h_L=hl, h_R=hr)
            s = build_system(d)
            res = simulate(s, dt=10.0, scheme="BE", t_pulse=None, t_end=40000.0,
                           until_cool=False)
            T = res.T_final
            q = face_fluxes(s, T, cfg.T_HOT, cfg.T_COLD)[:, 0]
            q_an = stationary_flux(d, cfg.T_HOT, cfg.T_COLD)
            Tm, Tp, qi = interface_temperatures(s, T[:, 0], cfg.T_HOT, cfg.T_COLD)
            rows.append({
                "порядок": order, "L1, мм": L1 * 1e3, "R_c": R_c, "h_L": hl, "h_R": hr,
                "q аналит., Вт/м²": q_an, "q левая гр., Вт/м²": q[0],
                "q контакт, Вт/м²": qi, "q правая гр., Вт/м²": q[-1],
                "макс. отн. ошибка q по граням": np.abs(q / q_an - 1).max(),
                "T_- − T_+, К": Tm - Tp, "R_c·q, К": R_c * qi,
            })
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# 3. Сохранение энергии
# ---------------------------------------------------------------------------
def _adiabatic_setup(n):
    d = Design(h_L=0.0, h_R=0.0, n1=n, n2=n)
    s = build_system(d)
    T0 = np.where(s.x[:, 0] < cfg.L_TOTAL / 2, cfg.T_HOT, cfg.T_INIT)
    return s, T0


def energy_adiabatic():
    rows = []
    for n in (10, 40, 160):
        for scheme in ("BE", "CN", "CN-R"):
            for dt in (1.0, 10.0):
                s, T0 = _adiabatic_setup(n)
                res = simulate(s, dt, scheme, T0=T0, t_pulse=None, t_end=5000.0,
                               until_cool=False)
                E = res.energy[:, 0]
                E_exc = E[0] - (s.C[:, 0] * cfg.T_INIT).sum()
                rows.append({
                    "ячеек в слое": n, "схема": scheme, "dt, с": dt, "решатель": "Томас",
                    "E(0), Дж/м²": E[0],
                    "max|E(t)-E(0)|, Дж/м²": np.abs(E - E[0]).max(),
                    "отн. небаланс (к избыточной энергии)": np.abs(E - E[0]).max() / E_exc,
                })
    # зависимость от допуска итерационного решателя (метод сопряжённых градиентов)
    s, T0 = _adiabatic_setup(40)
    C, G, dt = s.C[:, 0], s.G[:, 0], 10.0
    A = diags([-G[1:-1], C / dt + G[:-1] + G[1:], -G[1:-1]], [-1, 0, 1]).tocsr()
    E0 = (C * T0).sum()
    E_exc = E0 - cfg.T_INIT * C.sum()
    for tol in (1e-4, 1e-6, 1e-8, 1e-10, 1e-12):
        T, worst = T0.copy(), 0.0
        for _ in range(500):
            T, info = cg(A, C / dt * T, x0=T, rtol=tol, atol=0.0, maxiter=2000)
            worst = max(worst, abs((C * T).sum() - E0))
        rows.append({
            "ячеек в слое": 40, "схема": "BE", "dt, с": dt,
            "решатель": f"сопр. градиенты, rtol={tol:.0e}", "E(0), Дж/м²": E0,
            "max|E(t)-E(0)|, Дж/м²": worst,
            "отн. небаланс (к избыточной энергии)": worst / E_exc,
        })
    return pd.DataFrame(rows)


def energy_convective():
    """Баланс ΔE = ∫(q_L - q_R)dt при конвективных границах."""
    rows = []
    for order in ("A", "B"):
        for scheme in ("BE", "CN", "CN-R"):
            for dt in (1.0, 8.0):
                res = simulate(build_system(Design(order=order)), dt, scheme)
                dE = res.energy[:, 0] - res.energy[0, 0]
                rows.append({
                    "порядок": order, "схема": scheme, "dt, с": dt,
                    "max ΔE, Дж/м²": dE.max(),
                    "max|ΔE − приток|, Дж/м²": np.abs(dE - res.heat_in[:, 0]).max(),
                    "отн. небаланс": np.abs(dE - res.heat_in[:, 0]).max() / dE.max(),
                })
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# 4. Однородная стенка: аналитический ряд
# ---------------------------------------------------------------------------
class HomogeneousAnalytic:
    """Однородная стенка с условиями третьего рода на обеих сторонах.

    Ряд по собственным функциям X(x) = cos λx + (H1/λ) sin λx, H = h/k, где λ —
    корни (λ² − H1·H2) sin λL − λ (H1 + H2) cos λL = 0. Импульс строится
    суперпозицией двух ступенчатых откликов.
    """

    def __init__(self, material=M1, L=cfg.L_TOTAL, h_L=cfg.H_L, h_R=cfg.H_R, n_modes=200):
        k = material.k
        self.alpha, self.L = material.alpha, L
        H1, H2 = h_L / k, h_R / k
        self.H1 = H1

        def f(lam):
            return (lam**2 - H1 * H2) * np.sin(lam * L) - lam * (H1 + H2) * np.cos(lam * L)

        roots, step = [], np.pi / L / 50
        a = 1e-6
        while len(roots) < n_modes:
            b = a + step
            if f(a) * f(b) < 0:
                roots.append(brentq(f, a, b, xtol=1e-12))
            a = b
        self.lam = np.array(roots)

        dT = cfg.T_HOT - cfg.T_COLD
        q = dT / (1 / h_L + L / k + 1 / h_R)
        self.u0, self.slope = dT - q / h_L, -q / k    # стационарный профиль u0 + slope·x

        xg, wg = np.polynomial.legendre.leggauss(2000)
        xg, wg = (xg + 1) * L / 2, wg * L / 2
        X = self._modes(xg)
        u_ss = self.u0 + self.slope * xg
        self.a = (X.T * wg @ u_ss) / (X.T**2 @ wg)

    def _modes(self, x):
        arg = np.outer(x, self.lam)
        return np.cos(arg) + self.H1 / self.lam * np.sin(arg)

    def _step(self, x, t):
        u_ss = self.u0 + self.slope * x
        return u_ss - self._modes(x) @ (self.a * np.exp(-self.alpha * self.lam**2 * t))

    def T(self, x, t):
        x = np.atleast_1d(np.asarray(x, dtype=float))
        if t <= 0:
            return np.full(x.shape, cfg.T_INIT)
        u = self._step(x, t)
        if t > cfg.T_PULSE:
            u = u - self._step(x, t - cfg.T_PULSE)
        return cfg.T_INIT + u


def homogeneous(material=M1):
    """Сходимость по сетке (dt мал) и по времени (сетка мелкая) к аналитическому ряду."""
    exact = HomogeneousAnalytic(material)
    times = np.array([100.0, 300.0, 500.0, 1000.0, 2000.0])
    y_exact = {t: exact.T(cfg.L_TOTAL, t)[0] for t in times}

    def errors(n, dt, scheme):
        d = Design(m1=material, m2=material, R_c=0.0, n1=n, n2=n)
        s = build_system(d)
        res = simulate(s, dt, scheme, snapshot_times=tuple(times))
        e_field = max(np.abs(res.snapshots[t][:, 0] - exact.T(s.x[:, 0], t)).max()
                      for t in times)
        e_surf = max(abs(res.at(t) - y_exact[t]) for t in times)
        return e_field, e_surf

    rows = []
    for n in (5, 10, 20, 40, 80):
        ef, es = errors(n, 0.05, "CN-R")
        rows.append({"серия": "сетка", "схема": "CN-R", "ячеек всего": 2 * n, "dt, с": 0.05,
                     "ошибка поля, К": ef, "ошибка T_sR, К": es})
    for scheme in ("BE", "CN-R"):
        for dt in (10.0, 5.0, 2.0, 1.0):
            ef, es = errors(320, dt, scheme)
            rows.append({"серия": "время", "схема": scheme, "ячеек всего": 640, "dt, с": dt,
                         "ошибка поля, К": ef, "ошибка T_sR, К": es})
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# 5. Тепловая взаимность при h_L = h_R
# ---------------------------------------------------------------------------
def _pair(L1, R_c, h_L, h_R, nA, nB, dt, scheme):
    """Два расчёта с переставленными слоями; nA, nB — (n1, n2) для порядков A и B."""
    out = []
    for order, (n1, n2) in (("A", nA), ("B", nB)):
        d = Design(order=order, L1=L1, R_c=R_c, h_L=h_L, h_R=h_R, n1=n1, n2=n2)
        s = build_system(d)
        out.append((s, simulate(s, dt, scheme, store_field=True)))
    return out


def reciprocity():
    rows, curves = [], {}

    def add(kind, L1, R_c, h_L, h_R, nA, nB, dt, scheme="CN-R"):
        (sa, a), (sb, b) = _pair(L1, R_c, h_L, h_R, nA, nB, dt, scheme)
        n = min(a.t.size, b.t.size)
        diff = np.abs(a.T_sR[:n, 0] - b.T_sR[:n, 0]).max()
        # различие внутренних полей в одинаковых координатах x
        jf = [int(np.argmin(np.abs(a.t - t))) for t in (100, 300, 500, 1000)]
        inner = max(np.abs(a.field_t[i, :, 0] - np.interp(
            sa.x[:, 0], sb.x[:, 0], b.field_t[i, :, 0])).max() for i in jf)
        rows.append({
            "тест": kind, "L1, мм": L1 * 1e3, "R_c": R_c, "h_L": h_L, "h_R": h_R,
            "ячеек (A: м1+м2)": f"{nA[0]}+{nA[1]}", "ячеек (B: м1+м2)": f"{nB[0]}+{nB[1]}",
            "схема": scheme, "dt, с": dt, "max|ΔT_sR|, К": diff,
            "max|ΔT| внутри стенки, К": inner,
        })
        return a, b

    a, b = add("симметричный, основной", 0.010, 0.01, cfg.H_SYM, cfg.H_SYM,
               (40, 40), (40, 40), 1.0)
    curves["sym"] = (a, b)
    for L1, Rc in ((0.004, 0.0), (0.004, 0.02), (0.014, 0.01)):
        add("симметричный, другие параметры", L1, Rc, 10, 10, (40, 40), (40, 40), 1.0)
    # сетка, «переезжающая» вместе с материалом: дискретная взаимность точна
    for n, dt in ((5, 8.0), (20, 2.0), (80, 0.5)):
        for scheme in ("BE", "CN"):
            add("зеркальная сетка", 0.010, 0.01, 10, 10, (n, 2 * n), (n, 2 * n), dt, scheme)
    # сетка привязана к положению слоя: взаимность выполняется лишь приближённо
    for n, dt in ((4, 4.0), (8, 2.0), (16, 1.0), (32, 0.5), (64, 0.25)):
        add("незеркальная сетка", 0.010, 0.01, 10, 10, (n, 3 * n), (3 * n, n), dt)
    a, b = add("контроль: h_L ≠ h_R", 0.010, 0.01, cfg.H_L, cfg.H_R, (40, 40), (40, 40), 1.0)
    curves["asym"] = (a, b)
    return pd.DataFrame(rows), curves


# ---------------------------------------------------------------------------
# 6. Физические границы (принцип максимума)
# ---------------------------------------------------------------------------
def bounds():
    rows = []
    for order in ("A", "B"):
        for scheme in ("BE", "CN", "CN-R"):
            for dt in (1.0, 8.0, 50.0, 100.0):
                res = simulate(build_system(Design(order=order)), dt, scheme)
                lo, hi = float(res.T_min[0]), float(res.T_max[0])
                rows.append({
                    "порядок": order, "схема": scheme, "dt, с": dt,
                    "min T, К": lo, "max T, К": hi,
                    "границы [293; 373] соблюдены":
                        "да" if lo >= 293 - 1e-9 and hi <= 373 + 1e-9 else "нет",
                    "J, К": res.peak()[0],
                })
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# 7. Сходимость по сетке и по времени
# ---------------------------------------------------------------------------
def convergence(L1_fixed):
    """Погрешности при фиксированной конструкции (L1_fixed[порядок])."""
    rows = []
    for order in ("A", "B"):
        d0 = Design(order=order, L1=L1_fixed[order])
        # пространственная погрешность: точное интегрирование по времени
        ref = Modal(replace(d0, n1=640, n2=640))
        J_ref, t_ref, c_ref = *ref.peak(), ref.cooling_time()
        for n in (5, 10, 20, 40, 80, 160):
            m = Modal(replace(d0, n1=n, n2=n))
            J, tp, tc = *m.peak(), m.cooling_time()
            rows.append({"серия": "сетка", "порядок": order, "схема": "точное по t",
                         "ячеек в слое": n, "dt, с": 0.0, "J, К": J, "t пика, с": tp,
                         "t остывания, с": tc, "ошибка J, К": abs(J - J_ref),
                         "ошибка t пика, с": abs(tp - t_ref),
                         "ошибка t остывания, с": abs(tc - c_ref)})
        # временная погрешность: эталон — точное решение на той же сетке
        m = Modal(d0)
        J_ref, t_ref, c_ref = *m.peak(), m.cooling_time()
        s = build_system(d0)
        check_t = (32.0, 300.0, 332.0, 1004.0)
        for scheme in ("BE", "CN", "CN-R"):
            for dt in (8.0, 4.0, 2.0, 1.0, 0.5, 0.25):
                res = simulate(s, dt, scheme, store_field=True)
                J, tp = res.peak()
                tc = res.cooling_time_interp()
                errs = {}
                for t in check_t:
                    i = int(np.argmin(np.abs(res.t - t)))
                    assert abs(res.t[i] - t) < 1e-9
                    errs[t] = np.abs(res.field_t[i, :, 0] - cfg.T_INIT
                                     - m.field(t)[0]).max()
                rows.append({"серия": "время", "порядок": order, "схема": scheme,
                             "ячеек в слое": cfg.N1, "dt, с": dt, "J, К": J, "t пика, с": tp,
                             "t остывания, с": tc, "ошибка J, К": abs(J - J_ref),
                             "ошибка t пика, с": abs(tp - t_ref),
                             "ошибка t остывания, с": abs(tc - c_ref),
                             "ошибка поля t=32 с, К": errs[32.0],
                             "ошибка поля t=332 с, К": errs[332.0]})
    return pd.DataFrame(rows)


def convergence_optimum():
    """Повторная оптимизация при разных сетках, шагах и схемах."""
    settings = [(10, 1.0, "CN-R"), (20, 1.0, "CN-R"), (40, 1.0, "CN-R"), (80, 1.0, "CN-R"),
                (160, 1.0, "CN-R"), (80, 0.25, "CN-R"),
                (40, 8.0, "CN-R"), (40, 4.0, "CN-R"), (40, 2.0, "CN-R"), (40, 0.5, "CN-R"),
                (40, 4.0, "BE"), (40, 2.0, "BE"), (40, 1.0, "BE"), (40, 0.5, "BE"),
                (40, 1.0, "CN")]
    rows = []
    for n, dt, scheme in settings:
        cases = [Design(order=o, n1=n, n2=n) for o in ("A", "B")]
        best, _ = optimize_many(cases, dt=dt, scheme=scheme, tag="сходимость")
        rows += best
    df = pd.DataFrame(rows)
    return df[["схема", "N1", "N2", "dt, с", "порядок", "L1, мм", "J = max T_sR, К",
               "t пика, с", "t остывания, с"]]
