"""Построение всех рисунков по фактическим данным расчёта."""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker  # noqa: F401
import numpy as np

import config as cfg
from .solver import interface_temperatures

COL = {"A": "#2a78d6", "B": "#eb6834"}
STYLE = {"A": "-", "B": "--"}
NAME = {"A": "A: материал 1 → материал 2", "B": "B: материал 2 → материал 1"}
RAMP = ["#86b6ef", "#5598e7", "#2a78d6", "#1c5cab", "#0d366b"]

plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 10, "axes.grid": True, "grid.alpha": 0.25,
    "axes.spines.top": False, "axes.spines.right": False, "lines.linewidth": 2,
    "legend.frameon": False, "savefig.dpi": 220, "savefig.bbox": "tight",
})


def _save(fig, outdir, name):
    fig.savefig(outdir / name)
    plt.close(fig)


def profiles(hist, outdir):
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.6), sharey=True)
    for ax, o in zip(axes, "AB"):
        d, res = hist[o, "opt"]
        s = res.system
        i = s.i_face[0]
        x, dx, k = s.x[:, 0] * 1e3, s.dx[:, 0], s.k[:, 0]
        xf = dx[:i].sum() * 1e3
        for color, ls, t in zip(RAMP, ("--", "-", "-.", "-", "-"), (100, 300, 500, 1000, 2000)):
            T = res.snapshots[t][:, 0]
            jt = int(np.argmin(np.abs(res.t - t)))
            Tm, Tp, _ = interface_temperatures(s, T, None, None)
            ax.plot(np.r_[0, x[:i], xf], np.r_[res.T_sL[jt, 0], T[:i], Tm], color=color, ls=ls,
                    label=f"t = {t} с (скачок {Tm - Tp:+.2f} К)")
            ax.plot(np.r_[xf, x[i:], cfg.L_TOTAL * 1e3],
                    np.r_[Tp, T[i:], res.T_sR[jt, 0]], color=color, ls=ls)
            ax.plot([xf, xf], [Tm, Tp], color=color, lw=1.2, ls=":", marker="o", ms=3.5)
        ax.axvline(xf, color="0.5", lw=0.8)
        ax.set_title(f"{NAME[o]}\nL₁ = {d.L1 * 1e3:.3f} мм, граница при x = {xf:.3f} мм")
        ax.set_xlabel("Координата x, мм")
        ax.legend(fontsize=8.5)
    axes[0].set_ylabel("Температура T, К")
    fig.suptitle("Температурные профили по толщине стенки (оптимальные конструкции)")
    fig.tight_layout()
    _save(fig, outdir, "01_profiles.png")


def surface_history(hist, outdir):
    fig, ax = plt.subplots(figsize=(9, 4.8))
    for o in "AB":
        d, res = hist[o, "opt"]
        J, tp = res.peak()
        ax.plot(res.t, res.T_sR[:, 0], color=COL[o], ls=STYLE[o],
                label=f"{NAME[o]}, L₁ = {d.L1 * 1e3:.2f} мм")
        ax.plot(tp, J, "o", color=COL[o], ms=8, mec="white", mew=1.5)
        ax.annotate(f"пик {o}: {J:.3f} К при {tp:.0f} с", (tp, J),
                    xytext=(900, J + (0.25 if o == "B" else -0.25)), fontsize=9,
                    arrowprops={"arrowstyle": "-", "color": "0.5", "lw": 0.8})
    ax.axvline(cfg.T_PULSE, color="0.4", lw=1, ls=":")
    ax.text(cfg.T_PULSE + 40, 293.15, "конец нагрева, 300 с", fontsize=9, color="0.3")
    ax.set_xlim(0, 5200)
    ax.set_xlabel("Время t, с")
    ax.set_ylabel("Температура правой поверхности, К")
    ax.set_title("Температура защищаемой поверхности во времени")
    ax.legend(loc="upper right")
    _save(fig, outdir, "02_surface_history.png")


def peak_vs_thickness(rows, best, outdir):
    fig, ax = plt.subplots(figsize=(8.5, 4.8))
    for o in "AB":
        r = rows[rows["порядок"] == o].drop_duplicates("L1, мм").sort_values("L1, мм")
        ax.plot(r["L1, мм"], r["J = max T_sR, К"], color=COL[o], ls=STYLE[o], label=NAME[o])
        b = best[best["порядок"] == o].iloc[0]
        ax.plot(b["L1, мм"], b["J = max T_sR, К"], "*", color=COL[o], ms=15, mec="white")
        ax.annotate(f"L₁* = {b['L1, мм']:.3f} мм\nJ* = {b['J = max T_sR, К']:.3f} К",
                    (b["L1, мм"], b["J = max T_sR, К"]), textcoords="offset points",
                    xytext=(0, -34) if o == "A" else (0, 14), ha="center", fontsize=9)
    ax.set_ylim(bottom=ax.get_ylim()[0] - 1.0)
    ax.set_xlabel("Толщина материала 1 L₁, мм  (L₂ = 20 мм − L₁)")
    ax.set_ylabel("Максимальная температура правой поверхности J, К")
    ax.set_title("Зависимость максимальной температуры от толщины первого слоя")
    ax.legend(loc="upper left")
    _save(fig, outdir, "04_peak_vs_thickness.png")


def contact_influence(contact, fixed, outdir):
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.4))
    for o in "AB":
        c = contact[contact["порядок"] == o]
        axes[0].plot(c["R_c"], c["J = max T_sR, К"], color=COL[o], ls=STYLE[o],
                     marker="o", label=NAME[o])
        axes[1].plot(c["R_c"], c["L1, мм"], color=COL[o], ls=STYLE[o], marker="o",
                     label=NAME[o])
    axes[0].set_ylabel("Минимальный пик J*, К")
    axes[1].set_ylabel("Оптимальная толщина L₁*, мм")
    for ax in axes:
        ax.set_xlabel("Контактное сопротивление R_c, м²·К/Вт")
        ax.legend(fontsize=8.5)
    fig.suptitle("Влияние контактного сопротивления (L₁ оптимизирована для каждого R_c)")
    fig.tight_layout()
    _save(fig, outdir, "05_contact_resistance.png")


def optimization_map(heat, outdir):
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.6), sharey=True)
    vmin, vmax = heat["J = max T_sR, К"].min(), heat["J = max T_sR, К"].max()
    for ax, o in zip(axes, "AB"):
        h = heat[heat["порядок"] == o]
        Z = h.pivot(index="R_c", columns="L1, мм", values="J = max T_sR, К")
        im = ax.pcolormesh(Z.columns, Z.index, Z.values, cmap="Blues", shading="nearest",
                           vmin=vmin, vmax=vmax, rasterized=True)
        ax.contour(Z.columns, Z.index, Z.values, levels=10, colors="0.25", linewidths=0.5)
        ax.plot(Z.columns[Z.values.argmin(axis=1)], Z.index, color="#eb6834", lw=1.8,
                label="оптимальная L₁ при данном R_c")
        m = h.loc[h["J = max T_sR, К"].idxmin()]
        ax.plot(m["L1, мм"], m["R_c"], "*", ms=16, color="#eb6834", mec="black",
                clip_on=False, zorder=5,
                label=f"минимум: {m['L1, мм']:.2f} мм; {m['R_c']:.3f}; "
                      f"{m['J = max T_sR, К']:.3f} К")
        ax.set_title(NAME[o])
        ax.set_xlabel("Толщина материала 1 L₁, мм")
        ax.grid(False)
        ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.14), fontsize=8.5)
    axes[0].set_ylabel("R_c, м²·К/Вт")
    fig.colorbar(im, ax=axes, label="J = max T_sR, К", shrink=0.9)
    fig.suptitle("Карта оптимизации по толщине и контактному сопротивлению")
    _save(fig, outdir, "06_optimization_map.png")


def spacetime(hist, outdir):
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.6), sharey=True)
    for ax, o in zip(axes, "AB"):
        d, res = hist[o, "opt"]
        s = res.system
        keep = res.t <= 3000
        t, T = res.t[keep][::4], res.field_t[keep][::4, :, 0]
        faces = np.r_[0, np.cumsum(s.dx[:, 0])] * 1e3
        tf = np.r_[t[0], (t[1:] + t[:-1]) / 2, t[-1]]
        im = ax.pcolormesh(faces, tf, T, cmap="magma", vmin=293, vmax=362, rasterized=True)
        ax.axvline(faces[s.i_face[0]], color="white", lw=1, ls="--")
        ax.axhline(cfg.T_PULSE, color="white", lw=1, ls=":")
        ax.set_title(f"{NAME[o]}, L₁ = {d.L1 * 1e3:.2f} мм")
        ax.set_xlabel("Координата x, мм")
        ax.grid(False)
    axes[0].set_ylabel("Время t, с")
    fig.colorbar(im, ax=axes, label="Температура, К")
    fig.suptitle("Эволюция температурного поля (штрих — контакт, пунктир — 300 с)")
    _save(fig, outdir, "03_spacetime.png")


def convergence(conv, opt, outdir):
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.3))
    sp = conv[conv["серия"] == "сетка"]
    for o in "AB":
        r = sp[sp["порядок"] == o]
        axes[0].loglog(r["ячеек в слое"], r["ошибка J, К"], "o", color=COL[o], ls=STYLE[o],
                       label=f"порядок {o}")
    n = np.array([5, 160])
    axes[0].loglog(n, 0.03 * (5 / n) ** 2, color="0.5", lw=1, ls=":", label="наклон 2")
    axes[0].set_xlabel("Ячеек в каждом слое")
    axes[0].set_ylabel("Ошибка пика J, К")
    axes[0].set_title("Сходимость по сетке")
    tm = conv[(conv["серия"] == "время") & (conv["порядок"] == "A")]
    for color, mark, sch, label in (("#2a78d6", "o", "BE", "неявный Эйлер"),
                                    ("#eb6834", "s", "CN", "Кранк–Николсон"),
                                    ("#4a3aa7", "^", "CN-R", "КН + Раннахер")):
        r = tm[tm["схема"] == sch]
        axes[1].loglog(r["dt, с"], r["ошибка J, К"], marker=mark, color=color, label=label)
        axes[2].loglog(r["dt, с"], r["ошибка поля t=332 с, К"], marker=mark, color=color,
                       label=label)
    for ax, title, yl in ((axes[1], "Сходимость пика по времени (порядок A)",
                           "Ошибка пика J, К"),
                          (axes[2], "Ошибка поля после скачка (t = 332 с)",
                           "Макс. ошибка поля, К")):
        ax.set_xlabel("Шаг по времени Δt, с")
        ax.set_ylabel(yl)
        ax.set_title(title)
    for ax, ticks in zip(axes, ((5, 10, 20, 40, 80, 160), (0.25, 0.5, 1, 2, 4, 8),
                                (0.25, 0.5, 1, 2, 4, 8))):
        ax.set_xticks(ticks, [f"{v:g}" for v in ticks])
        ax.xaxis.set_minor_locator(matplotlib.ticker.NullLocator())
        ax.legend(fontsize=8.5)
    fig.suptitle("Сходимость численного решения")
    fig.tight_layout()
    _save(fig, outdir, "09_convergence.png")


def reciprocity(curves, table, outdir):
    fig, axes = plt.subplots(2, 2, figsize=(11.5, 7.2))
    for col, key, title in ((0, "sym", "h_L = h_R = 10 Вт/(м²·К)"),
                            (1, "asym", "контроль: h_L = 25, h_R = 10 Вт/(м²·К)")):
        a, b = curves[key]
        ax = axes[0, col]
        ax.plot(a.t, a.T_sR[:, 0], color=COL["A"], lw=3.5, alpha=0.6, label=NAME["A"])
        ax.plot(b.t, b.T_sR[:, 0], color=COL["B"], ls="--", label=NAME["B"])
        ax.set_title(title)
        ax.set_ylabel("T правой поверхности, К")
        ax.legend(fontsize=8.5)
        n = min(a.t.size, b.t.size)
        axes[1, col].plot(a.t[:n], a.T_sR[:n, 0] - b.T_sR[:n, 0], color="0.25", lw=1.2)
        axes[1, col].set_ylabel("Разность A − B, К")
        axes[1, col].set_xlabel("Время t, с")
        for r in (0, 1):
            axes[r, col].set_xlim(0, 4000)
    fig.suptitle("Проверка тепловой взаимности (L₁ = 10 мм)")
    fig.tight_layout()
    _save(fig, outdir, "08_reciprocity.png")


def convection(conv, outdir):
    fig, axes = plt.subplots(2, 2, figsize=(11, 8), sharex=True)
    best = conv.loc[conv.groupby(["h_L", "h_R", "порядок"])["J = max T_sR, К"].idxmin()]
    colors = ["#86b6ef", "#3987e5", "#1c5cab", "#0d366b"]
    marks = ["o", "s", "^", "D"]
    for col, o in enumerate("AB"):
        for color, mark, hr in zip(colors, marks, cfg.H_R_VALUES):
            r = best[(best["порядок"] == o) & (best["h_R"] == hr)].sort_values("h_L")
            axes[0, col].plot(r["h_L"], r["J = max T_sR, К"], marker=mark, color=color,
                              label=f"h_R = {hr:g}")
            axes[1, col].plot(r["h_L"], r["L1, мм"], marker=mark, color=color,
                              label=f"h_R = {hr:g}")
        axes[0, col].set_title(NAME[o])
        axes[1, col].set_xlabel("h_L, Вт/(м²·К)")
    axes[0, 0].set_ylabel("Минимальный пик J*, К")
    axes[1, 0].set_ylabel("Оптимальная L₁*, мм")
    for row in axes:
        lo = min(a.get_ylim()[0] for a in row)
        hi = max(a.get_ylim()[1] for a in row)
        for a in row:
            a.set_ylim(lo, hi)
    axes[0, 0].legend(fontsize=9)
    fig.suptitle("Влияние внешнего теплообмена на оптимальное решение")
    fig.tight_layout()
    _save(fig, outdir, "07_convection.png")
