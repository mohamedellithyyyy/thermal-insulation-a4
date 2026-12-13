"""Точка входа: расчёты, эксперименты, проверки, таблицы и рисунки.

Запуск:  python main.py               — всё
         python main.py --stage base  — только один этап
"""
import argparse
import json
import platform
import time
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd
import scipy

import config as cfg
from src import experiments as ex
from src import validation as va
from src import visualization as vis

ROOT = Path(__file__).resolve().parent
TABLES = ROOT / "results" / "tables"
FIGS = ROOT / "results" / "figures"
DATA = ROOT / "results" / "simulation_data"
STAGES = ("base", "parameters", "validation", "convergence")


def save(df, name, folder=TABLES):
    df.to_csv(folder / f"{name}.csv", index=False, float_format="%.10g",
              encoding="utf-8")
    return df


def stage_base():
    best, rows = ex.baseline()
    save(best, "baseline_optimum")
    save(rows, "baseline_all_designs", DATA)
    hist = ex.histories(best)
    for (o, label), (d, res) in hist.items():
        pd.DataFrame({
            "t, с": res.t, "T_sL, К": res.T_sL[:, 0], "T_sR, К": res.T_sR[:, 0],
            "max|T-293|, К": res.max_excess[:, 0], "E, Дж/м²": res.energy[:, 0],
        }).to_csv(DATA / f"history_{o}_{label}.csv", index=False, float_format="%.10g")
        np.savez_compressed(DATA / f"field_{o}_{label}.npz", t=res.t, x=res.system.x[:, 0],
                            T=res.field_t[:, :, 0])
    demo = []
    for (o, label), (d, res) in hist.items():
        J, tp = res.peak()
        demo.append({"порядок": o, "конструкция": label, "L1, мм": d.L1 * 1e3, "J, К": J,
                     "t пика, с": tp, "T_sR(300 с), К": res.at(300),
                     "t остывания, с": res.t_cool[0],
                     "max|T-293| в конце, К": res.max_excess[-1, 0],
                     "T_sR - 293 при t остывания, К":
                         res.at(res.t_cool[0]) - cfg.T_INIT})
    save(pd.DataFrame(demo), "baseline_designs")
    brent = []
    from src.geometry import Design
    from src.optimization import scipy_check
    for o in "AB":
        L1, J = scipy_check(Design(order=o))
        brent.append({"порядок": o, "L1 (Брент), мм": L1 * 1e3, "J (Брент), К": J})
    save(pd.DataFrame(brent), "optimum_brent_check")
    vis.profiles(hist, FIGS)
    vis.surface_history(hist, FIGS)
    vis.peak_vs_thickness(rows, best, FIGS)
    vis.spacetime(hist, FIGS)


def stage_parameters():
    best, rows = ex.convection()
    save(best, "convection_optimum")
    save(rows, "convection_all_designs", DATA)
    vis.convection(best, FIGS)
    cbest, crows = ex.contact()
    save(cbest, "contact_optimum")
    save(crows, "contact_all_designs", DATA)
    fixed = save(ex.contact_fixed_thickness(), "contact_fixed_L1")
    vis.contact_influence(cbest, fixed, FIGS)
    heat = save(ex.heatmap(), "heatmap_L1_Rc", DATA)
    save(heat.loc[heat.groupby("порядок")["J = max T_sR, К"].idxmin()], "heatmap_minimum")
    vis.optimization_map(heat, FIGS)


def stage_validation():
    for name in ("solver_comparison", "stationary", "energy_adiabatic",
                 "energy_convective", "homogeneous", "bounds"):
        print(f"  - {name}", flush=True)
        save(getattr(va, name)(), f"check_{name}")
    print("  - reciprocity", flush=True)
    table, curves = va.reciprocity()
    save(table, "check_reciprocity")
    for key, (a, b) in curves.items():
        n = min(a.t.size, b.t.size)
        pd.DataFrame({"t, с": a.t[:n], "T_sR порядок A, К": a.T_sR[:n, 0],
                      "T_sR порядок B, К": b.T_sR[:n, 0]}).to_csv(
            DATA / f"reciprocity_{key}.csv", index=False, float_format="%.15g")
    vis.reciprocity(curves, table, FIGS)


def stage_convergence():
    best = pd.read_csv(TABLES / "baseline_optimum.csv")
    L1 = {r["порядок"]: round(r["L1, мм"], 3) / 1e3 for _, r in best.iterrows()}
    conv = save(va.convergence(L1), "convergence_fixed_design")
    opt = save(va.convergence_optimum(), "convergence_optimum")
    vis.convergence(conv, opt, FIGS)


def main():
    ap = argparse.ArgumentParser(description="Расчёт многослойной теплоизоляции (A4)")
    ap.add_argument("--stage", choices=STAGES, help="выполнить только один этап")
    args = ap.parse_args()
    for folder in (TABLES, FIGS, DATA):
        folder.mkdir(parents=True, exist_ok=True)
    for stage in ([args.stage] if args.stage else STAGES):
        t0 = time.time()
        print(f"Этап «{stage}»...", flush=True)
        globals()[f"stage_{stage}"]()
        print(f"Этап «{stage}» выполнен за {time.time() - t0:.0f} с", flush=True)
    settings = {k: v for k, v in vars(cfg).items() if k.isupper()}
    settings["версии"] = {"python": platform.python_version(), "numpy": np.__version__,
                          "scipy": scipy.__version__, "matplotlib": matplotlib.__version__,
                          "pandas": pd.__version__}
    (DATA / "settings.json").write_text(json.dumps(settings, ensure_ascii=False, indent=2),
                                        encoding="utf-8")


if __name__ == "__main__":
    main()
