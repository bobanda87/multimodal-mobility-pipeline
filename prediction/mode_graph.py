"""
Figure for the thesis (4.6.7.3): relations between modes in Oslo drawn as a graph of nodes.

Panel a: the four modes, an edge for every pair, its width the raw 15-minute correlation of the delays, solid when the
correlation stays without the daily rhythm (95 % interval above zero) and dashed when it does not. The two directions
that survive FDR (metro -> rail, bus -> tram, mean lead correlation 15-60 min) are curved arrows outside the square.
Panel b: road congestion (travel time ratio) against the delay of each mode, the same encoding.
Every number is read from the results of the run, nothing is typed in:

  mode_regimes/comovement.csv, comovement_rhythm.csv     co-movement, regime "all"
  mode_influence/lead_asymmetry.csv                      direction, raw and daily rhythm removed
  hypothesis_links/hypothesis_links.csv                  congestion -> delay by mode, raw and daily rhythm removed

  PYTHONPATH=. .venv/bin/python -m prediction.mode_graph --results prediction/results/final_2026-12-25
"""
import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.patches import FancyArrowPatch

NAME = {"bus": "Аутобус", "tram": "Трамвај", "metro": "Метро", "rail": "Воз"}
NODE = "#257de0"      # categorical slot 1: the modes
ARROW = "#f47230"     # categorical slot 2: direction
EDGE = "#4d4d4d"
CONTEXT = "#8c8c8c"   # neutral: road congestion, not a mode
TEXT = "#191919"
TEXT2 = "#666666"


def fmt(x, nd=2):
    s = f"{x:+.{nd}f}" if nd == 3 else f"{x:.{nd}f}"
    return s.replace(".", ",").replace("-", "−")


def load(res: Path):
    raw = pd.read_csv(res / "mode_regimes/comovement.csv")
    rhy = pd.read_csv(res / "mode_regimes/comovement_rhythm.csv")
    raw, rhy = raw[raw.regime == "all"].set_index("pair"), rhy[rhy.regime == "all"].set_index("pair")
    co = {p: (raw.loc[p, "r"], rhy.loc[p, "r"], rhy.loc[p, "lo"] > 0) for p in raw.index}

    la = pd.read_csv(res / "mode_influence/lead_asymmetry.csv")
    lead = {}
    for p in ["metro - rail", "bus - tram"]:
        a = la[(la.design == "raw, day level kept (main)") & (la.pair == p)].iloc[0]
        b = la[(la.design == "daily rhythm removed (check)") & (la.pair == p)].iloc[0]
        lead[p] = (a.lead_asymmetry, b.lead_asymmetry, b.asym_lo > 0)

    h = pd.read_csv(res / "hypothesis_links/hypothesis_links.csv")
    h = h[h.test == "congestion"].set_index("row")
    cong = {}
    for m in NAME:
        a = h.loc[f"road travel time ratio vs {m} delay | all"]
        b = h.loc[f"road travel time ratio vs {m} delay | all | daily rhythm removed (check)"]
        cong[m] = (a.estimate, b.estimate, b.lo > 0)
    return co, lead, cong


def node(ax, xy, text, color, r=0.17):
    ax.add_patch(plt.Circle(xy, r, color=color, zorder=3, ec="white", lw=2))
    ax.text(*xy, text, ha="center", va="center", color="white", fontsize=10, fontweight="bold", zorder=4)


def edge(ax, a, b, r_raw, r_rhy, stays, t=0.5, off=(0, 0)):
    ax.plot([a[0], b[0]], [a[1], b[1]], color=EDGE, lw=1 + 11 * r_raw, ls="-" if stays else (0, (3, 2)),
            solid_capstyle="round", zorder=1)
    x, y = a[0] + t * (b[0] - a[0]) + off[0], a[1] + t * (b[1] - a[1]) + off[1]
    ax.text(x, y, f"{fmt(r_raw)} / {fmt(r_rhy)}", ha="center", va="center", fontsize=9, color=TEXT, zorder=5,
            bbox=dict(boxstyle="round,pad=0.25", fc="white", ec="none"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default="prediction/results/final_2026-12-25")
    ap.add_argument("--out", default=None, help="default: <results>/figures")
    args = ap.parse_args()
    res = Path(args.results)
    out = Path(args.out) if args.out else res / "figures"
    out.mkdir(parents=True, exist_ok=True)
    co, lead, cong = load(res)

    plt.rcParams["font.family"] = "DejaVu Sans"
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(11, 5.8), gridspec_kw={"width_ratios": [1, 1]})
    for ax in (a1, a2):
        ax.set_aspect("equal")
        ax.axis("off")

    # a) co-movement and direction
    P = {"bus": (0, 1), "tram": (1, 1), "metro": (0, 0), "rail": (1, 0)}
    place = {"bus - tram": (0.5, (0, 0)), "metro - rail": (0.5, (0, 0)), "bus - metro": (0.5, (0, 0)),
             "tram - rail": (0.5, (0, 0)), "bus - rail": (0.3, (0, 0)), "tram - metro": (0.3, (0, 0))}
    for p, (rr, rh, st) in co.items():
        x, y = p.split(" - ")
        t, off = place[p]
        edge(a1, P[x], P[y], rr, rh, st, t, off)
    for p, (src, dst, bend) in {"metro - rail": ("metro", "rail", 0.45), "bus - tram": ("bus", "tram", -0.45)}.items():
        rr, rh, st = lead[p]
        sa, da = P[src], P[dst]
        a1.add_patch(FancyArrowPatch((sa[0] + 0.15, sa[1] + (-0.09 if src == "metro" else 0.09)),
                                     (da[0] - 0.15, da[1] + (-0.09 if src == "metro" else 0.09)),
                                     connectionstyle=f"arc3,rad={bend}", arrowstyle="-|>,head_length=7,head_width=4",
                                     color=ARROW, lw=2, ls="-" if st else (0, (3, 2)), zorder=2))
        ya = da[1] + (-0.40 if src == "metro" else 0.40)
        a1.text(0.5, ya, f"{fmt(rr, 3)} / {fmt(rh, 3)}", ha="center", va="center", fontsize=9, color=TEXT,
                bbox=dict(boxstyle="round,pad=0.25", fc="white", ec="none"), zorder=5)
    for m, xy in P.items():
        node(a1, xy, NAME[m], NODE)
    a1.set_xlim(-0.35, 1.35)
    a1.set_ylim(-0.55, 1.55)
    a1.set_title("а) Заједничко кретање кашњења и смер", fontsize=11.5, color=TEXT, loc="left")

    # b) congestion -> delay by mode
    C = (0.5, 0.5)
    Q = {"bus": (0.5, 1.45), "tram": (1.55, 0.5), "metro": (0.5, -0.45), "rail": (-0.55, 0.5)}
    for m, (rr, rh, st) in cong.items():
        edge(a2, C, Q[m], rr, rh, st, 0.55)
    a2.add_patch(plt.Rectangle((C[0] - 0.27, C[1] - 0.13), 0.54, 0.26, color=CONTEXT, zorder=3))
    a2.text(*C, "Загушење\nна путу", ha="center", va="center", color="white", fontsize=10, fontweight="bold", zorder=4)
    for m, xy in Q.items():
        node(a2, xy, NAME[m], NODE)
    a2.set_xlim(-0.8, 1.8)
    a2.set_ylim(-0.7, 1.7)
    a2.set_title("б) Загушење на путу и кашњење", fontsize=11.5, color=TEXT, loc="left")

    fig.text(0.02, 0.035,
             "Бројеви: сирово / без дневног ритма (r; за смер разлика корелација при помацима 15–60 min). "
             "Дебљина линије: сирова повезаност.\n"
             "Пуна линија: веза остаје и када се уклони дневни ритам; испрекидана: нестаје. "
             "Наранџаста стрелица: кашњење једног облика претходи кашњењу другог.",
             fontsize=8.8, color=TEXT2, va="bottom")
    fig.subplots_adjust(left=0.01, right=0.99, top=0.93, bottom=0.12, wspace=0.05)
    for ext in ("png", "svg", "pdf"):
        fig.savefig(out / f"mode_graph.{ext}", dpi=300)
    print("wrote", out / "mode_graph.png")


if __name__ == "__main__":
    main()
