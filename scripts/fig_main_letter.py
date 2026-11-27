"""
Single-column version of the predicted-vs-observed lithium figure for the Letter
(panel (a) of spallation_vs_observed.png). Reads output/spallation/paper_numbers.json,
written by scripts/paper_figures.py.

    PYTHONPATH=. .venv/bin/python scripts/fig_main_letter.py
"""
import json

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

from src.paperstyle import column_figsize, PALETTE
from scripts.paper_figures import style, SYS_MARK, FIGDIR
from scripts.bh_spallation_systems import SYSTEMS, log_chi

R0S = ("5.0", "10.0", "20.0")
C_Q, C_OB = PALETTE["blue"], PALETTE["green"]
NAMES = ("A0620-00", "XTE J1118+480", "V404 Cyg")
LABEL = {"A0620-00": "A0620$-$00", "XTE J1118+480": "XTE J1118+480", "V404 Cyg": "V404 Cyg"}


def main():
    style()
    nums = json.load(open("output/spallation/paper_numbers.json"))
    fig, ax = plt.subplots(figsize=column_figsize(0.84))
    fig.subplots_adjust(bottom=0.30, top=0.98, left=0.14, right=0.97)
    lim = (log_chi(1.0), log_chi(3.4))
    xx = np.linspace(*lim, 10)
    ax.fill_between(xx, xx - 0.5, xx + 0.5, color="0.9", lw=0, zorder=0)
    ax.plot(xx, xx, color="0.4", lw=0.8, ls="--", zorder=1)
    for name in NAMES:
        s = SYSTEMS[name]
        x0 = log_chi(s["ALi"])
        for dx, case, col in ((-0.045, "quiescent", C_Q), (0.045, "outbursts", C_OB)):
            c = nums[name]["cases"][case]
            full = [log_chi(v) for r0 in R0S for v in c[r0]["ALi"]]
            ax.plot([x0 + dx] * 2, [min(full), max(full)], color=col, lw=0.8, zorder=2)
            ax.plot([x0 + dx] * 2, [log_chi(v) for v in c["10.0"]["ALi"]], color=col, lw=4.0, solid_capstyle="butt", zorder=3)
        kw = dict(fmt=SYS_MARK[name], ms=4.5, mfc="white", mec="black", mew=0.9, ecolor="black",
                  elinewidth=0.8, capsize=2, zorder=4)
        if s.get("ALi_upper"):
            ax.errorbar(x0, x0, xerr=0.3, xuplims=True, color="black", **kw)
        else:
            ax.errorbar(x0, x0, xerr=s["ALi_err"], **kw)
    ax.set_xlim(*lim); ax.set_ylim(log_chi(-1.6), log_chi(5.2))
    ax.set_xlabel(r"observed $\log\chi_{\rm Li}$")
    ax.set_ylabel(r"SERPENS predicted $\log\chi_{\rm Li}$")
    h = [Line2D([], [], color=C_Q, lw=4), Line2D([], [], color=C_OB, lw=4),
         Line2D([], [], color="0.3", lw=0.8), Patch(color="0.9")]
    l = ["quiescent hot flow", "+ outburst hard states", "range over $r_0=5$\u2013$20\\,r_s$",
         r"one-to-one $\pm0.5$ dex"]
    for name in NAMES:
        h.append(Line2D([], [], marker=SYS_MARK[name], ms=4.5, mfc="white", mec="black", ls="none"))
        l.append(LABEL[name] + (" (upper limit)" if SYSTEMS[name].get("ALi_upper") else ""))
    fig.legend(h, l, loc="lower center", ncol=2, frameon=False, bbox_to_anchor=(0.55, 0.0),
               columnspacing=1.2, handletextpad=0.6)
    fig.savefig(f"{FIGDIR}/spallation_vs_observed_letter.png", dpi=300)
    plt.close(fig)


if __name__ == "__main__":
    main()
