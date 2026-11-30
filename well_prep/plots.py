"""Multi-well correlation plots on the common TVD MSL grid, with harmonised tops and pressure calibration."""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

COLORS = plt.cm.tab10.colors
CALIB_STYLE = {"RFT": ("o", "k", "RFT"), "LOT": ("v", "r", "LOT"), "FIT": ("v", "orange", "FIT"),
               "MUD_WEIGHT": ("_", "tab:blue", "Mud weight"), "OP_PORE_PRESSURE": ("", "tab:green", "Operator PP"),
               "OP_FRAC_GRADIENT": ("", "tab:red", "Operator FG")}


def correlation(grids, harm, calib, out_png, flatten_on=None, title=""):
    """One panel per property, one colour per well. `flatten_on`: harmonised unit used as depth datum
    (depth axis = TVD relative to that top, per well); None = absolute TVD MSL."""
    wells = list(grids)
    datum = {}
    for w in wells:
        if flatten_on is None:
            datum[w] = 0.0
        else:
            r = harm[(harm.well == w) & (harm.unit == flatten_on)]
            if r.empty:
                continue
            datum[w] = float(r.tvd_msl.iloc[0])
    fig, ax = plt.subplots(1, 6, figsize=(20, 14), sharey=True,
                           gridspec_kw={"width_ratios": [1, 1, 1, 1, 1.2, 1.1]})
    spec = [("GR_N", "GR normalised (gAPI)", None, (0, 150)), ("DT_C", "DT sonic (us/ft)", None, (40, 200)),
            ("RES_DEEP_C", "Deep resistivity (ohm.m)", "log", (0.2, 50)), ("RHOB_C", "RHOB (g/cm3)", None, (1.6, 2.9))]
    for i, (k, lab, scale, xl) in enumerate(spec):
        for j, w in enumerate(wells):
            if w not in datum:
                continue
            g = grids[w]
            ax[i].plot(g[k], g.tvd_msl - datum[w], color=COLORS[j % 10], lw=.7, label=w if i == 0 else None)
            sh = g[g.shale]
            ax[i].plot(sh[k], sh.tvd_msl - datum[w], ".", color=COLORS[j % 10], ms=1.5, alpha=.5)
        ax[i].set(title=lab, xlim=xl)
        if scale:
            ax[i].set_xscale(scale)
        ax[i].grid(alpha=.3)
    ax[0].legend(fontsize=8, loc="lower right", title="well (dots = shale)")

    for j, w in enumerate(wells):
        if w not in datum:
            continue
        c = calib[calib.well == w] if calib is not None and len(calib) else None
        if c is None:
            continue
        for kind, (mk, col, lab) in CALIB_STYLE.items():
            s = c[c.kind == kind]
            if s.empty:
                continue
            y = s.tvd_msl - datum[w]
            x = s.gradient_sg_tvdrkb if kind == "RFT" else s.value
            if mk:
                ax[4].scatter(x, y, marker=mk, c=col, s=14, alpha=.8, label=lab if j == 0 else None)
            else:
                ax[4].plot(x, y, color=col, lw=.8, alpha=.6, label=lab if j == 0 else None)
    ax[4].set(title="Pressure calibration (sg EMW)", xlim=(0.9, 2.6))
    ax[4].legend(fontsize=7, loc="lower left")
    ax[4].grid(alpha=.3)

    ref = harm[harm.well == (wells[0] if flatten_on is None else next(w for w in wells if w in datum))]
    ax[5].set(title="Harmonised tops\n(median depth)", xticks=[], xlim=(0, 1))
    med = harm.groupby("unit").tvd_msl.median()
    if flatten_on is not None:
        base = harm[harm.unit == flatten_on].tvd_msl.median()
        med = med - base
    for u, d in med.sort_values().items():
        grp = u.endswith(" GP")
        for a in ax[:5]:
            a.axhline(d, c="k" if grp else "gray", lw=.9 if grp else .3, ls="-" if grp else ":")
        ax[5].axhline(d, c="k" if grp else "gray", lw=.9 if grp else .3)
        ax[5].text(.02 if not grp else .98, d, f"{u} {d:.0f}", fontsize=6, va="bottom", ha="left" if not grp else "right",
                   weight="bold" if grp else None)
    ymin = min((grids[w].tvd_msl - datum[w]).min() for w in datum)
    ymax = max((grids[w].tvd_msl - datum[w]).max() for w in datum)
    ax[0].set_ylim(ymax + 20, ymin - 20)
    ax[0].set_ylabel("TVD MSL (m)" if flatten_on is None else f"TVD relative to top {flatten_on} (m)")
    fig.suptitle(title)
    fig.tight_layout()
    fig.savefig(out_png, dpi=130)
    plt.close(fig)
