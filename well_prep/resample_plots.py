"""Plots for the zone-matched (resampled) composite logs."""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

COLORS = plt.cm.tab10.colors
CURVES = [("GR_N", "GR normalised (gAPI)", None, (0, 150)), ("DT_C", "DT sonic (us/ft)", None, (40, 200)),
          ("RES_DEEP_C", "Deep resistivity (ohm.m)", "log", (0.2, 50)), ("RHOB_C", "RHOB (g/cm3)", None, (1.6, 2.9))]


def _panel(ax, grids, spec, colors, ylim):
    k, lab, scale, xl = spec
    for w, g in grids.items():
        ax.plot(g[k], g.tvd_msl, color=colors[w], lw=.7, label=w)
    ax.set(title=lab, xlim=xl, ylim=ylim)
    if scale:
        ax.set_xscale(scale)
    ax.grid(alpha=.3)


def _marks(axes, tgt_top, tgt_base, src_marks=None):
    for ax in axes:
        for y in (tgt_top, tgt_base):
            ax.axhline(y, color="k", lw=1.2, ls="--")
        for y in src_marks or []:
            ax.axhline(y, color="0.6", lw=.6, ls=":")


def before_after(grids_in, grids_out, shifts, target, unit, out_png):
    wells = list(grids_out)
    colors = {w: COLORS[i % 10] for i, w in enumerate(grids_in)}
    tgt_top, tgt_base = shifts.target_top.iloc[0], shifts.target_base.iloc[0]
    ymax = grids_in[target].tvd_msl.max() + 50
    fig, ax = plt.subplots(2, 4, figsize=(20, 22), sharey=True)
    ax[:, 0][0].invert_yaxis()
    for i, spec in enumerate(CURVES):
        _panel(ax[0, i], {w: grids_in[w] for w in wells}, spec, colors, (ymax, 80))
        _panel(ax[1, i], grids_out, spec, colors, (ymax, 80))
    src_marks = [v for r in shifts.itertuples() if r.status == "resampled" for v in (r.src_top, r.src_base)]
    _marks(ax[0], tgt_top, tgt_base, src_marks)
    _marks(ax[1], tgt_top, tgt_base)
    ax[0, 0].legend(fontsize=8, loc="lower right", title="well")
    ax[0, 0].set_ylabel("ORIGINAL - TVD MSL (m)")
    ax[1, 0].set_ylabel("RESAMPLED to target frame - TVD MSL (m)")
    fig.suptitle(f"{unit} matched to {target}: top {tgt_top:.0f} m / base {tgt_base:.0f} m TVD MSL "
                 "(black dashed = target top/base; grey dotted = original tops in the offset wells)", y=.995)
    fig.tight_layout()
    fig.savefig(out_png, dpi=110)
    plt.close(fig)


def zone_detail(grids_out, shifts, target, unit, out_png):
    colors = {w: COLORS[i % 10] for i, w in enumerate(grids_out)}
    tgt_top, tgt_base = shifts.target_top.iloc[0], shifts.target_base.iloc[0]
    fig, ax = plt.subplots(1, 4, figsize=(18, 12), sharey=True)
    for i, spec in enumerate(CURVES):
        _panel(ax[i], grids_out, spec, colors, (tgt_base + 100, tgt_top - 100))
    _marks(ax, tgt_top, tgt_base)
    ax[0].legend(fontsize=8, loc="lower right", title="well")
    ax[0].set_ylabel("TVD MSL (m), target frame")
    fig.suptitle(f"{unit}: resampled composite logs, interval +/-100 m ({target} thickness {tgt_base - tgt_top:.0f} m)")
    fig.tight_layout()
    fig.savefig(out_png, dpi=110)
    plt.close(fig)
