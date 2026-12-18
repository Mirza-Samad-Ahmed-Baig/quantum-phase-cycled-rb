"""Figures for revision R1. Writes only into the directory given; figures/ is untouched.

hardware():   archived estimates plus realized-design values, from the archived
              results and data/review_response_analysis.json.
simulation(): Fig. 1 redrawn from the stored data/phase_cycle_validation.json with
              corrected axis units and class labels that match Table 2. No
              simulation is rerun and no plotted value changes.
"""
from __future__ import annotations
import json
from pathlib import Path
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]


def hardware(out_dir):
    review = json.loads((ROOT / "data/review_response_analysis.json").read_text(encoding="utf-8"))
    runs = [json.loads(p.read_text(encoding="utf-8"))
            for p in sorted((ROOT / "data").glob("phase_cycle_*_results.json"))]
    plt.rcParams.update({"font.size": 8, "axes.spines.top": False, "axes.spines.right": False})
    fig, ax = plt.subplots(figsize=(3.4, 2.8))
    offsets = np.linspace(-.12, .12, len(runs)) if len(runs) > 1 else [0.]
    for j, (r, acq, offset) in enumerate(zip(runs, review["acquisitions"], offsets, strict=True)):
        assert r["job_id"] == acq["job_id"]
        for i, row in enumerate(r["arms"]):
            val = row["connected"]
            lo, hi = row["ci"]
            ax.errorbar(i + offset, val, yerr=[[val - lo], [hi - val]],
                        fmt=("o", "s", "^")[j % 3], capsize=3, color=f"C{j}",
                        label=f"Acquisition {j + 1}" if i == 0 else None)
            ax.plot(i + offset + .09, acq["arms"][row["arm"]]["noiseless_value_for_realized_design"],
                    "D", ms=4, mfc="white", mec=f"C{j}", mew=1)
    ax.plot([], [], "D", ms=4, mfc="white", mec="0.35", mew=1, label="Realized design")
    for i, row in enumerate(runs[0]["arms"]):
        ax.plot(i, row["ideal_ensemble_truth"], "x", color="black", ms=7,
                label="Ideal population" if i == 0 else None)
    ax.axhline(0, color="gray", lw=.7)
    ax.set(xticks=np.arange(4), xticklabels=["shared\nsign", "reset", "fixed", "none"],
           ylabel="connected contrast")
    ax.legend(frameon=False, fontsize=7, loc="upper right")
    fig.tight_layout()
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    for ext in ("png", "pdf"):
        fig.savefig(out / f"fig_phase_cycle_hardware.{ext}", dpi=240)
    plt.close(fig)
    print("Wrote", out / "fig_phase_cycle_hardware.pdf")


def simulation(out_dir):
    sys.path.insert(0, str(ROOT))
    from sim.phase_cycle import rtn_biased_z, rtn_connected_closed
    from matplotlib.ticker import NullFormatter
    rows = json.loads((ROOT / "data/phase_cycle_validation.json").read_text(encoding="utf-8"))["calibration"]
    names = {"rtn": "RTN", "reset": "reset", "static": "fixed", "white": "Gaussian"}
    plt.rcParams.update({"font.size": 8, "axes.titlesize": 8, "axes.labelsize": 8,
                         "xtick.labelsize": 7, "ytick.labelsize": 7, "legend.fontsize": 6,
                         "axes.spines.top": True, "axes.spines.right": True})
    fig, ax = plt.subplots(1, 3, figsize=(7.1, 2.5))
    ds = np.geomspace(.02, .8, 60)
    for reset, style, label in ((False, "-", "continuous RTN"), (True, "--", "independent slot resets")):
        ys = [(1 - rtn_biased_z([1], 1.6, 2., d, .1, reset=reset)[0]) / 2 for d in ds]
        ax[0].loglog(ds, ys, style, label=label)
    ax[0].set(xlabel=r"idle duration ($\mu$s)", ylabel="unbiased idle EPC", title="(a) Identical gap scans",
              xticks=[.02, .05, .1, .2, .5], xticklabels=["0.02", "0.05", "0.1", "0.2", "0.5"])
    ax[0].xaxis.set_minor_formatter(NullFormatter())
    ax[0].legend(fontsize=6)
    hs = np.linspace(0, 8, 120)
    ax[1].plot(hs, [rtn_connected_closed(1.6, 2., .5, h) for h in hs], label="continuous RTN")
    ax[1].axhline(0, color="tab:orange", ls="--", label="reset / fixed detuning")
    ax[1].set(xlabel=r"uncoupled separation $h$ ($\mu$s)", ylabel="connected contrast", title="(b) Exact response")
    ax[1].legend(fontsize=6)
    for i, r in enumerate(rows):
        q = np.quantile(r["estimates"], [.025, .5, .975])
        ax[2].errorbar(i, q[1], yerr=[[q[1] - q[0]], [q[2] - q[1]]], fmt="o", capsize=3)
        ax[2].plot(i, r["truth"], "kx", ms=7)
    ax[2].set(xticks=range(4), xticklabels=[names[r["control"]] for r in rows],
              ylabel="connected contrast", title="(c) Simulated estimates")
    ax[2].axhline(0, color="gray", lw=.7)
    fig.tight_layout()
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    fig.savefig(out / "fig_phase_cycle.pdf", dpi=220)
    plt.close(fig)
    print("Wrote", out / "fig_phase_cycle.pdf")


if __name__ == "__main__":
    hardware(sys.argv[1])
    simulation(sys.argv[1])
