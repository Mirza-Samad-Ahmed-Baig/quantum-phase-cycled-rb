"""Post hoc reanalysis of the archived phase-cycle acquisitions for the referee response.

No new hardware data are used. Every number is recomputed from the saved designs,
execution metadata and raw counts in data/. The analysis is exploratory: it was
specified after the referee reports and is labelled as such in the manuscript.

Outputs data/review_response_analysis.json with, for each acquisition:
  * the archived estimate reproduced from raw counts;
  * the estimate without readout-gain correction;
  * the noiseless value of the estimator for the realized finite design
    (the actual 128 Clifford pairs and programmed signs), which differs from
    the population value 4/9 sin^2(theta) because the twirl is only sampled;
  * the fitted contrast retention of the measured survivals relative to the
    noiseless circuit predictions, overall, by execution-order half and
    separately for two-slot and one-slot circuits;
  * a trend test of survival residuals against execution order, and the
    estimates recomputed after removing that fitted linear trend;
the spread of the noiseless estimator over independently drawn designs of the
same size; and, across acquisitions, an exact test of the calibration error counts, the
difference between acquisitions and an equal-weight combined estimate.
"""
from __future__ import annotations
import json
from math import comb
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from sim.phase_cycle import SETTINGS, explicit_survival
from estimator.phase_cycle import block_components, connected_estimate

ARMS = ("correlated", "reset", "static", "none")
SIGNS = ((1, 1), (1, -1), (-1, 1), (-1, -1))
N_BOOT = 4000


def ideal_survival(design, arm_index, block, setting_index):
    seq = np.asarray(design["sequences"])
    phases = np.asarray(design["phases"])
    beta = design["beta"]
    if setting_index < 4:
        idx = seq[block]
        theta = phases[arm_index, block] + beta * np.array(SIGNS[setting_index])
    else:
        slot = (setting_index - 4) // 2
        idx = seq[block, slot:slot + 1]
        theta = phases[arm_index, block, slot:slot + 1] + (1 if setting_index % 2 == 0 else -1) * beta
    return float(explicit_survival(idx[None, :], theta[None, :])[0])


def load(stamp):
    pending = json.loads(Path(f"data/phase_cycle_{stamp}_pending.json").read_text(encoding="utf-8"))
    raw = json.loads(Path(f"data/phase_cycle_{stamp}_counts.json").read_text(encoding="utf-8"))
    archived = json.loads(Path(f"data/phase_cycle_{stamp}_results.json").read_text(encoding="utf-8"))
    d = pending["design"]
    shape = (len(ARMS), d["blocks"], len(SETTINGS))
    observed = np.full(shape, np.nan)
    ideal = np.full(shape, np.nan)
    position = np.full(shape, np.nan)
    cal = []  # (execution position, prepared state, count of zeros, shots)
    total = len(raw["counts"])
    for k, (counts, meta) in enumerate(zip(raw["counts"], pending["execution_meta"], strict=True)):
        shots = sum(counts.values())
        zero = counts.get("0", 0)
        if "calibration_state" in meta:
            cal.append((k / (total - 1), meta["calibration_state"], zero, shots))
            continue
        key = (ARMS.index(meta["arm"]), meta["block"], SETTINGS.index(meta["setting"]))
        observed[key] = zero / shots
        ideal[key] = ideal_survival(d, *key)
        position[key] = k / (total - 1)
    assert np.isfinite(observed).all() and np.isfinite(ideal).all()
    cal = np.asarray(cal, float)
    success = np.array([cal[cal[:, 1] == s, 2].sum() for s in (0, 1)])
    shots = np.array([cal[cal[:, 1] == s, 3].sum() for s in (0, 1)])
    return dict(design=d, observed=observed, ideal=ideal, position=position, cal=cal,
                cal_success=success, cal_shots=shots, archived=archived, metrics=raw["metrics"])


def estimates(survivals, gain):
    return np.array([connected_estimate(block_components(x) / gain) for x in survivals])


def bootstrap(run, seed):
    rng = np.random.default_rng(seed)
    comps = np.array([block_components(x) for x in run["observed"]])
    n = comps.shape[1]
    cp = run["cal_success"] / run["cal_shots"]
    out = np.empty((N_BOOT, len(ARMS)))
    for b in range(N_BOOT):
        idx = rng.integers(0, n, n)
        cb = rng.binomial(run["cal_shots"].astype(int), cp) / run["cal_shots"]
        out[b] = [connected_estimate(c[idx] / (cb[0] - cb[1])) for c in comps]
    return out


def retention(run, mask=None):
    """Least-squares slope of (observed-1/2) on (ideal-1/2), all experiment circuits.

    For an affine readout P_obs = a P + b and no other error the slope equals a.
    Additional contrast loss from gates or dephasing lowers it.
    """
    x = run["ideal"] - .5
    y = run["observed"] - .5
    if mask is not None:
        x, y = x[mask], y[mask]
    x, y = x.ravel(), y.ravel()
    xc = x - x.mean()
    slope = float(np.dot(xc, y - y.mean()) / np.dot(xc, xc))
    resid = (y - y.mean()) - slope * xc
    se = float(np.sqrt(np.dot(resid, resid) / (len(x) - 2) / np.dot(xc, xc)))
    return slope, se


def trend(run, gain, offset, seed):
    """Slope of readout-adjusted survival residuals versus normalized execution order."""
    resid = (run["observed"] - (gain * run["ideal"] + offset)).ravel()
    t = run["position"].ravel()
    tc = t - t.mean()
    slope = float(np.dot(tc, resid) / np.dot(tc, tc))
    rng = np.random.default_rng(seed)
    perm = np.array([np.dot(tc, rng.permutation(resid)) / np.dot(tc, tc) for _ in range(4000)])
    return slope, float((np.sum(np.abs(perm) >= abs(slope)) + 1) / (len(perm) + 1))


def detrended_estimates(run, gain, slope):
    """Estimates after subtracting the fitted linear execution-order trend."""
    adjusted = run["observed"] - slope * (run["position"] - run["position"].mean())
    out = []
    for p in adjusted:
        c = np.column_stack(((p[:, 0] - p[:, 1] - p[:, 2] + p[:, 3]) / 2,
                             p[:, 4] - p[:, 5], p[:, 6] - p[:, 7]))
        out.append(connected_estimate(c / gain))
    return np.array(out)


def design_spread(design, n_designs=4000, seed=20261217):
    """Noiseless estimator over fresh designs drawn as in phase_cycle_hardware.prepare."""
    n, theta, beta = design["blocks"], design["angle"], design["beta"]
    rng = np.random.default_rng(seed)
    values = np.empty((n_designs, len(ARMS)))
    for k in range(n_designs):
        seq = rng.integers(0, 24, (n, 2))
        signs = rng.choice([-1, 1], (n, 2))
        arms = (np.repeat(signs[:, :1], 2, axis=1) * theta, signs * theta,
                np.full((n, 2), theta), np.zeros((n, 2)))
        for a, ph in enumerate(arms):
            p = np.empty((n, len(SETTINGS)))
            for si in range(4):
                p[:, si] = explicit_survival(seq, ph + beta * np.array(SIGNS[si]))
            for si in range(4, 8):
                slot = (si - 4) // 2
                p[:, si] = explicit_survival(seq[:, slot:slot + 1],
                                             ph[:, slot:slot + 1] + (1 if si % 2 == 0 else -1) * beta)
            values[k, a] = connected_estimate(block_components(p))
    return values


def fisher_two_sided(a, b, c, d):
    """Exact two-sided Fisher test for the 2x2 table [[a,b],[c,d]]."""
    n1, n2, k = a + b, c + d, a + c
    denom = comb(n1 + n2, k)
    prob = lambda x: comb(n1, x) * comb(n2, k - x) / denom
    p_obs = prob(a)
    lo, hi = max(0, k - n2), min(k, n1)
    return float(sum(prob(x) for x in range(lo, hi + 1) if prob(x) <= p_obs * (1 + 1e-9)))


def main():
    stamps = sorted(p.name.split("_")[2] for p in Path("data").glob("phase_cycle_*_results.json"))
    runs = [load(s) for s in stamps]
    out = dict(kind="post_hoc_referee_response_reanalysis",
               note="Exploratory; specified after peer review. No new hardware data.",
               bootstrap=N_BOOT, acquisitions=[])
    boots = []
    for i, (stamp, run) in enumerate(zip(stamps, runs), 1):
        cp = run["cal_success"] / run["cal_shots"]
        gain, offset = float(cp[0] - cp[1]), float(cp[1])
        point = estimates(run["observed"], gain)
        for row, value in zip(run["archived"]["arms"], point, strict=True):
            assert abs(row["connected"] - value) < 1e-12, "archived estimate not reproduced"
        raw_point = estimates(run["observed"], 1.0)
        design_value = estimates(run["ideal"], 1.0)
        comps_obs = np.array([block_components(x) for x in run["observed"]]).mean(1) / gain
        comps_ideal = np.array([block_components(x) for x in run["ideal"]]).mean(1)
        order = run["position"]
        early = order < np.median(order)
        slope_all = retention(run)
        slope_early, slope_late = retention(run, early), retention(run, ~early)
        joint = np.zeros(order.shape, bool)
        joint[:, :, :4] = True
        slope_joint, slope_marginal = retention(run, joint), retention(run, ~joint)
        tr = trend(run, gain, offset, 5150 + i)
        detrended = detrended_estimates(run, gain, tr[0])
        b = bootstrap(run, 990000 + i)
        boots.append(b)
        errors = int(run["cal_shots"][0] - run["cal_success"][0] + run["cal_success"][1])
        cal = run["cal"]
        cal_err = np.where(cal[:, 1] == 0, cal[:, 3] - cal[:, 2], cal[:, 2])
        cal_early = cal[:, 0] < np.median(cal[:, 0])
        t = run["metrics"]["timestamps"]
        out["acquisitions"].append(dict(
            index=i, stamp=stamp, job_id=run["archived"]["job_id"], seed=run["design"]["seed"],
            running_utc=t["running"], finished_utc=t["finished"],
            circuits_execution_seconds=run["metrics"]["circuits_execution_time_ns"] / 1e9,
            calibration=dict(zero_given_zero=int(run["cal_success"][0]),
                             zero_given_one=int(run["cal_success"][1]),
                             shots_per_state=int(run["cal_shots"][0]),
                             erroneous_shots=errors, total_shots=int(run["cal_shots"].sum()),
                             gain=gain, offset=offset,
                             errors_first_half=int(cal_err[cal_early].sum()),
                             errors_second_half=int(cal_err[~cal_early].sum())),
            arms={arm: dict(estimate=float(point[a]),
                            estimate_without_gain_correction=float(raw_point[a]),
                            noiseless_value_for_realized_design=float(design_value[a]),
                            estimate_after_removing_linear_trend=float(detrended[a]),
                            bootstrap_ci=np.quantile(b[:, a], [.025, .975]).tolist(),
                            bootstrap_stderr=float(b[:, a].std(ddof=1)),
                            mean_components_observed=dict(zip("JUV", map(float, comps_obs[a]))),
                            mean_components_noiseless=dict(zip("JUV", map(float, comps_ideal[a]))))
                  for a, arm in enumerate(ARMS)},
            primary=dict(estimate=float(point[0] - point[1]),
                         estimate_without_gain_correction=float(raw_point[0] - raw_point[1]),
                         noiseless_value_for_realized_design=float(design_value[0] - design_value[1])),
            contrast_retention=dict(all=slope_all[0], all_se=slope_all[1],
                                    first_half=slope_early[0], first_half_se=slope_early[1],
                                    second_half=slope_late[0], second_half_se=slope_late[1],
                                    two_slot_circuits=slope_joint[0], two_slot_circuits_se=slope_joint[1],
                                    one_slot_circuits=slope_marginal[0], one_slot_circuits_se=slope_marginal[1],
                                    all_divided_by_readout_gain=slope_all[0] / gain,
                                    two_slot_divided_by_readout_gain=slope_joint[0] / gain,
                                    one_slot_divided_by_readout_gain=slope_marginal[0] / gain),
            residual_trend=dict(slope_per_full_job=tr[0], permutation_p=tr[1])))
    spread = design_spread(runs[0]["design"])
    out["noiseless_design_spread"] = dict(
        designs=len(spread), blocks=runs[0]["design"]["blocks"],
        population_value_shared_sign=runs[0]["design"]["primary_truth"],
        arms={arm: dict(mean=float(spread[:, a].mean()), sd=float(spread[:, a].std(ddof=1)),
                        central_95=np.quantile(spread[:, a], [.025, .975]).tolist())
              for a, arm in enumerate(ARMS)},
        shared_sign_fraction_at_or_below_realized=[
            float((spread[:, 0] <= x["arms"]["correlated"]["noiseless_value_for_realized_design"]).mean())
            for x in out["acquisitions"]])
    if len(runs) == 2:
        a1, a2 = (x["calibration"] for x in out["acquisitions"])
        p = fisher_two_sided(a1["erroneous_shots"], a1["total_shots"] - a1["erroneous_shots"],
                             a2["erroneous_shots"], a2["total_shots"] - a2["erroneous_shots"])
        diff = boots[0] - boots[1]
        mean = (boots[0] + boots[1]) / 2
        point = [np.array([out["acquisitions"][k]["arms"][arm]["estimate"] for arm in ARMS]) for k in (0, 1)]
        prim_d = (boots[0][:, 0] - boots[0][:, 1]) - (boots[1][:, 0] - boots[1][:, 1])
        prim_m = ((boots[0][:, 0] - boots[0][:, 1]) + (boots[1][:, 0] - boots[1][:, 1])) / 2
        out["between_acquisitions"] = dict(
            calibration_error_fisher_two_sided_p=p,
            minutes_between_starts=None,
            arms={arm: dict(difference=float(point[0][a] - point[1][a]),
                            difference_ci=np.quantile(diff[:, a], [.025, .975]).tolist(),
                            difference_stderr=float(diff[:, a].std(ddof=1)),
                            combined=float((point[0][a] + point[1][a]) / 2),
                            combined_ci=np.quantile(mean[:, a], [.025, .975]).tolist())
                  for a, arm in enumerate(ARMS)},
            primary=dict(difference=float((point[0][0] - point[0][1]) - (point[1][0] - point[1][1])),
                         difference_ci=np.quantile(prim_d, [.025, .975]).tolist(),
                         combined=float(((point[0][0] - point[0][1]) + (point[1][0] - point[1][1])) / 2),
                         combined_ci=np.quantile(prim_m, [.025, .975]).tolist()),
            nominal_intervals_reported=8,
            chance_at_least_one_of_eight_misses_at_95=float(1 - .95 ** 8))
        from datetime import datetime
        f = lambda s: datetime.fromisoformat(s.replace("Z", "+00:00"))
        out["between_acquisitions"]["minutes_between_starts"] = (
            f(out["acquisitions"][1]["running_utc"]) - f(out["acquisitions"][0]["running_utc"])).total_seconds() / 60
    Path("data/review_response_analysis.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
