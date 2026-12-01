"""
Fit measured temperature-dependent PL spectra with the MLJ model.

Free parameters (shared by all temperatures), see PARAMS:
    E_S1            excited-state energy (eV); with disorder: centre of the Gaussian site-energy distribution
    lambda_inner    inner (high-frequency) reorganisation energy (eV)
    lambda_outer    outer (low-frequency) reorganisation energy (eV)
    disorder_sigma  static energetic disorder, std of the site energies (eV)
Anything in FIXED is held constant. To switch disorder off, move it to FIXED as disorder_sigma=0.0.
Each temperature gets its own amplitude (solved analytically), because the measured
intensities are in arbitrary units.

Data file (csv): first row  = [ignored, E_1, E_2, ...]           photon energies in eV
                 next rows  = [T, I(E_1), I(E_2), ...]           one row per temperature in K
"""

import csv
import itertools

import matplotlib.pyplot as plt
import MLJ as mlj
import numpy as np
from scipy.optimize import least_squares

DATA_FILE = "examples/experimental_data/Y5_PL_example_data.csv"
E_WINDOW = (
    1.02,
    1.52,
)  # eV; outside this the data are linear extrapolations, not measured

# name: (start, lower bound, upper bound, unit)
PARAMS = {
    "E_S1": (1.45, 1.20, 1.90, "eV"),
    "lambda_inner": (0.06, 0.005, 0.50, "eV"),
    "lambda_outer": (0.10, 0.005, 0.50, "eV"),
    "disorder_sigma": (0.03, 0.001, 0.20, "eV"),
}
FIXED = {
    "oscillator_strength": 2.5,
    # Disorder grid: MLJ cuts the Gaussian at min(cut_off * sigma, max_cut_off) by default (2.5 sigma, 0.5 eV).
    # Emission is Boltzmann-weighted over that grid, so with a tight cut-off the population piles up at the
    # truncation edge and the fit can exploit it (unphysical). Keep the grid wide.
    "disorder_integration_cut_off": 4.0,
    "disorder_max_cut_off": 1.0,
    "disorder_number_of_states": 41,
}
GRID_PARAMS = ("E_S1", "lambda_inner", "lambda_outer")  # scanned for the start point
GRID_POINTS = 7  # per scanned parameter
EXTRA_STARTS = {"disorder_sigma": (0.01, 0.03, 0.06)}  # extra starts (local minima in sigma)

STATE_KEYS = {
    "disorder_sigma",
    "vib_spacing",
    "disorder_number_of_states",
    "disorder_integration_cut_off",
    "disorder_max_cut_off",
}  # these go to mlj.State, everything else to mlj.Transition


# ── data ───────────────────────────────────────────────────────────────
def load_data(path=DATA_FILE, window=E_WINDOW):
    """Returns energies (n_E,), temperatures (n_T,), intensities (n_E, n_T) inside the window."""
    d = np.loadtxt(path, delimiter=",")
    E, T, intensity = d[0, 1:], d[1:, 0], d[1:, 1:].T
    keep = (E >= window[0] - 1e-9) & (E <= window[1] + 1e-9)
    return E[keep], T, intensity[keep]


# ── model ──────────────────────────────────────────────────────────────
def model_pl(params, energies, temperatures):
    """MLJ photoluminescence, shape (n_E, n_T), unscaled. params: dict of the PARAMS names."""
    p = {**FIXED, **params}
    state_kw = {k: p.pop(k) for k in list(p) if k in STATE_KEYS}
    gs = mlj.State(name="S0", energy=0.0)
    s1 = mlj.State(name="S1", energy=p.pop("E_S1"), **state_kw)
    trans = mlj.Transition(s1, gs, **p)
    system = mlj.StateSystem(
        trans,
        photon_energies=np.asarray(energies, float),
        temperatures=np.asarray(temperatures, float),
    )
    return np.asarray(system.emission_photoluminescence, float)


def _scale(model, data):
    """Best amplitude per temperature (least squares): a_j = <m_j, y_j> / <m_j, m_j>."""
    mm = (model * model).sum(axis=0)
    return np.where(mm > 0, (model * data).sum(axis=0) / np.where(mm > 0, mm, 1), 0.0)


def _as_dict(x):
    return dict(zip(PARAMS, x))


def residuals(x, E, T, intensity, norm, penalty=10.0):
    """Scaled residuals; parameter sets where MLJ fails (e.g. singular rate matrix) get a large penalty."""
    try:
        m = model_pl(_as_dict(x), E, T)
        r = ((_scale(m, intensity) * m - intensity) / norm).ravel()
        if np.all(np.isfinite(r)):
            return r
    except (np.linalg.LinAlgError, ValueError, FloatingPointError, ZeroDivisionError):
        pass
    return np.full(intensity.size, penalty)


# ── fit ────────────────────────────────────────────────────────────────
def fit_pl(path=DATA_FILE, grid=True, verbose=True):
    """Least-squares fit of all PARAMS to all temperatures at once.
    grid=True: coarse grid scan first (the problem can have local minima)."""
    E, T, intensity = load_data(path)
    norm = intensity.max(axis=0)  # weight every temperature equally
    names = list(PARAMS)
    lo = np.array([PARAMS[n][1] for n in names])
    hi = np.array([PARAMS[n][2] for n in names])
    x0 = np.array([PARAMS[n][0] for n in names])

    if grid:
        gi = [names.index(n) for n in GRID_PARAMS if n in names]
        axes = [np.linspace(lo[i], hi[i], GRID_POINTS) for i in gi]
        best = (np.inf, x0)
        for vals in itertools.product(*axes):
            x = x0.copy()
            x[gi] = vals
            c = np.sum(residuals(x, E, T, intensity, norm) ** 2)
            if c < best[0]:
                best = (c, x)
        x0 = best[1]
        if verbose:
            print("grid start: " + ", ".join(f"{n} = {v:.3f}" for n, v in zip(names, x0)))

    starts = [x0]
    for n, values in EXTRA_STARTS.items():
        if n in names:
            for v in values:
                x = x0.copy()
                x[names.index(n)] = v
                starts.append(x)

    res = None
    for xs in starts:
        r = least_squares(
            residuals,
            np.clip(xs, lo, hi),
            args=(E, T, intensity, norm),
            bounds=(lo, hi),
            x_scale=np.full(len(names), 0.05),
            diff_step=1e-3,
        )
        if res is None or r.cost < res.cost:
            res = r

    # 1-sigma uncertainties and correlations from the Jacobian (approximate)
    dof = max(res.fun.size - res.x.size, 1)
    try:
        cov = np.linalg.inv(res.jac.T @ res.jac) * (2 * res.cost / dof)
        err = np.sqrt(np.diag(cov))
        corr = cov / np.outer(err, err)
    except np.linalg.LinAlgError:
        err, corr = np.full(len(names), np.nan), np.full((len(names),) * 2, np.nan)

    m = model_pl(_as_dict(res.x), E, T)
    model = _scale(m, intensity) * m
    rms_T = np.sqrt(np.mean(((model - intensity) / norm) ** 2, axis=0))
    at_bound = np.isclose(res.x, lo, atol=1e-4) | np.isclose(res.x, hi, atol=1e-4)

    out = {
        "names": names,
        "x": res.x,
        "err": err,
        "corr": corr,
        "at_bound": at_bound,
        "rms": np.sqrt(np.mean(res.fun**2)),
        "rms_T": rms_T,
        "success": res.success,
        "E": E,
        "T": T,
        "intensity": intensity,
        "model": model,
    }
    if verbose:
        print_summary(out)
    return out


# ── summary ────────────────────────────────────────────────────────────
def summary_rows(out):
    """Rows of the parameter table: (parameter, value, uncertainty, unit, status)."""
    rows = []
    for n, v, e, b in zip(out["names"], out["x"], out["err"], out["at_bound"]):
        rows.append((n, f"{v:.4f}", f"{e:.4f}", PARAMS[n][3], "free, AT BOUND" if b else "free"))
    for n, v in FIXED.items():
        rows.append((n, f"{v}", "-", "", "fixed"))
    p = {**FIXED, **dict(zip(out["names"], out["x"]))}
    if "E_S1" in p and "lambda_outer" in p:
        rows.append(
            (
                "E_S1 - lambda_outer",
                f"{p['E_S1'] - p['lambda_outer']:.4f}",
                "-",
                "eV",
                "derived",
            )
        )
    return rows


def print_summary(out, csv_path="examples/experimental_data/pl_fit_summary.csv"):
    rows = summary_rows(out)
    head = ("Parameter", "Value", "± 1σ", "Unit", "Status")
    w = [max(len(str(r[i])) for r in rows + [head]) for i in range(len(head))]
    line = "  ".join("-" * x for x in w)

    def fmt(r):
        return "  ".join(str(c).ljust(x) for c, x in zip(r, w))

    print("\nFit parameters")
    print(line)
    print(fmt(head))
    print(line)
    for r in rows:
        print(fmt(r))
    print(line)

    names = out["names"]
    print("\nCorrelation matrix")
    cw = max(len(n) for n in names) + 2
    print(" " * cw + "".join(f"{n:>{cw}s}" for n in names))
    for i, n in enumerate(names):
        print(f"{n:{cw}s}" + "".join(f"{out['corr'][i, j]:{cw}.2f}" for j in range(len(names))))

    print("\nFit quality (rms residual, fraction of each spectrum's maximum)")
    for t, r in zip(out["T"], out["rms_T"]):
        print(f"  {t:6.0f} K   {r:.3f}")
    print(f"  overall    {out['rms']:.3f}")

    if any(out["at_bound"]):
        print("\nWARNING: a parameter sits at its bound -> widen PARAMS bounds or fix it.")
    if np.nanmax(np.abs(out["corr"] - np.eye(len(names)))) > 0.9:
        print("WARNING: |correlation| > 0.9 -> these parameters are not independently determined.")

    with open(csv_path, "w", newline="") as f:
        wr = csv.writer(f)
        wr.writerow(head)
        wr.writerows(rows)
        wr.writerow([])
        wr.writerow(["Temperature (K)", "rms residual"])
        wr.writerows([[f"{t:g}", f"{r:.4f}"] for t, r in zip(out["T"], out["rms_T"])])
    print(f"\nsaved {csv_path}")


def plot_fit(out, path="examples/experimental_data/pl_fit.png"):
    E, T, intensity, M = out["E"], out["T"], out["intensity"], out["model"]
    p = _as_dict(out["x"])
    cmap = plt.get_cmap("coolwarm")
    fig, ax = plt.subplots(figsize=(5, 4))
    for j, t in enumerate(T):
        c = cmap(j / max(len(T) - 1, 1))
        ax.plot(
            E,
            intensity[:, j] / intensity[:, j].max(),
            "o",
            ms=3,
            color=c,
            label=f"{t:g} K",
        )
        ax.plot(E, M[:, j] / intensity[:, j].max(), "-", lw=1.2, color=c)
    ax.set_xlabel("Photon energy (eV)")
    ax.set_ylabel("Normalised PL")
    ax.set_title(", ".join(f"{n} = {v:.3f}" for n, v in p.items()), fontsize=6.5)
    ax.legend(fontsize=7, ncol=2, frameon=False)
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)
    print(f"saved {path}")


if __name__ == "__main__":
    plot_fit(fit_pl())
