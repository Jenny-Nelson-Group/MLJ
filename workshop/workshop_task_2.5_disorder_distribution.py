"""
Solution for task 2.5: a top-hat disorder distribution.

Students add the two functions below to src/MLJ/physics/state.py (next to
gaussian_distribution) and import them from there. They are defined here so the
script runs without changing the package.

TA NOTES
--------
* Gaussian vs top hat: excitations thermalise into the low-energy states before
  emitting, so the PL comes from the low-energy side of the distribution. The
  Gaussian has a tail of states far below E, so its PL is red-shifted further
  (here by ~0.05 eV) and has a longer red tail. The top hat has no states below
  E - sigma, so its PL stays closer to E. The absorption hardly changes: it samples
  all states with equal weight, and its width is dominated by lambda_outer.
* Normalised vs non-normalised: the spectra are IDENTICAL. The rates are divided
  by a partition function built from the same disorder weights
  (physics/normalisation.py, used in physics/rates.py), so any constant prefactor
  of the distribution cancels. The script checks this with np.allclose.
* The disorder is integrated on disorder_number_of_states points spread over
  +/- min(disorder_integration_cut_off * sigma, disorder_max_cut_off). With the
  default 21 points only ~8 fall inside +/- sigma, so the top hat is coarse;
  more points (here 101) give a smooth result.
"""

import matplotlib.pyplot as plt
import numpy as np

import MLJ as mlj
from MLJ.physics.state import gaussian_distribution, gaussian_distribution_nonnorm


# --- what students add to src/MLJ/physics/state.py --------------------------------
def top_hat_distribution(state, x):
    """Flat distribution: 1 within state.energy +/- state.disorder_sigma, 0 outside."""
    return np.where(np.abs(x - state.energy) <= state.disorder_sigma, 1.0, 0.0)


def top_hat_distribution_normalised(state, x):
    """Top hat with unit area: height 1 / (2 sigma)."""
    return top_hat_distribution(state, x) / (2 * state.disorder_sigma)


# -----------------------------------------------------------------------------------

mlj.config.temperatures_K = np.array([300.0])
mlj.config.photon_energies = np.linspace(0.8, 2.0, 400)

distributions = {
    "Gaussian (normalised)": gaussian_distribution,
    "Gaussian (non-normalised)": gaussian_distribution_nonnorm,
    "top hat": top_hat_distribution,
    "top hat (normalised)": top_hat_distribution_normalised,
}

systems = {}
for name, distribution in distributions.items():
    ground_state = mlj.State()
    state = mlj.State(
        name=name,
        energy=1.4,
        number_of_vibronic_modes=5,
        vib_spacing=0.15,
        disorder_sigma=0.05,  # non-zero, and large enough to see the shape
        disorder_number_of_states=101,  # resolve the sharp edges of the top hat
        disorder_distribution=distribution,
    )
    transition = mlj.Transition(
        state_low_energy=ground_state,
        state_high_energy=state,
        lambda_inner=0.1,
        lambda_outer=0.1,
        oscillator_strength=2.56,
    )
    systems[name] = mlj.StateSystem(transition)

# TA check: normalisation makes no difference
for a, b in [
    ("Gaussian (normalised)", "Gaussian (non-normalised)"),
    ("top hat", "top hat (normalised)"),
]:
    same_pl = np.allclose(
        systems[a].emission_photoluminescence, systems[b].emission_photoluminescence
    )
    same_abs = np.allclose(systems[a].absorbance, systems[b].absorbance)
    print(f"{a} vs {b}: identical PL = {same_pl}, identical absorbance = {same_abs}")

fig, (ax_dist, ax_spec) = plt.subplots(1, 2, figsize=(12, 4.5))

# left: the distributions themselves, scaled to peak 1
for name in ["Gaussian (normalised)", "top hat"]:
    state = systems[name].transitions[0].state_high_energy
    ax_dist.plot(
        state.energy_grid,
        state.disorder_weights / state.disorder_weights.max(),
        "o-",
        ms=3,
        label=name,
    )
ax_dist.set_xlabel("State energy (eV)")
ax_dist.set_ylabel("Weight (scaled to peak 1)")
ax_dist.set_title(r"Disorder distributions ($\sigma$ = 0.05 eV)")
ax_dist.legend()

# right: PL and absorbance; normalised versions dashed on top (they overlap exactly)
for name, colour in [("Gaussian (normalised)", "C0"), ("top hat", "C1")]:
    mlj.plot_PL(systems[name], ax=ax_spec, normalise="each", color=colour, label=f"PL, {name}")
    mlj.plot_Absorbance(
        systems[name],
        ax=ax_spec,
        normalise="each",
        color=colour,
        ls=":",
        label=f"Abs, {name}",
    )
mlj.plot_PL(
    systems["top hat (normalised)"],
    ax=ax_spec,
    normalise="each",
    color="k",
    ls="--",
    label="PL, top hat (normalised)",
)
ax_spec.axvline(1.4, color="grey", ls=":", lw=1)
ax_spec.set_title("PL (solid) and absorbance (dotted)")
ax_spec.legend(fontsize=8)

fig.tight_layout()
mlj.show()
