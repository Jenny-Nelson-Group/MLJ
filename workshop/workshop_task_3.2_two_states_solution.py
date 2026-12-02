"""
Two-state example: a local exciton (LE) and a charge-transfer (CT) state.

The script makes two figures:
  1. The PL at one temperature, split into the contributions of LE and CT.
  2. The PL at a range of temperatures.

Note: MLJ objects should be re-created whenever a parameter changes
(see `build_system`), as changing attributes of existing objects does not
update the results.
"""

import matplotlib.pyplot as plt
import numpy as np

import MLJ as mlj

# --------------------------------------------------------------------------- #
# Parameters to play with
# --------------------------------------------------------------------------- #
E_LE = 1.60  # eV, energy of the local exciton
E_CT = 1.45  # eV, energy of the charge-transfer state
K_TRANSFER = 1e11  # s^-1, downhill LE -> CT transfer rate

TEMPERATURE = 300.0  # K, figure 1
TEMPERATURES_SWEEP = np.linspace(150, 350, 9)  # K, figure 2

mlj.config.photon_energies = np.linspace(0.9, 2.1, 400)  # eV
mlj.config.laser_mean_energy = 1.9  # eV, excite above the LE


def build_system(temperatures):
    """Create a fresh LE/CT system for the given temperatures."""
    le = mlj.State(name="LE", energy=E_LE, disorder_sigma=0.03)
    ct = mlj.State(name="CT", energy=E_CT, disorder_sigma=0.05)

    transitions = [
        # recombination to the ground state
        mlj.Transition(le, oscillator_strength=1.0, lambda_inner=0.05, lambda_outer=0.03),
        mlj.Transition(ct, oscillator_strength=0.01, lambda_inner=0.10, lambda_outer=0.10),
        # LE -> CT transfer: one rate per temperature
        mlj.Transition(le, ct, k_transfer=np.full(len(temperatures), K_TRANSFER)),
    ]
    return mlj.StateSystem(transitions, temperatures=temperatures)


# --------------------------------------------------------------------------- #
# Figure 1: state-resolved PL at one temperature
# --------------------------------------------------------------------------- #
system = build_system(np.array([TEMPERATURE]))
energies = system.photon_energies
pl_total = system.emission_photoluminescence[:, 0]

# system.rates[i] belongs to system.sorted_states[i]
state_0, state_1 = system.sorted_states
pl_state_0 = system.populations_light[0][0] * system.rates[0].rate_radiative_spectral[:, 0]
pl_state_1 = system.populations_light[1][0] * system.rates[1].rate_radiative_spectral[:, 0]

fig1, ax1 = plt.subplots(figsize=(6, 4.2))
ax1.plot(energies, pl_total / pl_total.max(), color="k", lw=2, label="total")
ax1.plot(energies, pl_state_0 / pl_total.max(), ls="--", label=state_0.name)
ax1.plot(energies, pl_state_1 / pl_total.max(), ls="--", label=state_1.name)

ax1.set_xlabel("Photon energy (eV)")
ax1.set_ylabel("PL (normalised to total maximum)")
ax1.set_title(f"State-resolved PL at {TEMPERATURE:g} K")
ax1.legend()
fig1.tight_layout()


# --------------------------------------------------------------------------- #
# Figure 2: PL against temperature
# --------------------------------------------------------------------------- #
sys_temp = build_system(TEMPERATURES_SWEEP)

fig2, ax2 = plt.subplots(figsize=(6, 4.2))
mlj.plot_PL(sys_temp, ax=ax2, normalise="each")
ax2.set_title("PL against temperature")
fig2.tight_layout()

plt.show()
