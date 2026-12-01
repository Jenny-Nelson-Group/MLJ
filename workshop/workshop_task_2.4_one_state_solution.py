"""
Solution for task 2.4: the energy-gap law.

Same system as the template (test_scripts/example_energy_sweep.py); the additions
store k_rad and k_nr for each energy and plot them, and the PLQY, against energy.
"""

import matplotlib.pyplot as plt
import numpy as np

import MLJ as mlj
from MLJ.physics.state import gaussian_distribution

mlj.config.temperatures_K = np.array([200.0])

energies = np.linspace(0.8, 1.8, 21)  # eV
k_rad, k_nr = [], []

for energy in energies:
    # define your states like this:
    ground_state = mlj.State()
    state = mlj.State(
        name="S1",
        energy=energy,
        number_of_vibronic_modes=5,
        vib_spacing=0.15,
        disorder_sigma=0.002,
        disorder_number_of_states=21,
        disorder_distribution=gaussian_distribution,
    )

    # define each relevant transitions between states
    transition = mlj.Transition(
        state_low_energy=ground_state,
        state_high_energy=state,
        lambda_inner=0.1,
        lambda_outer=0.1,
        oscillator_strength=2.56,
        static_dipole_moment=3 * 3.33e-30 / 1.6e-19,
    )

    system = mlj.StateSystem(transition)

    # Extract the rates:
    k_rad.append(system.rates[0].rate_radiative_total[0])
    k_nr.append(system.rates[0].rate_non_radiative_total[0])

# ADDED: PLQY and plots
k_rad, k_nr = np.array(k_rad), np.array(k_nr)
plqy = k_rad / (k_rad + k_nr)

fig, (ax_rates, ax_plqy) = plt.subplots(1, 2, figsize=(10, 4))

ax_rates.semilogy(energies, k_rad, "o-", label="radiative $k_{rad}$")
ax_rates.semilogy(energies, k_nr, "s-", label="non-radiative $k_{nr}$")
ax_rates.set_xlabel("Energy of S1 (eV)")
ax_rates.set_ylabel("Rate (s$^{-1}$)")
ax_rates.set_title("Recombination rates against state energy")
ax_rates.legend()

ax_plqy.semilogy(energies, plqy, "o-", color="k")
ax_plqy.set_xlabel("Energy of S1 (eV)")
ax_plqy.set_ylabel("PLQY")
ax_plqy.set_title("Photoluminescence quantum yield")

fig.tight_layout()
mlj.show()
