"""
One-state example: the energy-gap law.

How do the radiative and non-radiative rates of a single excited state change
with its energy, and what does that mean for the photoluminescence quantum yield
PLQY = k_rad / (k_rad + k_nr)?
"""

import matplotlib.pyplot as plt
import numpy as np

import MLJ as mlj

mlj.config.temperatures_K = np.array([300.0])

energies = np.linspace(0.8, 1.8, 21)  # eV
k_rad, k_nr = [], []
for energy in energies:
    state = mlj.State(name="S1", energy=energy)
    transition = mlj.Transition(state, lambda_inner=0.1, lambda_outer=0.1)
    rates = mlj.Rates(transition)
    k_rad.append(rates.rate_radiative_total[0])
    k_nr.append(rates.rate_non_radiative_total[0])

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
