"""
Stokes shift: absorption and emission of one state for different inner and
outer reorganisation energies. Absorption in blue, PL in red; darker = larger lambda.
"""

import matplotlib.pyplot as plt
import numpy as np

import MLJ as mlj

mlj.config.temperatures_K = np.array([300.0])
mlj.config.photon_energies = np.linspace(0.9, 2.1, 400)

lambdas = [0.02, 0.05, 0.1, 0.2]  # eV
blues = plt.cm.Blues(np.linspace(0.4, 1.0, len(lambdas)))
reds = plt.cm.Reds(np.linspace(0.4, 1.0, len(lambdas)))

fig, (ax_outer, ax_inner) = plt.subplots(1, 2, figsize=(12, 4.5), sharey=True)

for lam, blue, red in zip(lambdas, blues, reds):
    for ax, kwargs in [
        (ax_outer, {"lambda_inner": 0.02, "lambda_outer": lam}),
        (ax_inner, {"lambda_inner": lam, "lambda_outer": 0.02}),
    ]:
        system = mlj.StateSystem(mlj.Transition(mlj.State(energy=1.4), **kwargs))
        mlj.plot_Absorbance(system, ax=ax, normalise="each", color=blue, label=f"Abs, {lam} eV")
        mlj.plot_PL(system, ax=ax, normalise="each", color=red, ls="--", label=f"PL, {lam} eV")

ax_outer.set_title(r"Varying $\lambda_{outer}$ ($\lambda_{inner}$ = 0.02 eV)")
ax_inner.set_title(r"Varying $\lambda_{inner}$ ($\lambda_{outer}$ = 0.02 eV)")

for ax in (ax_outer, ax_inner):
    ax.axvline(1.4, color="grey", ls=":", lw=1)  # electronic energy of the state
    ax.set_ylabel("Normalised intensity")
    ax.legend(fontsize=8, ncol=2)

fig.tight_layout()
mlj.show()
