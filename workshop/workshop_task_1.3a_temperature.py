import MLJ as mlj
import numpy as np

mlj.config.temperatures_K = np.linspace(100, 300, 11)

excited_state = mlj.State(name="S1", energy=1.6)
system = mlj.StateSystem(mlj.Transition(excited_state))
mlj.plot_PL(system)

mlj.show()
