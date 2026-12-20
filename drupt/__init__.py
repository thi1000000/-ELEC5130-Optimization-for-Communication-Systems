"""Baseline after Drupt, Viel, Dune, Hugel, "ROV localization using ballasted umbilical equipped
with IMUs", IEEE J. Oceanic Eng., vol. 50, no. 2, 2025, DOI 10.1109/JOE.2024.3467448, rebuilt in the MuJoCo simulator of this repository.

    ballast.py   sliding ballast physics (hooked into sim.run_sim when cfg.ballast.enabled)
    model.py     Drupt's estimator: two straight branches + optional pulley arc (P-model)
    energy.py    thruster torque / electrical power / energy from the thrust log
    compare.py   log preparation and moving-average filter used by experiments/study.py
"""
