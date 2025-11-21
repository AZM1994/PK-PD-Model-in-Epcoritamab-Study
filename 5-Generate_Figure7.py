#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
@author: zhemingan
"""

##################### step5: Replicate Fig. 7 from paper ######################

import numpy as np
import matplotlib.pyplot as plt
from epcoritamab_model import Params, simulate_regimen

# Doses from the paper
doses = [0.0128, 0.04, 0.12, 0.38, 0.76, 1.5, 3, 6, 12, 24, 48, 60, 96, 192, 384]
N_patients = 50
T_END = 84.0

IDX_TRIMER = 21   # Trimer_tum
IDX_TUM    = 22   # Tum_tot

SCALE = 2e37

trimer_box = []

for dose in doses:
    print(dose)
    vals = []
    for i in range(N_patients):
        p = Params()

        p.kgrowth_DLBCL *= np.random.lognormal(0, 0.2)
#        p.kgrowth_FL *= np.random.lognormal(0, 0.2)
        p.kkill_tumor   *= np.random.lognormal(0, 0.2)

        res = simulate_regimen(
            dose_mg=dose,
            kgrowth=p.kgrowth_DLBCL,
#            kgrowth=p.kgrowth_FL,
            t_end=T_END,
            params=p,
        )

        t = res["t"]
        y = res["y"]

        Trimer = y[:, IDX_TRIMER]
        Tum    = y[:, IDX_TUM]

        valid = Tum > 0.5 * Tum[0]
        ratio = Trimer[valid] / np.maximum(Tum[valid], 1e-30)

        # time-average "trimers per tumor cell"
        avg = np.mean(ratio)
        vals.append(avg * SCALE)

    trimer_box.append(vals)

plt.figure(figsize=(12, 5))
plt.boxplot(
    trimer_box,
    positions=np.arange(len(doses)) + 1,
    showfliers=True,
)
plt.yscale("log")
plt.xticks(np.arange(len(doses)) + 1, doses, rotation=45)
plt.xlabel("Dose (mg)")
plt.ylabel("Average trimers per tumor cell")
plt.title("Trimer formation vs dose (FL, approximate)")
plt.grid(alpha=0.3, which="both")
plt.tight_layout()
plt.show()
