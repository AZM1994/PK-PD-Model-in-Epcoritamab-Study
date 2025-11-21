#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
@author: zhemingan
"""

################ step2: Goodness-of-Fit to Observed Dynamics ##################

import numpy as np
import matplotlib.pyplot as plt
from epcoritamab_model import Params, simulate_regimen

N_SUBJ = 50   # number of virtual patients
DOSE = 48.0   # mg, weekly SC
T_END = 84.0  # days

tumor_all = []
bcell_all = []
t_grid = None

# =========================================================================
# Simulate virtual patients
# =========================================================================
for i in range(N_SUBJ):
    p = Params()

    p.kgrowth_DLBCL *= np.random.lognormal(mean=0.0, sigma=0.2)
    p.kkill_tumor   *= np.random.lognormal(mean=0.0, sigma=0.2)
    p.kinBC         *= np.random.lognormal(mean=0.0, sigma=0.2)
    p.koutBC        *= np.random.lognormal(mean=0.0, sigma=0.2)

    res = simulate_regimen(
        dose_mg=DOSE,
        kgrowth=p.kgrowth_DLBCL,
        t_end=T_END,
        params=p,
    )

    t = res["t"]
    y = res["y"]

    Tum = y[:, 22]      # total tumor cells
    B_plasma = y[:, 11]

    if t_grid is None:
        t_grid = t

    tumor_all.append(Tum / Tum[0])              # normalize to baseline
    bcell_all.append(B_plasma / B_plasma[0])    # normalize to baseline

tumor_all = np.array(tumor_all)
bcell_all = np.array(bcell_all)

# =========================================================================
# Compute median and 90% prediction intervals
# =========================================================================
def summary_band(arr):
    median = np.median(arr, axis=0)
    low = np.percentile(arr, 5, axis=0)
    high = np.percentile(arr, 95, axis=0)
    return median, low, high

tum_med, tum_low, tum_high = summary_band(tumor_all)
bc_med, bc_low, bc_high = summary_band(bcell_all)

# =========================================================================
# Tumor goodness-of-fit
# =========================================================================
plt.figure(figsize=(7,5))

for i in range(N_SUBJ):
    plt.plot(t_grid, tumor_all[i], color="gray", alpha=0.3, linewidth=1)

plt.fill_between(t_grid, tum_low, tum_high,
                 color="royalblue", alpha=0.25, label="90% PI")
plt.plot(t_grid, tum_med, color="blue", linewidth=2.5, label="Median")

plt.xlabel("Time (days)")
plt.ylabel("Tumor size (relative to baseline)")
plt.title("Tumor Dynamics – Virtual VPC / Goodness-of-Fit")
plt.ylim(0, 2.0)
plt.grid(alpha=0.3)
plt.legend()
plt.tight_layout()
plt.show()

# =========================================================================
# B-cell depletion goodness-of-fit
# =========================================================================
plt.figure(figsize=(7,5))

for i in range(N_SUBJ):
    plt.plot(t_grid, bcell_all[i], color="gray", alpha=0.3, linewidth=1)

plt.fill_between(t_grid, bc_low, bc_high,
                 color="seagreen", alpha=0.25, label="90% PI")
plt.plot(t_grid, bc_med, color="darkgreen", linewidth=2.5, label="Median")

plt.xlabel("Time (days)")
plt.ylabel("B cells (relative to baseline)")
plt.title("B-cell Depletion – Virtual VPC / Goodness-of-Fit")
plt.ylim(0, 1.2)
plt.grid(alpha=0.3)
plt.legend()
plt.tight_layout()
plt.show()
