#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
@author: zhemingan
"""

######################## step4: Sensitivity Analysis ##########################

import numpy as np
import matplotlib.pyplot as plt
from epcoritamab_model import Params, simulate_regimen

# =========================================================================
# SETTINGS
# =========================================================================
N = 120
DOSE = 48.0
T_END = 84.0

param_names = [
    "kgrowth_DLBCL",
    "kkill_tumor",
    "expand_factor",
    "sim_slopetumor",
    "kinBC",
    "koutBC",
    "Trimer_Threshold",
    "depth"
]

trimer_peak = []
tumor_end = []
sampled_params = []

# =========================================================================
# Random sampling: lognormal
# =========================================================================
for i in range(N):

    p = Params()

    # sample each parameter independently
    for name in param_names:
        base = getattr(p, name)
        sampled = base * np.random.lognormal(mean=0, sigma=0.25)
        setattr(p, name, sampled)

    # simulate
    res = simulate_regimen(
        dose_mg=DOSE,
        kgrowth=p.kgrowth_DLBCL,
        t_end=T_END,
        params=p
    )

    y = res["y"]
    Tum = y[:, 22]
    Trimer = y[:, 21]

    trimer_peak.append(np.max(Trimer))
    tumor_end.append(Tum[-1] / Tum[0])

    sampled_params.append([getattr(p, name) for name in param_names])

trimer_peak = np.array(trimer_peak)
tumor_end = np.array(tumor_end)
sampled_params = np.array(sampled_params)

# =========================================================================
# Compute sensitivity index
# =========================================================================
def sensitivity_index(output):
    si = []
    for j, name in enumerate(param_names):
        corr = np.corrcoef(sampled_params[:, j], output)[0,1]
        si.append(abs(corr))
    return np.array(si)

si_trimer = sensitivity_index(trimer_peak)
si_tumor  = sensitivity_index(tumor_end)

order_trimer = np.argsort(si_trimer)[::-1]
order_tumor = np.argsort(si_tumor)[::-1]

# =========================================================================
# Plot (1) Trimer Sensitivity
# =========================================================================
plt.figure(figsize=(9,5))
plt.bar(np.array(param_names)[order_trimer], si_trimer[order_trimer], color='gray')
plt.xticks(rotation=75)
plt.ylabel("Sensitivity Index")
plt.title("Global Sensitivity Analysis – Trimer Formation")
plt.tight_layout()
plt.show()

# =========================================================================
# Plot (2) Tumor-Killing Sensitivity
# =========================================================================
plt.figure(figsize=(9,5))
plt.bar(np.array(param_names)[order_tumor], si_tumor[order_tumor], color='gray')
plt.xticks(rotation=75)
plt.ylabel("Sensitivity Index")
plt.title("Global Sensitivity Analysis – Tumor-Cell Killing")
plt.tight_layout()
plt.show()
