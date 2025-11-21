#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
@author: zhemingan
"""

################ step3: Predictive Performance Across Doses ##################

import numpy as np
import matplotlib.pyplot as plt
from epcoritamab_model import Params, simulate_regimen

# =========================================================================
# Dose settings (log-sacled)
# =========================================================================
doses = np.array([0.1, 0.3, 1, 3, 10, 30, 48, 96, 192, 384])
T_END = 84.0        # days
N_SUBJ = 30

# =========================================================================
# Output containers
# =========================================================================
tumor_end = []          # median tumor size at day 84
trimer_peak = []        # peak Trimer_tum or surrogate activation
atc_clone_peak = []     # peak ATC clone expansion
atc_tum_peak = []       # peak ATC at tumor

# =========================================================================
# Simulation loop across doses
# =========================================================================
for dose in doses:
    print(f"Running dose {dose} mg ...")

    tumor_vals = []
    trimer_vals = []
    atc_clone_vals = []
    atc_tum_vals = []

    for i in range(N_SUBJ):
        p = Params()

        p.kgrowth_DLBCL *= np.random.lognormal(mean=0, sigma=0.15)
        p.kkill_tumor   *= np.random.lognormal(mean=0, sigma=0.15)

        # Run simulation
        res = simulate_regimen(
            dose_mg=dose,
            kgrowth=p.kgrowth_DLBCL,
            t_end=T_END,
            params=p,
        )

        t = res["t"]
        y = res["y"]

        Tum = y[:, 22]
        Tum_norm = Tum / Tum[0]

        Trimer = y[:, 21]
        ATC_clone = y[:, 16]
        ATC_tum = y[:, 15]

        tumor_vals.append(Tum_norm[-1])        # tumor at day 84
        trimer_vals.append(np.max(Trimer))     # peak trimer
        atc_clone_vals.append(np.max(ATC_clone))
        atc_tum_vals.append(np.max(ATC_tum))

    # Median across virtual subjects
    tumor_end.append(np.median(tumor_vals))
    trimer_peak.append(np.median(trimer_vals))
    atc_clone_peak.append(np.median(atc_clone_vals))
    atc_tum_peak.append(np.median(atc_tum_vals))

# Convert to arrays
tumor_end = np.array(tumor_end)
trimer_peak = np.array(trimer_peak)
atc_clone_peak = np.array(atc_clone_peak)
atc_tum_peak = np.array(atc_tum_peak)

# =========================================================================
# Plot 1: Dose to Tumor Effect
# =========================================================================
plt.figure(figsize=(7,5))
plt.plot(doses, tumor_end, marker='o')
plt.xscale("log")
plt.xlabel("Dose (mg, weekly)")
plt.ylabel("Tumor size @ Day 84 (relative to baseline)")
plt.title("Predictive Performance: Dose → Tumor Response")
plt.grid(alpha=0.3)
plt.tight_layout()
plt.show()

# =========================================================================
# Plot 2: Dose to Trimer
# =========================================================================
plt.figure(figsize=(7,5))
plt.plot(doses, trimer_peak, marker='s', color='darkorange')
plt.xscale("log")
plt.xlabel("Dose (mg)")
plt.ylabel("Peak Trimer (arbitrary units)")
plt.title("Dose → Peak Trimer Formation")
plt.grid(alpha=0.3)
plt.tight_layout()
plt.show()

# =========================================================================
# Plot 3: Dose to ATC levels
# =========================================================================
plt.figure(figsize=(7,5))
plt.plot(doses, atc_clone_peak, marker='^', color='seagreen', label="ATC_clone")
plt.plot(doses, atc_tum_peak, marker='v', color='teal', label="ATC_tum")
plt.xscale("log")
plt.xlabel("Dose (mg)")
plt.ylabel("Peak ATC count")
plt.yscale("log")
plt.title("Dose → T-cell Activation / Expansion")
plt.legend()
plt.grid(alpha=0.3)
plt.tight_layout()
plt.show()
