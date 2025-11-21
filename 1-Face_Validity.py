#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
@author: zhemingan
"""

############## step1: Face Validity and Biological Plausibility ###############

import matplotlib.pyplot as plt
from epcoritamab_model import Params, simulate_regimen

# =========================================================================
# 1. Set up one virtual patient and simulate
# =========================================================================

p = Params()

# Tweak parameters
# p.expand_factor = 0.3
# p.kkill_tumor   = 0.02
# p.tumor_capacity = 1e-12

dose = 48.0      # mg QW
t_end = 84.0     # days

res = simulate_regimen(
    dose_mg=dose,
    kgrowth=p.kgrowth_DLBCL,   # or p.kgrowth_DLBCL, p.kgrowth_FL
    t_end=t_end,
    params=p
)

t = res["t"]
y = res["y"]

A_plasma   = y[:, 1]
A_node     = y[:, 4]
T_rest_p   = y[:, 7]
T_spleen   = y[:, 8]
T_node     = y[:, 9]
T_lymph    = y[:, 10]
B_plasma   = y[:, 11]
Tum_tot    = y[:, 22]
ATC_tum    = y[:, 15]
ATC_clone  = y[:, 16]
Trimer_tum = y[:, 21]

# Concentrations
Vplasma = p.Vplasma
Vnode   = p.Vnode

C_plasma = A_plasma / Vplasma
C_node   = A_node / Vnode

Tum_norm = Tum_tot / Tum_tot[0]  # relative tumor size

# =========================================================================
# 2. Plot key trajectories
# =========================================================================

plt.figure(figsize=(14, 10))

# (a) Plasma & node concentration
plt.subplot(2, 2, 1)
plt.plot(t, C_plasma, label="Plasma conc")
plt.plot(t, C_node, linestyle="--", label="Tumor node conc")
plt.xlabel("Time (days)")
plt.ylabel("Concentration (arbitrary units)")
plt.title("PK – Plasma vs Tumor Node")
plt.legend()
plt.grid(alpha=0.3)

# (b) Tumor size
plt.subplot(2, 2, 2)
plt.plot(t, Tum_norm)
plt.xlabel("Time (days)")
plt.ylabel("Tumor (relative to baseline)")
plt.title("Tumor Dynamics")
plt.ylim(0, 2)
plt.grid(alpha=0.3)

# (c) T-cell activation
plt.subplot(2, 2, 3)
plt.plot(t, ATC_tum, label="ATC at tumor")
plt.plot(t, ATC_clone, label="Clonally expanded ATC")
plt.xlabel("Time (days)")
plt.ylabel("Cells")
plt.title("T-cell Activation / Expansion")
plt.yscale("log")
plt.grid(alpha=0.3)
plt.legend()

# (d) B-cell depletion
plt.subplot(2, 2, 4)
plt.plot(t, B_plasma / B_plasma[0])
plt.xlabel("Time (days)")
plt.ylabel("B-cells (relative to baseline)")
plt.title("B-cell Depletion (Plasma)")
plt.ylim(0, 1.2)
plt.grid(alpha=0.3)

plt.tight_layout()
plt.show()

# =========================================================================
# 3. Basic sanity checks (printed)
# =========================================================================

print(f"Final tumor / baseline at day {t[-1]:.1f}: {Tum_norm[-1]:.3f}")
print(f"Max ATC_clone: {ATC_clone.max():.3e}")
print(f"Min B_plasma / baseline: {(B_plasma / B_plasma[0]).min():.3f}")
print(f"Max node conc: {C_node.max():.3f}")
print(f"Max trimer (tumor): {Trimer_tum.max():.3e}")
