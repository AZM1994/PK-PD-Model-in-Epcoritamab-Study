#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
@author: zhemingan
"""

import numpy as np
from dataclasses import dataclass
from typing import Dict
from scipy.integrate import solve_ivp

# Compartments indices
PLASMA = 0
TIGHT = 1
LEAKY = 2
SPLEEN = 3
NODE = 4
LYMPH = 5
N_COMP = 6

@dataclass
class Params:
    """
    Parameter set, largely from Table S1 (human model).
    Units are kept consistent with a simple concentration-in-L model.
    """
    # PK submodel (volumes, flows, clearances)
    Vplasma: float = 2.6     # L
    Vtight: float = 8.11     # L
    Vleaky: float = 4.37     # L
    Vspleen: float = 0.0433  # L
    Vnode: float = 0.0082    # L
    Vlymph: float = 5.2      # L

    Ltight: float = 0.957    # L/day
    Lleaky: float = 1.94     # L/day
    Lspleen: float = 0.304   # L/day
    Llymph: float = 2.9      # L/day

    sigma_tight: float = 0.95
    sigma_leaky: float = 0.85
    sigma_spleen: float = 0.85
    sigma_lymph: float = 0.2

    ka: float = 0.131        # 1/day
    CL: float = 2.47         # L/day
    Km: float = 0.0461       # nM (approx)
    Vmax: float = 0.185      # nM/day

    # Lymphocyte trafficking & turnover
    kpt: float = 50.0        # plasma to spleen
    ktn: float = 1.67        # spleen to node
    knl: float = 1672.0      # node to lymph
    klp: float = 2.63        # lymph to plasma

    koutTC: float = 0.00422  # T-cell natural death
    koutBC: float = 0.05     # B-cell natural death
    kinTC: float = 310.0     # T-cell production (10^6 cells/day)
    kinBC: float = 223.0     # B-cell production (10^6 cells/day)

    kdecay: float = 0.681    # injection effect decay
    INJ_Scaler: float = 9.08 
    kt: float = 0.00027      # homeostasis feedback rate
    r: float = 2.24          # homeostasis strength

    # Binding submodel
    konCD3: float = 18.1     # L/nmol/day
    koffCD3: float = 285.0   # 1/day
    konCD20: float = 4.15    # L/nmol/day
    koffCD20: float = 22.5   # 1/day
    kdegCD3: float = 1.584   # 1/day
    kdegCD20: float = 1.584  # 1/day
    kintCD3: float = 1.584   # 1/day
    kintCD20: float = 1.584  # 1/day

    RCD3: float = 30000.0        # receptors per T cell
    RCD20: float = 100000.0      # per B cell
    RCD20tumor: float = 30000.0  # per tumor cell

    # T-cell activation submodel
    sim_slope: float = 0.007        # ATC vs B-cell trimers
    sim_slopetumor: float = 0.002   # 7e-6, ATC vs tumor trimers
    Trimer_Threshold: float = 1e-12 # 24.0
    expand_factor: float = 0.3      # 9.27
    koutATC: float = 0.05           # ATC elimination
    TAD: float = 3.0                # lag to activation (days)
    Tp: float = 10.8                # lag to ATC death (days)

    # B-cell and tumor killing
    kkill_BC: float = 0.544        
    kgrowth_DLBCL: float = 0.0301  # day^-1
    kgrowth_FL: float = 0.0038     # day^-1
    tumor_capacity: float = 1e-12  # (10^6 cells)^-1
    depth: float = 0.002 #0.01     # cm
    kkill_tumor: float = 0.08      #0.165, L^2/(10^6 cells*day)

    # Other
    N_A: float = 6.022e23          # Avogadro


def ode_system(t, y, p: Params, kgrowth: float):
    """
    Semimechanistic PK/PD model

    PK (amounts of epcoritamab):
      0: A_plasma
      1: A_tight
      2: A_leaky
      3: A_spleen
      4: A_node
      5: A_lymph
      6: A_SC

    Lymphocytes (T, B cells) in 4 main compartments: plasma, spleen, node, lymph
      7:  T_plasma
      8:  T_spleen
      9:  T_node
      10: T_lymph
      11: B_plasma
      12: B_spleen
      13: B_node
      14: B_lymph

    Activated T cells against tumor (node) and clonally expanded T cells
      15: ATC_tumor
      16: ATC_clone

    Binding species in tumor node:
      17: CD3_free
      18: CD3Ab
      19: CD20tum_free
      20: CD20tumAb
      21: Trimer_tum

    Tumor:
      22: Tumor_cells_total
      23: Tumor_cells_reachable

    Injection-effect & homeostasis:
      24: INJ
      25: AF_T
    """
    (
        A_plasma, A_tight, A_leaky, A_spleen, A_node, A_lymph, A_sc,
        T_p, T_s, T_n, T_l,
        B_p, B_s, B_n, B_l,
        ATC_tum, ATC_clone,
        CD3_free, CD3Ab,
        CD20tum_free, CD20tumAb, Trimer_tum,
        Tum_tot, Tum_reach,
        INJ, AF_T
    ) = y

    # Volumes & concentrations
    Vp  = p.Vplasma
    Vt  = p.Vtight
    Vl  = p.Vleaky
    Vs  = p.Vspleen
    Vn  = p.Vnode
    Vly = p.Vlymph

    C_pl = A_plasma / max(Vp, 1e-12)
    C_ti = A_tight / max(Vt, 1e-12)
    C_le = A_leaky / max(Vl, 1e-12)
    C_sp = A_spleen / max(Vs, 1e-12)
    C_no = A_node / max(Vn, 1e-12)
    C_ly = A_lymph / max(Vly, 1e-12)

    # =========================================================================
    # 1. PK submodel
    # =========================================================================

    # distribution of epcoritamab to different tissues
    D_pl_leaky    = p.Lleaky * (1 - p.sigma_leaky) * C_pl
    D_pl_tight    = p.Ltight * (1 - p.sigma_tight) * C_pl
    D_pl_spleen   = p.Lspleen * (1 - p.sigma_spleen) * C_pl
    D_lymph_pl    = p.Llymph * C_ly
    D_leaky_lymph = p.Lleaky * (1 - p.sigma_lymph) * C_le
    D_tight_lymph = p.Ltight * (1 - p.sigma_lymph) * C_ti
    D_spleen_node = p.Lspleen * (1 - p.sigma_lymph) * C_sp
    D_node_lymph  = p.Lspleen * C_no
    
    # ODEs
    dA_sc     = -p.ka * A_sc
    dA_plasma = - p.CL * C_pl - p.Vmax * C_pl / (p.Km + C_pl) - D_pl_leaky - D_pl_tight - D_pl_spleen + D_lymph_pl # + Binding_CD3 + Binding_CD20
    dA_leaky  = D_pl_leaky - D_leaky_lymph
    dA_tight  = D_pl_tight - D_tight_lymph
    dA_spleen = D_pl_spleen - D_spleen_node # + Binding_CD3 + Binding_CD20
    dA_node   = D_spleen_node - D_node_lymph # + Binding_CD3 + Binding_CD20
    dA_lymph  = p.ka * A_sc + D_leaky_lymph + D_tight_lymph + D_node_lymph - D_lymph_pl # + Binding_CD3 + Binding_CD20

    # =========================================================================
    # 2. Lymphocyte trafficking
    # =========================================================================

    # T cells
    dT_p = p.kinTC * AF_T - p.kpt * T_p * (1 + p.INJ_Scaler * INJ) + p.klp * T_l - p.koutTC * T_p
    dT_s = p.kpt * T_p * (1 + p.INJ_Scaler * INJ) - p.ktn * T_s - p.koutTC * T_s
    dT_n = p.ktn * T_s - p.knl * T_n - p.koutTC * T_n
    dT_l = p.knl * T_n - p.klp * T_l - p.koutTC * T_l

    # B cells
    dB_p = p.kinBC - p.kpt * B_p * (1 + p.INJ_Scaler * INJ) + p.klp * B_l - p.koutBC * B_p
    dB_s = p.kpt * B_p * (1 + p.INJ_Scaler * INJ) - p.ktn * B_s - p.koutBC * B_s
    dB_n = p.ktn * B_s - p.knl * B_n - p.koutBC * B_n
    dB_l = p.knl * B_n - p.klp * B_l - p.koutBC * B_l

    # =========================================================================
    # 3. Binding & trimer (tumor node)
    # =========================================================================
        
    # ODE for free CD3
    dCD3_free = (
        p.kdegCD3 * T_n * p.RCD3 / p.N_A / max(Vn, 1e-12)
        - p.kdegCD3 * CD3_free                          # natural turnover
        - p.konCD3 * CD3_free * C_no                    # binding to antibody
        + p.koffCD3 * CD3Ab                             # CD3-Ab dissociation
        - p.konCD3 * CD20tumAb * CD3_free               # CD3 fusion to trimer
        + p.koffCD3 * Trimer_tum                        # trimer dissociation to CD3Ab + freeCD3
    )
    
    # ODE for CD3–Ab dimer
    dCD3Ab = (
        p.konCD3 * CD3_free * C_no                      # CD3 + Ab to CD3Ab
        - p.koffCD3 * CD3Ab                             # dissociation
        - p.konCD20 * CD3Ab * CD20tum_free              # CD3Ab + CD20 to trimer
        + p.koffCD20 * Trimer_tum                       # trimer to CD20Ab + CD3Ab
        - (p.kintCD3 + p.kdegCD3) * CD3Ab               # internalization + degradation
    )
    
    # ODE for free CD20 on tumor cells
    dCD20tum_free = (
        p.kdegCD20 * Tum_reach * p.RCD20tumor / p.N_A / max(Vn, 1e-12)
        - p.kdegCD20 * CD20tum_free
        - p.konCD20 * CD20tum_free * C_no               # binding to antibody
        + p.koffCD20 * CD20tumAb
        - p.konCD20 * CD3Ab * CD20tum_free              # dimer to trimer
        + p.koffCD20 * Trimer_tum                       # trimer to CD3Ab + CD20Ab
    )
    
    # ODE for CD20–Ab dimer
    dCD20tumAb = (
        p.konCD20 * CD20tum_free * C_no
        - p.koffCD20 * CD20tumAb
        - p.konCD3 * CD20tumAb * CD3_free               # CD20Ab + CD3 to trimer
        + p.koffCD3 * Trimer_tum
        - (p.kintCD20 + p.kdegCD20) * CD20tumAb
    )
    
    # ODE for trimer
    dTrimer_tum = (
        p.konCD20 * CD3Ab * CD20tum_free                # CD3Ab + CD20 to trimer
        + p.konCD3 * CD20tumAb * CD3_free               # CD20Ab + CD3 to trimer
        - p.koffCD3 * Trimer_tum
        - p.koffCD20 * Trimer_tum
        - p.kintCD20 * Trimer_tum                       # assume trimer internalized via CD20 arm
    )

    # =========================================================================
    # 4. T-cell activation vs tumor
    # =========================================================================

    C_no = A_node / max(p.Vnode, 1e-12)   # local tumor-node drug conc (nM)
    
    K_act = 0.5       # nM, half-maximal activation (tunable)
    Emax_act = 5e4    # cells/day, max ATC_tum production (tunable)
    
    if t >= p.TAD:    # activation lag
        act_input = Emax_act * C_no / (K_act + C_no)
    else:
        act_input = 0.0
    
    dATC_tum = act_input - p.koutATC * ATC_tum
    
    if t >= p.Tp:
        death_clone = p.koutATC * ATC_clone
    else:
        death_clone = 0.0
    
    dATC_clone = p.expand_factor * ATC_tum - death_clone


    # =========================================================================
    # 5. Tumor growth & killing
    # =========================================================================

    Tum_tot_eff = max(Tum_tot, 1.0)
    dTum_tot = kgrowth * Tum_tot_eff
    
    K_T = 1e6              # ATC_clone at half-maximal killing (tunable)
    k_kill_eff = p.kkill_tumor   # effective kill rate [1/day]
    
    kill_frac = ATC_clone / (K_T + ATC_clone)
    kill_term = k_kill_eff * kill_frac * Tum_tot_eff
    
    dTum_tot -= kill_term
    
    # some adjustment
    dTum_reach = dTum_tot

    # =========================
    # 6. Injection effect & homeostasis
    # =========================

    dINJ = -p.kdecay * INJ

    # Simple T-cell homeostasis; baseline blood T = 1469 cells/mm3
    T_baseline = 1469.0
    dev = (T_p - T_baseline) / T_baseline
    dAF_T = p.kt * (1.0 - AF_T) - p.r * dev

    return [
        dA_plasma, dA_tight, dA_leaky, dA_spleen, dA_node, dA_lymph, dA_sc,
        dT_p, dT_s, dT_n, dT_l,
        dB_p, dB_s, dB_n, dB_l,
        dATC_tum, dATC_clone,
        dCD3_free, dCD3Ab,
        dCD20tum_free, dCD20tumAb, dTrimer_tum,
        dTum_tot, dTum_reach,
        dINJ, dAF_T
    ]


def simulate_regimen(
    dose_mg: float,
    kgrowth: float,
    n_doses: int = 12,
    tau: float = 7.0,
    t_end: float = 84.0,
    params: Params = None
) -> Dict[str, np.ndarray]:
    """
    Simulate weekly SC dosing for up to 12 weeks (84 days).

    - dose_mg: amount per dose in arbitrary units
    - kgrowth: choose kgrowth_DLBCL or kgrowth_FL from Params
    """
    if params is None:
        params = Params()

    # Initial conditions
    y0 = np.zeros(26)

    # PK: first dose into SC
    y0[6] = dose_mg

    # Baseline lymphocytes (rough distribution)
    y0[7] = 1469.0   # T_p
    y0[11] = 236.0   # B_p
    y0[8] = 5 * y0[7]
    y0[9] = 2 * y0[7]
    y0[10] = 3 * y0[7]
    y0[12] = 5 * y0[11]
    y0[13] = 2 * y0[11]
    y0[14] = 3 * y0[11]

    # Initial CD3 in node approximated from T_node
    y0[17] = params.RCD3 * y0[9] / params.N_A / max(params.Vnode, 1e-12)

    # Tumor: start with 1e9 cells, 30% reachable
    y0[22] = 1e9
    y0[23] = 0.3 * y0[22]

    # Injection effect & homeostasis
    y0[24] = 1.0    # INJ
    y0[25] = 1.0    # AF_T

    t_points = []
    y_points = []

    t_start = 0.0
    y = y0.copy()

    for k in range(n_doses):
        t_stop = min(t_start + tau, t_end)
        t_eval = np.linspace(t_start, t_stop, 84, endpoint=True)

        sol = solve_ivp(
            ode_system,
            (t_start, t_stop),
            y,
            args=(params, kgrowth),
            t_eval=t_eval,
            method="LSODA", # deal with stiff system
            rtol=1e-5,
            atol=1e-8,
        )
        if not sol.success:
            raise RuntimeError("ODE solver failed")

        if len(t_points) == 0:
            t_points = sol.t.tolist()
            y_points = sol.y.T.tolist()
        else:
            t_points.extend(sol.t[1:].tolist())
            y_points.extend(sol.y.T[1:].tolist())

        # Update state at end of interval
        y = sol.y[:, -1]
        t_start = t_stop

        if t_start >= t_end:
            break

        # Next dose
        y[6] += dose_mg       # add to SC compartment
        y[24] = 1.0           # reset injection effect

    return {
        "t": np.array(t_points),
        "y": np.array(y_points),
    }
