#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
viv_model_2_2.py
================
 
Single-mode VIV analysis following Strømmen (2014), Chapter 6 (Example 6.4).
 
Computes the vortex-shedding-induced dynamic response for one eigenmode
using Strømmen Eq. 6.91 (vertical) / 6.92 (torsional):
 
    sigma_r/D = |phi(x_r)|/(2^(7/2)·pi^(7/4)) · (rho·B·D/m_tilde) · (sigma_q/St^2)
                · [lambda / (b·zeta_tot)]^(1/2)
                · sqrt(D·I_e) / I_r
                · g_n(V, V_R)
 
where:
    I_r = integral_L     phi^2 dx   (modal integral over full bridge length)
    I_e = integral_Lexp  phi^2 dx   (modal integral over lock-in zone only)
    g_n(V, V_R) = (V/V_R)^(3/2) · exp(-0.5·((1 - V_R/V)/b)^2)
 
Aerodynamic damping (Strømmen Eq. 6.88):
    zeta_ae = (rho·B^2/(4m)) · K_ae(V) · (1-(sigma/(a·D))^2) · I_e/I_r   (vertical)
    zeta_ae = (rho·B^4/(4m)) · K_ae(V) · (1-(sigma/a)^2)     · I_e/I_r   (torsional)
 
Co-spectrum for vortex shedding (Strømmen / Øien & Helliesen 2012):
    Co_qz(Dx) = cos(2*Dx/(3*lambda*D)) · exp(-(Dx/(3*lambda*D))^2)
 
References:
    - Strømmen (2014), Structural Dynamics
    - Sandsfjord Bridge Wind Tunnel Test Report, Rev. 3 (2012), Table 8.2
    - Øien & Helliesen (2012), MSc NTNU
"""

import numpy as np
import json
from scipy.optimize import minimize_scalar
from scipy.integrate import quad


# ==============================================================================
# SECTION MASS TABLE  (from Excel sheet "VS BRUDEKKE_jevn_overflate")
# ==============================================================================
#
# x_mid  : midpoint x-coordinate in the FEM coordinate system [m].
#           x = 0 at the pier, negative = left arm (tip at x = -68 m),
#           positive = right arm (tip at x = +68 m).
#
# The table is listed with positive x-values for both arms; we interpret
# the left arm as the mirror (negative x) of the right arm.
#
# x_mid is derived from section lengths:
#   Sections 3114-3109 (tip region): L_sek = 5 m
#   Sections 3108-3101 (main deck):  L_sek = 4 m
#   bd_center (at pier):             L_sek = 12 m
#   Sections 3401-3414: right arm, mirroring left arm with positive x.
#
# mass [kg] is taken directly from the Excel table.
 
# Left arm: tip (x = -68) towards pier (x = 0)
_SECTIONS_LEFT = [
    # (section_id,  x_mid [m],  L_sek [m],  mass [kg])
    ("3114",    -65.5,       5,          145713.6),
    ("3113",    -60.5,       5,          153518.4),
    ("3112",    -55.5,       5,          161702.4),
    ("3111",    -50.5,       5,          170270.4),
    ("3110",    -45.5,       5,          179232.0),
    ("3109",    -40.5,       5,          188587.1977),
    ("3108",    -36.0,       4,          158158.0744),
    ("3107",    -32.0,       4,          165204.4763),
    ("3106",    -28.0,       4,          172458.24),
    ("3105",    -24.0,       4,          179919.36),
    ("3104",    -20.0,       4,          184619.52),
    ("3103",    -16.0,       4,          189534.72),
    ("3102",    -12.0,       4,          194664.96),
    ("3101",     -8.0,       4,          200889.6),
]

# Centre section at pier
_SECTION_CENTER = [
    ("3115_bdcenter", 0.0,       12,         1785899.52),
]

# Right arm: pier (x = 0) towards tip (x = +68)
_SECTIONS_RIGHT = [
    ("3401",      8.0,       4,          200889.6),
    ("3402",     12.0,       4,          194664.96),
    ("3403",     16.0,       4,          189534.72),
    ("3404",     20.0,       4,          184619.52),
    ("3405",     24.0,       4,          179919.36),
    ("3406",     28.0,       4,          172458.24),
    ("3407",     32.0,       4,          165204.4763),
    ("3408",     36.0,       4,          158158.0744),
    ("3409",     40.5,       5,          188587.1977),
    ("3410",     45.5,       5,          175811.1),
    ("3411",     50.5,       5,          164023.8),
    ("3412",     55.5,       5,          156001.8),
    ("3413",     60.5,       5,          148315.8),
    ("3414",     65.5,       5,          140961.6),
]

# Full section list ordered left arm -> centre -> right arm
DECK_SECTIONS = _SECTIONS_LEFT + _SECTION_CENTER + _SECTIONS_RIGHT

# Cross-section depth profile D(x) for lock-in zone computation.
# x [m]: midpoint coordinates, same sign convention as FEM model.
# D [m]: section depth at each midpoint (hyperbolic variation, pier to tip).
# Source: FFB_akse3_høyde_kasse.xlsx
DECK_PROFILE_X = np.array([
    -65.5, -60.5, -55.5, -50.5, -45.5, -40.5, -36.0, -32.0,
    -28.0, -24.0, -20.0, -16.0, -12.0,  -8.0,   0.0,
      8.0,  12.0,  16.0,  20.0,  24.0,  28.0,  32.0,  36.0,
     40.5,  45.5,  50.5,  55.5,  60.5,  65.5,
])

DECK_PROFILE_D = np.array([
     5.310,  5.7355,  6.2005,  6.7055,  7.2515,  7.8385,  8.400, 8.930,
     9.487, 10.071, 10.683, 11.323, 11.991, 12.8015, 13.271,
    12.8015, 11.991, 11.323, 10.683, 10.071,  9.487, 8.930, 8.400,  
     7.8385,  7.2515,  6.7055,  6.2005,  5.7355,  5.310,
])


# ==============================================================================
# FUNCTION: compute_m_tilde_from_sections
# ==============================================================================
 
def compute_m_tilde_from_sections(unique_x, phi2_avg, I_r,
                                   m_wagons_kg=87.3e3,
                                   sections=None,
                                   verbose=True):
    """
    Compute the modal equivalent mass per unit length m_tilde [kg/m]
    from the varying mass distribution along the bridge deck.
 
    Method (Strømmen Eq. 6.20, footnote):
        M_n = sum_i  m_i * phi^2(x_mid_i) * L_i     [kg]  (deck section contributions)
              + M_wagon * phi^2(x_tip)              [kg]  (construction wagons at each tip)
        m_tilde = M_n / I_r                         [kg/m]
 
    phi must be normalised so that max|phi| = 1, i.e. phi(x_tip) = 1.
 
    Parameters
    ----------
    unique_x    : (N,) array -- unique x-coordinates along the deck [m], sorted
    phi2_avg    : (N,) array -- average phi^2(x) per unique x (from from_wawi_export)
    I_r         : float [m]  -- I_r = integral(phi^2 dx), computed in from_wawi_export
    m_wagons_kg : float [kg] -- mass of one construction wagon. Default: 87 300 kg.
                               Two wagons are assumed (one per arm); multiplied by 2 internally.
    sections    : list of (name, x_mid, L_sek, mass_kg) -- defaults to DECK_SECTIONS
    verbose     : bool -- print detailed report
 
    Returns
    -------
    m_tilde : float [kg/m]
    M_n     : float [kg]
    """
    if sections is None:
        sections = DECK_SECTIONS

    M_n = 0.0
    contrib_list = []

    # Read through all sections
    for name, x_mid, L_sek, masse_sek in sections:
        # Find nearest unique x-node in the mode shape
        ix = int(np.argmin(np.abs(unique_x - x_mid)))
        phi2_here = float(phi2_avg[ix])
        contrib = masse_sek * phi2_here
        M_n += contrib
        contrib_list.append((name, x_mid, masse_sek, phi2_here, contrib))

    # Two wagons, one per arm; both located at the tip where phi^2 = 1 by normalisation
    phi2_tip   = 1.0
    M_n_wagons = 2.0 * m_wagons_kg * phi2_tip
    M_n       += M_n_wagons
    
    m_tilde = M_n / I_r # [kg/m]

    # Print x_mid, mass, phi for every section
    if verbose:
        print("─" * 60)
        print("compute_m_tilde_from_sections():")
        print(f"  {'Section':<12}  {'x_mid':>8}  {'mass [kg]':>12}  "
              f"{'phi^2':>8}  {'contrib [kg]':>12}")
        for name, x_mid, masse_sek, phi2_here, contrib in contrib_list:
            print(f"  {name:<12}  {x_mid:>8.1f}  {masse_sek:>12.1f}  "
                  f"{phi2_here:>8.4f}  {contrib:>12.1f}")
        print(f"  {'wagons (x2)':<12}  {'+-68':>8}  {2*m_wagons_kg:>12.1f}  "
              f"{phi2_tip:>8.4f}  {M_n_wagons:>12.1f}")
        print(f"  {'─'*60}")
        print(f"  M_n     = {M_n/1e3:.2f} tonnes")
        print(f"  I_r     = {I_r:.4f} m")
        print(f"  m_tilde = {m_tilde:.0f} kg/m")
        print("─" * 60)
 
    return m_tilde, M_n


# ==============================================================================
# CLASS: VIVModel
# ==============================================================================

class VIVModel:
    """
    Single-mode VIV analysis following Strømmen (2014), Chapter 6.
 
    Parameters
    ----------
    phi, x      : (N,) mode shape (normalised to max|phi| = 1) and x-coordinates [m]
    omega_n     : float -- natural angular frequency [rad/s]
    zeta_s      : float -- structural damping ratio [-]
    m           : float -- modal equivalent mass per unit length m_tilde [kg/m].
                           Must be computed via compute_m_tilde_from_sections(),
                           NOT read from WAWI's M_global (which equals diag(omega^2)).
    B, D        : float -- cross-section width and depth [m] (representative section)
    St          : float -- Strouhal number [-]
    sigma_q     : float -- RMS lift force coefficient sigma_v (Table 8.1) [-]
    a           : float -- amplitude limit aL (Table 7.1) [-]
    b           : float -- spectral bandwidth parameter (Table 8.1) [-]
    lambda_     : float -- spatial correlation length normalised by D (from fit_lambda) [-]
    Ka0         : float -- peak aerodynamic damping coefficient K_ae (Table 7.1) [-]
    mode_type   : str   -- 'vertical' or 'torsion'
    phi_target  : float -- mode shape value at response point x_r (default: max|phi| = 1.0)
    rho         : float -- air density [kg/m^3] (default: 1.25)
    Lexp        : tuple (x0, x1) [m] -- lock-in interval. None -> full x-range.
                           Updated by compute_Lexp().
    n_exp, m_exp: int   -- exponents in K_ae curve (Strømmen Ex. 6.4: n=3, m=4)
    """
    def __init__(self, phi, x, omega_n, zeta_s, m, B, D,
                 St, sigma_q, a, b, lambda_, Ka0,
                 mode_type='vertical', phi_target=None, rho=1.25,
                 Lexp=None, n_exp=3, m_exp=4):

        self.phi       = np.asarray(phi, dtype=float)
        self.x         = np.asarray(x,   dtype=float)
        self.omega_n   = float(omega_n)
        self.zeta_s    = float(zeta_s)
        self.m         = float(m)
        self.B         = float(B)
        self.D         = float(D)
        self.rho       = float(rho)
        self.St        = float(St)
        self.sigma_q   = float(sigma_q)
        self.a         = float(a)
        self.b         = float(b)
        self.lambda_   = float(lambda_)
        self.Ka0       = float(Ka0)
        self.mode_type = mode_type
        self.n_exp     = int(n_exp)
        self.m_exp     = int(m_exp)

        # Lock-in interval: default to full bridge length
        if Lexp is None:
            self.Lexp = (float(self.x.min()), float(self.x.max()))
        elif np.isscalar(Lexp):
            self.Lexp = (0.0, float(Lexp))
        else:
            self.Lexp = (float(Lexp[0]), float(Lexp[1]))
 
        # Response point: default to location of maximum mode shape amplitude
        if phi_target is None:
            self.phi_target = float(self.phi[np.argmax(np.abs(self.phi))])
        else:
            self.phi_target = float(phi_target)
 
    # --------------------------------------------------------------------------
    #  CORE AERODYNAMIC FUNCTIONS
    # --------------------------------------------------------------------------

    def V_R(self):
        """Resonance wind speed V_R = fn * D / St  [m/s]."""
        return (self.omega_n / (2*np.pi)) * self.D / self.St
 
    def g_n(self, V):
        """
        Resonance amplification function g_n (Strømmen Eq. 6.93).
        Returns 0 for V <= 0.
        """
        if V <= 0:
            return 0.0
        VR = self.V_R()
        return (V/VR)**1.5 * np.exp(-0.5 * ((1.0 - VR/V) / self.b)**2)

    def Kae(self, V):
        """
        Aerodynamic damping coefficient K_ae(V) (Strømmen Fig. 6.12).
 
        Analytically normalised so that max(K_ae) = Ka0 for any n_exp, m_exp.
        The analytical maximum of f(r) = r^(-n) * exp(-r^(-m)) occurs at
        r* = (m/n)^(1/m).
        """
        if V <= 0:
            return 0.0
        r      = V / self.V_R()                                         # r-value where the curve is largest
        r_star = (self.m_exp / self.n_exp) ** (1.0 / self.m_exp)        # curve-value in the top point
        norm   = r_star**(-self.n_exp) * np.exp(-r_star**(-self.m_exp)) # scaled such as the top = Ka0
        return self.Ka0 * r**(-self.n_exp) * np.exp(-r**(-self.m_exp)) / norm

    # --------------------------------------------------------------------------
    #  MODAL INTEGRALS
    # --------------------------------------------------------------------------
 
    def _integrals(self):
        """
        Compute the two modal integrals used in the response formula:
            I_r = integral_L     phi^2 dx   (full bridge length)
            I_e = integral_Lexp  phi^2 dx   (lock-in zone only)
        """
        phi2 = self.phi**2
        I_r  = float(np.trapz(phi2, self.x))
 
        mask = (self.x >= self.Lexp[0]) & (self.x <= self.Lexp[1])
        I_e  = float(np.trapz(phi2[mask], self.x[mask])) if mask.sum() >= 2 else I_r
        return I_r, I_e
 
    # --------------------------------------------------------------------------
    #  RESPONSE COMPUTATION
    # --------------------------------------------------------------------------

    def sigma_r(self, V, zeta_tot, I_e_override=None):
        """
        Standard deviation of response sigma_r [m] (Strømmen Eq. 6.91/6.92).
 
        Mass-normalised aerodynamic force factor:
            Vertical:  B_fac = rho * B * D^2 / m_tilde
            Torsional: B_fac = rho * (B*D)^2 / m_tilde
        """
        I_r, I_e_default = self._integrals()
        I_e      = I_e_override if I_e_override is not None else I_e_default
        zeta_eff = max(zeta_tot, 1e-6)
 
        A_fac = abs(self.phi_target) / (2**(7/2) * np.pi**(7/4))
        C_fac = self.sigma_q / self.St**2
        D_fac = np.sqrt(self.lambda_ / (self.b * zeta_eff))
        E_fac = np.sqrt(self.D * I_e) / I_r
 
        if self.mode_type == 'vertical':
            B_fac = (self.rho * self.B * self.D**2) / self.m
        else:
            B_fac = (self.rho * (self.B * self.D)**2) / self.m
 
        return A_fac * B_fac * C_fac * D_fac * E_fac * self.g_n(V)

    def zeta_ae(self, V, sigma, I_e_override=None):
        """
        Aerodynamic damping ratio zeta_ae (Strømmen Eq. 6.88).
 
        Vertical:  frac = rho*B^2/(4*m_tilde),   limit term = 1 - (sigma/(a*D))^2
        Torsional: frac = rho*B^4/(4*m_tilde),   limit term = 1 - (sigma/a)^2
 
        The limit term clamps at 0: aerodynamic damping vanishes when the
        response reaches the amplitude limit (sigma = a*D for vertical).
        """
        I_r, I_e_default = self._integrals()
        I_e = I_e_override if I_e_override is not None else I_e_default
 
        if self.mode_type == 'vertical':
            frac = (self.rho * self.B**2) / (4.0 * self.m) # mass normalized aerodynamic factor
            term = 1.0 - (sigma / (self.a * self.D))**2    # self-limiting part
        else:
            frac = (self.rho * self.B**4) / (4.0 * self.m) # mass normalized aerodynamic factor
            term = 1.0 - (sigma / self.a)**2               # self-limiting part
 
        return frac * self.Kae(V) * max(term, 0.0) * (I_e / I_r)
 

    def iterate(self, V, tol=1e-8, max_iter=500, relax=0.5, I_e_override=None):
        """
        Fixed-point iteration: solve (zeta_tot, sigma_r) simultaneously at a given V.
 
        Total damping: zeta_tot = zeta_s - zeta_ae(V, sigma)
        Iteration starts at zeta_tot = zeta_s (zero aerodynamic damping).
        Under-relaxation (relax) is applied for numerical stability.
        
        sigma_r is dependent of zeta_tot
        zeta_tot = zeta_s - zeta_ae and is dependent of sigma_r
        """
        if V <= 0:
            return self.zeta_s, 0.0
 
        # Guess some starting values
        zeta_tot = self.zeta_s  # Assume no aerodynamic damping
        sigma    = 0.0          # Then the response is zero
        for _ in range(max_iter):
            sigma    = self.sigma_r(V, zeta_tot, I_e_override=I_e_override) # Calculate a new sigma_r with the current zeta_tot
            zeta_new = max(self.zeta_s - self.zeta_ae(V, sigma, I_e_override=I_e_override), 1e-6) # Calculate zeta_tot with the new sigma_r
            zeta_upd = (1 - relax)*zeta_tot + relax*zeta_new # uses realxation to get the solution to converge
            if abs(zeta_upd - zeta_tot) < tol: # Convergence check
                return zeta_upd, sigma
            zeta_tot = zeta_upd
        return zeta_tot, sigma

    def compute(self, V_list, I_e_override=None):
        """
        Compute (zeta_tot, sigma_r) for each wind speed in V_list.
        Returns two arrays of the same length as V_list.
        """
        V_list     = np.asarray(V_list, dtype=float)
        zeta_list  = np.empty_like(V_list)
        sigma_list = np.empty_like(V_list)
 
        for i, V in enumerate(V_list):
            zeta_list[i], sigma_list[i] = self.iterate(V, I_e_override=I_e_override)
        return zeta_list, sigma_list

    # --------------------------------------------------------------------------
    #  CO-SPECTRUM AND LAMBDA FITTING
    # --------------------------------------------------------------------------
 
    @staticmethod
    def _co_spectrum(DeltaX, lam, D):
        """
        Reduced co-spectrum for vortex shedding (Strømmen 5.34):
            Co_qz(Dx) = cos(2*Dx / (3*lambda*D)) * exp(-(Dx / (3*lambda*D))^2)
        """
        arg = np.asarray(DeltaX, dtype=float) / (3.0 * lam * D) # normalized seperation length, ΔX scaled by the characteristic correlation length 3λD
        return np.cos(2.0 * arg) * np.exp(-arg**2)
 
    @staticmethod
    def fit_lambda(DeltaL, rho_meas, D_ref, lam_bounds=(0.5, 8.0)):
        """
        Fit the spatial correlation length lambda from measured correlation values
        (Table 8.2 from the wind tunnel test report, H6.0, wind from north).
        Lambda is the only unknopwn parameter in the co-spectrum
 
        Parameters
        ----------
        DeltaL   : array [m]  -- separation distances
        rho_meas : array [-]  -- measured correlation coefficients
        D_ref    : float [m]  -- section depth used in the wind tunnel test
 
        Returns
        -------
        lam : float     -- fitted lambda [-]
        LVS : float [m] -- integral length scale of vortex shedding
        """
        DeltaL   = np.asarray(DeltaL,   dtype=float)
        rho_meas = np.asarray(rho_meas, dtype=float)
 
        # Define the residual function
        def _resid(lam): # Uses RMS to find the best fitted lambda based on the measurements
            return float(np.sum((VIVModel._co_spectrum(DeltaL, lam, D_ref) - rho_meas)**2))
 
        res = minimize_scalar(_resid, bounds=lam_bounds, method='bounded') # Minimize the residual
        lam = res.x # Optimal lambda value
 
        # Integral length scale: integrate co-spectrum from 0 to far field
        LVS, _ = quad(
            lambda dx: VIVModel._co_spectrum(dx, lam, D_ref),
            0, 200 * lam * D_ref
        )
 
        print("─" * 50)
        print(f"fit_lambda(): lambda = {lam:.3f}  (D_ref = {D_ref:.1f} m)")
        print(f"  L_VS = {LVS:.1f} m  (integral length scale of vortices)")
        print(f"  Residual norm: {np.sqrt(res.fun):.5f}")
        print(f"{'dL [m]':>8}  {'rho_meas':>8}  {'rho_model':>10}")
        for dl, r in zip(DeltaL, rho_meas):
            print(f"{dl:8.1f}  {r:8.3f}  "
                  f"{VIVModel._co_spectrum(dl, lam, D_ref):10.4f}")
        print("─" * 50)
        return lam, LVS
 
    # --------------------------------------------------------------------------
    #  LOCK-IN ZONE (L_exp)
    # --------------------------------------------------------------------------
 
    def compute_Lexp(self, x_profile, D_profile, V=None, verbose=True):
        """
        Compute L_exp from the lock-in condition and update self.Lexp.
 
        Lock-in occurs where: D_min(V) <= D(x) <= D_max(V)
            D_min/max = St * V / fn * (1 -/+ b)
 
        Because D(x) varies hyperbolically (large at pier, small at tip),
        the lock-in zone is a contiguous region near the tip for typical V near V_R.
 
        Parameters
        ----------
        x_profile : array [m] -- x-coordinates of D(x) profile, same system as self.x.
                                  Must cover the full bridge (both arms).
        D_profile : array [m] -- section depth D(x) corresponding to x_profile.
        V         : float [m/s] -- wind speed. Defaults to self.V_R().
        verbose   : bool
 
        Updates self.Lexp to the longest continuous lock-in interval found.
        Returns (interval_tuple, L_exp_length).
        """
        if V is None:
            V = self.V_R()
 
        fn    = self.omega_n / (2 * np.pi)
        
        # Define the lock-in interval D, from Strouhal definition
        D_min = self.St * V / fn * (1.0 - self.b) # b is the band width
        D_max = self.St * V / fn * (1.0 + self.b)
 
        # Interpolate D(x) onto the mode shape x-coordinates
        D_at_x    = np.interp(self.x, x_profile, D_profile,
                              left=D_profile[0], right=D_profile[-1])
        
        # Find lock-in point
        in_lockin = (D_at_x >= D_min) & (D_at_x <= D_max)
 
        # Identify contiguous lock-in blocks
        intervals = []
        in_block  = False
        for i, flag in enumerate(in_lockin):
            if flag and not in_block:
                x_start  = float(self.x[i])
                in_block = True
            elif not flag and in_block:
                intervals.append((x_start, float(self.x[i - 1])))
                in_block = False
        if in_block:
            intervals.append((x_start, float(self.x[-1])))
 
        if verbose:
            print("─" * 50)
            print(f"compute_Lexp(): V = {V:.2f} m/s  (V_R = {self.V_R():.2f} m/s)")
            print(f"  fn = {fn:.4f} Hz,  St = {self.St:.3f},  b = {self.b:.2f}")
            print(f"  Lock-in D-interval: [{D_min:.2f}, {D_max:.2f}] m")
 
        if not intervals:
            if verbose:
                print("  WARNING: No lock-in zones found -- Lexp unchanged.")
                print("─" * 50)
            return None, 0.0
 
        # Use the longest continuous lock-in interval
        best  = max(intervals, key=lambda iv: iv[1] - iv[0])
        L_exp = best[1] - best[0]
        self.Lexp = best
 
        if verbose:
            print(f"  All lock-in intervals: {intervals}")
            print(f"  Selected Lexp = ({best[0]:.1f}, {best[1]:.1f}) m  "
                  f"->  L_exp = {L_exp:.1f} m")
            I_r, I_e = self._integrals()
            print(f"  I_e/I_r = {I_e/I_r:.3f}  "
                  f"(I_e={I_e:.2f} m, I_r={I_r:.2f} m)")

            # Validity check: Eq. 6.91 requires L_VS << L_exp
            L_VS  = self.lambda_ * self.D
            ratio = L_VS / L_exp if L_exp > 0 else np.inf
            print(f"  L_VS  = {L_VS:.1f} m  "
                  f"(lambda * D = {self.lambda_:.2f} * {self.D:.2f} m)")
            print(f"  L_VS / L_exp = {ratio:.3f}")
            if ratio > 0.5:
                print("  WARNING: L_VS is not << L_exp "
                      "-- Eq. 6.91 simplification may not hold.")
            else:
                print("  OK: L_VS << L_exp "
                      "-- Eq. 6.91 factorisation is valid.")
            print("─" * 50)   # ← skillestreken avslutter hele blokken

        return best, L_exp

    # --------------------------------------------------------------------------
    #  FACTORY METHODS: BUILD FROM JSON / WAWI EXPORT / ANALYTIC
    # --------------------------------------------------------------------------

    @staticmethod
    def load_section(json_path, section_key):
        """
        Read section parameters from viv_parameters.json.
 
        Returns a dict with keys: B, D, St, sigma_q, a, b, lambda_, Ka0, name.
        Raises ValueError if aL/Ka is None (sections with D < 6 m are not valid
        for Strømmen Approach 2 -- combined VIV+galloping regime).
        """
        with open(json_path, 'r', encoding='utf-8') as f:
            data = json.load(f)
 
        if section_key not in data:
            raise KeyError(
                f"{section_key!r} not found. "
                f"Available: {[k for k in data if not k.startswith('_')]}"
            )
 
        p = data[section_key]
 
        if p.get('aL') is None or p.get('Ka') is None:
            raise ValueError(
                f"{section_key}: aL/Ka is null (D < 6 m, combined VIV+galloping regime). "
                "Choose a section with D >= 6 m, or supply values manually."
            )
 
        return dict(
            B       = p['B_mm'],
            D       = p['D_mm'],
            St      = p['St'],
            sigma_q = p['sigmav'],
            a       = p['aL'],
            b       = p['b'],
            lambda_ = p.get('lambda', 1.2),
            Ka0     = p['Ka'],
            name    = section_key,
        )

    @classmethod
    def from_wawi_export(cls, folder, direction='y', mode_ix=0,
                         m_tilde=None, **kwargs):
        """
        Build a VIVModel from files exported by export_wawi_model_to_txt().
 
        Expected files in folder/:
            phi_u{direction}_deck.txt  -- mode shape [mm/sqrt(tonne)]
            phi_uy_deck.txt            -- vertical mode shape (used for normalisation)
            x_deck_m.txt               -- x-coordinates [m] (may contain duplicates)
            omega_n.txt                -- natural angular frequencies [rad/s]
 
        NOTE on m_tilde:
            M_global.txt from WAWI contains diag(omega^2), NOT physical mass.
            Use compute_m_tilde_from_sections() to compute the correct m_tilde
            and pass the result here as the m_tilde argument.
 
        Parameters
        ----------
        folder    : str   -- path to export directory
        direction : str   -- 'x', 'y' or 'z' (default: 'y' = vertical)
        mode_ix   : int   -- mode index (0-based), default: 0
        m_tilde   : float [kg/m] -- modal equivalent mass (REQUIRED).
                    Use compute_m_tilde_from_sections() to obtain this.
        **kwargs  : additional VIVModel parameters (zeta_s, B, D, St, etc.)
 
        Returns
        -------
        (model, unique_x, phi2_avg, I_r)
            The three extra outputs are needed to call
            compute_m_tilde_from_sections() if m_tilde has not yet been computed.
        """
        if m_tilde is None:
            raise ValueError(
                "m_tilde must be provided explicitly. "
                "Use compute_m_tilde_from_sections(unique_x, phi2_avg, I_r) "
                "to compute the correct value from the section mass table."
            )
 
        sep = "\\" if "\\" in folder else "/"
 
        # Load raw text files
        phi_raw     = np.loadtxt(f"{folder}{sep}phi_u{direction}_deck.txt")
        phi_uy_raw  = np.loadtxt(f"{folder}{sep}phi_uy_deck.txt")
        x_deck      = np.loadtxt(f"{folder}{sep}x_deck_m.txt")
        omega_n_all = np.atleast_1d(np.loadtxt(f"{folder}{sep}omega_n.txt"))
        omega_n     = float(omega_n_all[mode_ix])
 
        # Extract the correct mode column
        phi_raw    = phi_raw    if phi_raw.ndim    == 1 else phi_raw[:,    mode_ix]
        phi_uy_col = phi_uy_raw if phi_uy_raw.ndim == 1 else phi_uy_raw[:, mode_ix]
 
        # Normalise: max|phi_uy| = 1 (vertical component sets the scale)
        phi_max_uy = float(np.max(np.abs(phi_uy_col)))
        phi_norm   = phi_raw / phi_max_uy
 
        # Sort by x and average duplicate coordinates (two nodes per cross-section)
        order    = np.argsort(x_deck)
        x_s      = x_deck[order]
        phi_s    = phi_norm[order]
 
        unique_x, inv = np.unique(x_s, return_inverse=True)
        phi2_avg = np.array([np.mean(phi_s[inv == i]**2)
                             for i in range(len(unique_x))])
        phi_avg  = np.array([np.mean(phi_s[inv == i])
                             for i in range(len(unique_x))])
        I_r      = float(np.trapz(phi2_avg, unique_x))
 
        fn = omega_n / (2 * np.pi)
        print(f"from_wawi_export(): direction='{direction}', mode_ix={mode_ix}, "
              f"fn={fn:.4f} Hz")
        print(f"  phi_max_uy = {phi_max_uy:.4e} mm/sqrt(tonne)")
        print(f"  n_unique_x = {len(unique_x)}  (of {len(x_deck)} total nodes)")
        print(f"  I_r        = {I_r:.4f} m")
        print(f"  m_tilde    = {m_tilde:.0f} kg/m  (from compute_m_tilde_from_sections)")
 
        # Build model
        model = cls(phi=phi_avg, x=unique_x,
                    omega_n=omega_n, m=float(m_tilde),
                    **kwargs)
 
        return model, unique_x, phi2_avg, I_r

    @classmethod
    def from_analytic(cls, L, n_modes_sin=1, omega_n=None, m=None, **kwargs):
        """
        Build a VIVModel with an analytic sinusoidal mode shape.
 
        Used to reproduce Strømmen Example 6.4.
 
        Parameters
        ----------
        L           : float [m] -- bridge span
        n_modes_sin : int       -- mode number; phi = sin(n * pi * x / L)
        omega_n     : float [rad/s]
        m           : float [kg/m] -- mass per unit length (m_tilde)
        **kwargs    : additional VIVModel parameters
        """
        if omega_n is None:
            raise ValueError("omega_n must be provided for from_analytic()")
        if m is None:
            raise ValueError("m (mass per unit length [kg/m]) must be provided for from_analytic()")
 
        x   = np.linspace(0.0, L, max(501, int(L * 2 + 1))) # make x_vector
        phi = np.sin(n_modes_sin * np.pi * x / L)           # make the mode shape
        I_r = float(np.trapz(phi**2, x))
 
        print(f"from_analytic(): L={L:.0f} m, n={n_modes_sin}, "
              f"fn={omega_n/(2*np.pi):.4f} Hz")
        print(f"  I_r = {I_r:.2f} m  (= L/2 = {L/2:.1f} m for sine)")
        print(f"  m   = {m:.0f} kg/m")
        print(f"  V_R = {(omega_n/(2*np.pi)) * kwargs.get('D',1.0) / kwargs.get('St',0.1):.2f} m/s")
 
        return cls(phi=phi, x=x, omega_n=omega_n, m=m, **kwargs)
