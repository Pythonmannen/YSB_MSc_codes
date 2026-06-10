"""
YSB_CQSFy.py
============
Computes the quasi-steady transverse force coefficient C_QS_Fy(alpha) for
all YSB deck sections, based on wind tunnel data from Annex A1 of the
Sandsfjord Bridge Wind Tunnel Test Report (Svend Ole Hansen, 2012).

Data used: LOW turbulence, WIND FROM NORTH, NO edge beams/railings.
  A1.14 -> H = 3.5 m
  A1.16 -> H = 4.0 m
  A1.18 -> H = 5.0 m
  A1.20 -> H = 6.0 m
  A1.21 -> H = 8.0 m 
  A1.24 -> H = 12.0 m

Formula (Mannini et al. 2018, Eq. 6 / Chen et al. 2021, Eq. 25):
    C_QS_Fy(alpha) = -1/cos(alpha) * [CL(alpha) + CD(alpha)*tan(alpha)]

Den Hartog criterion:
    A1 = dC_QS_Fy/dalpha |_{alpha=0}  > 0  =>  galloping possible
"""

import numpy as np
from scipy.interpolate import CubicSpline
import json

# ==============================================================================
# 1. RAW WIND TUNNEL DATA  (Annex A1, low turbulence, wind from north)
# ==============================================================================
# Each entry: alpha [deg], CD [-], CL [-]
# Sign convention from report: CL positive upward, CD positive in flow direction.
# Without end beams and railings (construction phase)

ANNEX_A1 = {
    3.5: {  # A1.14 — H3.5, Low turbulence, North
        "alpha_deg": np.array([-10.0, -7.0, -4.0, -2.0, -1.0,  0.0,
                                  1.0,  2.0,  4.0,  7.0,  9.9]),
        "CD":        np.array([ 1.305, 1.209, 1.148, 1.143, 1.154, 1.160,
                                 1.172, 1.175, 1.197, 1.262, 1.393]),
        "CL":        np.array([ 0.088, 0.254, 0.385, 0.393, 0.370, 0.340,
                                 0.301, 0.256, 0.168, 0.112, 0.170]),
    },
    4.0: {  # A1.16 — H4.0, Low turbulence, North
        "alpha_deg": np.array([-10.1, -6.9, -3.9, -2.1, -1.0,  0.0,
                                  0.9,  1.8,  4.0,  6.9, 10.0]),
        "CD":        np.array([ 1.254, 1.178, 1.177, 1.206, 1.229, 1.238,
                                 1.252, 1.257, 1.260, 1.275, 1.370]),
        "CL":        np.array([ 0.227, 0.398, 0.477, 0.439, 0.396, 0.346,
                                 0.298, 0.243, 0.125, 0.040, 0.081]),
    },
    5.0: {  # A1.18 — H5.0, Low turbulence, North
        "alpha_deg": np.array([-10.1, -7.1, -3.9, -1.9, -1.0,  0.0,
                                  1.0,  2.0,  3.9,  7.0, 10.2]),
        "CD":        np.array([ 1.195, 1.174, 1.241, 1.299, 1.324, 1.347,
                                 1.365, 1.366, 1.362, 1.324, 1.314]),
        "CL":        np.array([ 0.410, 0.522, 0.501, 0.424, 0.381, 0.334,
                                 0.283, 0.230, 0.123, -0.025, -0.067]),
    },
    6.0: {  # A1.20 — H6.0, Low turbulence, North
        "alpha_deg": np.array([-10.0, -7.0, -4.0, -2.0, -1.0,  0.0,
                                  0.8,  1.9,  3.9,  6.9, 10.0]),
        "CD":        np.array([ 1.231, 1.284, 1.383, 1.432, 1.451, 1.470,
                                 1.481, 1.492, 1.479, 1.428, 1.366]),
        "CL":        np.array([ 0.582, 0.583, 0.464, 0.375, 0.328, 0.289,
                                 0.248, 0.205, 0.106, -0.045, -0.159]),
    },
    8.0: {  # A1.22 — H8.0, Low turbulence
        "alpha_deg": np.array([-9.9, -6.8, -3.8, -1.9, -1.0,  0.2,
                                  1.2,  1.9,  3.9,  7.1, 10.0]),
        "CD":        np.array([ 1.315, 1.425, 1.518, 1.550, 1.558, 1.559,
                                 1.576, 1.588, 1.592, 1.581, 1.544]),
        "CL":        np.array([ 0.700, 0.574, 0.434, 0.359, 0.326, 0.286,
                                 0.260, 0.236, 0.176, 0.058, -0.094]),
    },
    12.0: {  # A1.24 — H12.0, Low turbulence, North
        "alpha_deg": np.array([-10.1, -7.0, -4.0, -2.0, -0.9, -0.1,
                                  1.1,  2.0,  3.9,  7.1, 10.0]),
        "CD":        np.array([ 1.460, 1.513, 1.557, 1.573, 1.587, 1.594,
                                 1.602, 1.612, 1.627, 1.644, 1.655]),
        "CL":        np.array([ 0.725, 0.587, 0.456, 0.369, 0.329, 0.291,
                                 0.246, 0.212, 0.137, 0.017, -0.099]),
    },
}

# Tested section heights [m]
H_TEST = np.array([3.5, 4.0, 5.0, 6.0, 8.0, 12.0])


# ==============================================================================
# 2. COMPUTE C_QS_Fy
# ==============================================================================

def compute_CQSFy(alpha_deg, CL, CD):
    """
    Compute quasi-steady transverse force coefficient.
    Formula: C_QS_Fy = -1/cos(alpha) * [CL + CD*tan(alpha)], sec(alpha) = 1/cos(alpha)
    Source: Mannini et al. (2018) Eq. 6, Chen et al. (2021) Eq. 25.

    Parameters
    ----------
    alpha_deg : array [deg]
    CL        : array [-], lift coefficient (positive upward)
    CD        : array [-], drag coefficient (positive in flow direction)

    Returns
    -------
    CQSFy : array [-]
    """
    alpha_rad = np.deg2rad(alpha_deg) # degrees to radians
    return -1.0 / np.cos(alpha_rad) * (CL + CD * np.tan(alpha_rad))


def get_CQSFy_spline_for_height(D_m):
    """
    Build a CubicSpline for C_QS_Fy(alpha) at an arbitrary section height D_m,
    by interpolating CL and CD separately across the tested heights, then
    computing C_QS_Fy from the interpolated values.

    Interpolation strategy:
      - For each alpha point in the common alpha grid, interpolate CL and CD
        over H_TEST using linear interpolation in D.
      - Then compute C_QS_Fy from the interpolated CL and CD.
      - Fit a CubicSpline to the result.

    Parameters
    ----------
    D_m : float  — section depth [m]

    Returns
    -------
    spline : CubicSpline object, callable as spline(alpha_rad)
    """
    # Common fine alpha grid for evaluation [deg]
    alpha_common = np.linspace(-10.0, 10.0, 500)
    alpha_rad_common = np.deg2rad(alpha_common)

    CL_interp = np.zeros(len(alpha_common))
    CD_interp = np.zeros(len(alpha_common))

    for j, alpha in enumerate(alpha_common):
        CL_at_H = []
        CD_at_H = []
        for H in H_TEST:
            data = ANNEX_A1[H]
            CL_at_H.append(float(np.interp(alpha, data["alpha_deg"], data["CL"])))
            CD_at_H.append(float(np.interp(alpha, data["alpha_deg"], data["CD"])))

        # Clamp D_m to the tested range to avoid extrapolation errors
        D_clamp = np.clip(D_m, H_TEST[0], H_TEST[-1])
        CL_interp[j] = np.interp(D_clamp, H_TEST, CL_at_H)
        CD_interp[j] = np.interp(D_clamp, H_TEST, CD_at_H)

    CQSFy = compute_CQSFy(alpha_common, CL_interp, CD_interp)

    # Fit cubic spline in alpha [rad]
    spline = CubicSpline(alpha_rad_common, CQSFy)
    return spline


def compute_A1(spline):
    """
    Compute Den Hartog galloping factor A1 = dC_QS_Fy/dalpha at alpha=0.
    Uses the spline derivative for accuracy. 
    The function evaluates the first derivative of the spline curve at the point α = 0.

    A1 > 0  =>  aerodynamic damping is negative  =>  galloping possible.

    Parameters
    ----------
    spline : CubicSpline object

    Returns
    -------
    A1 : float [-]
    """
    return float(spline(0.0, 1))   # first derivative at alpha=0


# ==============================================================================
# 3. YSB SECTION DATA
# ==============================================================================

YSB_SECTIONS = [
    # (section_id, x_mid [m], L_sek [m], mass [kg], D [m])
    ("3114",  -65.5, 5,  145713.6,   5.310),
    ("3113",  -60.5, 5,  153518.4,   5.7355),
    ("3112",  -55.5, 5,  161702.4,   6.2005),
    ("3111",  -50.5, 5,  170270.4,   6.7055),
    ("3110",  -45.5, 5,  179232.0,   7.2515),
    ("3109",  -40.5, 5,  188587.1977,   7.8385),
    ("3108",  -36.0, 4,  158158.0744,   8.400),
    ("3107",  -32.0, 4,  165204.4763,   8.930),
    ("3106",  -28.0, 4,  172458.2400,   9.487),
    ("3105",  -24.0, 4,  179919.3600,  10.071),
    ("3104",  -20.0, 4,  184619.52,  10.683),
    ("3103",  -16.0, 4,  189534.7200,  11.323),
    ("3102",  -12.0, 4,  194664.9600,  11.991),
    ("3101",   -8.0, 4,  200889.6,  12.8015),
    ("3115",    0.0, 12, 1785899.52, 13.271),
    ("3401",    8.0, 4,  200889.6,  12.802),
    ("3402",   12.0, 4,  194664.9600,  11.991),
    ("3403",   16.0, 4,  189534.7200,  11.323),
    ("3404",   20.0, 4,  184619.52,  10.683),
    ("3405",   24.0, 4,  179919.3600,  10.071),
    ("3406",   28.0, 4,  172458.24,   9.487),
    ("3407",   32.0, 4,  165204.4763,   8.930),
    ("3408",   36.0, 4,  158158.0744,   8.400),
    ("3409",   40.5, 5,  188587.1977,   7.8385),
    ("3410",   45.5, 5,  175811.1,   7.2515),
    ("3411",   50.5, 5,  164023.8,   6.7055),
    ("3412",   55.5, 5,  156001.8,   6.2005),
    ("3413",   60.5, 5,  148315.8,   5.7355),
    ("3414",   65.5, 5,  140961.6,   5.310),
]

XI   = 0.008   # structural damping ratio [-]
RHO  = 1.25    # air density [kg/m³]
B    = 7.0     # m

# ==============================================================================
# 3b. MODAL INPUT FOR CORRECT SCRUTON NUMBER
# ==============================================================================
# phi_deck  : (n_wo, n_modes)  mass-normalised mode shapes at the 30 active
#             deck nodes [mm / sqrt(tonne)], from Abaqus via HangerFEM
# x_wo_mm   : (n_wo,)  x-coordinates of the 30 active deck nodes [mm]
# elem_len  : (n_wo,)  tributary length per node [mm]
# mode_idx  : int      0-based index of the mode used for Sc (e.g. 1 = mode 2)
#
# These must be passed in from HangerFEM — set to None to fall back to
# local-mass approximation with a printed warning.

phi_deck_ext  = None   # set externally before calling compute_Sc_modal()
x_wo_ext      = None
elem_len_ext  = None
mode_idx_ext  = None   # 0-based


def compute_me(phi_y, m_per_L, dx):
    """
    Modal equivalent mass per unit length  (EN 1991-1-4 Annex F.4, Eq. F.14).

        m_e = integral( m(s) * phi^2(s) ds ) / integral( phi^2(s) ds )

    Parameters
    ----------
    phi_y   : (n,)  mode-shape values at the n active deck nodes
                    Units: any consistent unit [e.g. mm / sqrt(tonne)]
                    NOTE: phi^2 appears in both numerator and denominator,
                    so the unit of phi cancels completely.
    m_per_L : (n,)  mass per unit length at the same nodes [kg/m]
    dx      : (n,)  tributary length per node  [m]
                    (same unit as used in m_per_L, i.e. metres here)

    Returns
    -------
    m_e : float  modal equivalent mass per unit length [kg/m]

    Source
    ------
    EN 1991-1-4:2005+A1:2010, Annex F.4, Expression (F.14)
    Hansen (2007), "Vortex-induced vibrations", Eq. (4)-(5)
    """
    phi2   = phi_y ** 2                              # phi^2 at each node
    num    = np.sum(m_per_L * phi2 * dx)             # kg/m * [-] * m  →  kg
    denom  = np.sum(phi2 * dx)                       # [-] * m          →  m
    m_e    = num / denom                             # kg/m
    return m_e


# ==============================================================================
# 4a. EXPORT — splines and A1 per section (Sc is calculated in HangerFEM)
# ==============================================================================
# HangerFEM calls eval_CQS(ydot, U) at each timestep.
# We export a dict of {D_m: (alpha_rad_array, CQSFy_array)} for all YSB sections.

# ── Taichi-kompatibel eksport ─────────────────────────────────────────────
# Felles alpha-grid [rad] — samme for alle noder
N_ALPHA = 200
alpha_ti_deg = np.linspace(-10.0, 10.0, N_ALPHA)
alpha_ti_rad = np.deg2rad(alpha_ti_deg)


# ==============================================================================
# 4b. TAICHI-COMPATIBLE EXPORT — flat 2D-table for direct use in Taichi kernels
# ==============================================================================
def build_cqsfy_table(d_per_node: np.ndarray) -> dict:
    """
    Build Taichi-compatible lookup table for CQSFy.

    Parameters
    ----------
    d_per_node : (n_nodes,) array  — box height per deck node [m]
                                     in the same order as HangerFEM uses (sorted by x).

    Returns
    -------
    dict med:
        'alpha_rad' : (N_ALPHA,) common alpha-grid [rad]
        'cqsfy_table' : (n_nodes, N_ALPHA) CQSFy-values for each node and alpha
        'cqsfy0'      : (n_nodes,) CQSFy at alpha=0 (reference value for galloping)
    """
    n_nodes = len(d_per_node)
    cqsfy_table = np.zeros((n_nodes, N_ALPHA), dtype=np.float64)
    cqsfy0 = np.zeros(n_nodes, dtype=np.float64)

    for i, D_m in enumerate(d_per_node):
        spline = get_CQSFy_spline_for_height(D_m)
        cqsfy_table[i, :] = spline(alpha_ti_rad)
        cqsfy0[i] = float(spline(0.0))

    return {
        'alpha_rad':    alpha_ti_rad.tolist(),
        'cqsfy_table':  cqsfy_table.tolist(),
        'cqsfy0':       cqsfy0.tolist(),
        'n_nodes':      int(n_nodes),
        'n_alpha':      int(N_ALPHA),
    }
    
    
if __name__ == "__main__": # Only run when executed directly, not when imported as a module
    export = {}
    for sec_id, x_mid, L_sek, mass_kg, D in YSB_SECTIONS:
        spline = get_CQSFy_spline_for_height(D)
        A1     = compute_A1(spline)
        export[sec_id] = {
            "D_m":       D,
            "x_mid_m":   x_mid,
            "A1":        round(A1, 4),
            "alpha_deg": alpha_ti_deg.tolist(),
            "CQSFy":     spline(alpha_ti_rad).tolist(),
        }    

    with open(r"C:\Users\Lenovo\Documents\Programmering master\YSB\YSB_Wake_Oscillator\Taichi_HangerFEM\YSB_CQSFy_taichi.json", "w") as f:
        json.dump(export, f, indent=2)
    print("Saved: YSB_CQSFy.json")
