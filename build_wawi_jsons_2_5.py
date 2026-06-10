#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
build_wawi_jsons_2_5.py
=======================
Run as REGULAR Python 3 (outside Abaqus) after running
Abaqus_data_export_2_5.py inside Abaqus.
 
PURPOSE
-------
Converts the raw Abaqus export files into five JSON files
that WAWI and the separate VIV code can read directly.
 
INPUT FILES
-----------
  element_raw.json  -- nodes, elements, coarse section assignments  (from Abaqus export)
  modal_raw.json    -- frequencies, modal mass, mode shapes, SF/SM  (from Abaqus export)
  *.inp             -- Abaqus input file (for cross-section properties and deck elsets)
 
OUTPUT FILES
------------
  element.json        -- topology + cross-section properties + section_assignment (WAWI format)
  orientations.json   -- local beam axes per section group (e3 for deck, e2 for columns)
  aero_sections.json  -- B, D, Cd, Cl, Cm and their derivatives per section (WAWI format)
  modal.json          -- omega_n, modal mass, mode shapes (phi), girder_forces (WAWI format)
  viv_parameters.json -- St, Cc, Ka, aL, SMD per deck section (for the VIV code, NOT for WAWI)
 
UNIT SYSTEM  (tonne-mm-s throughout -- no SI conversion)
-----------
  Coordinates:  mm        E-modulus: tonne/mm/s^2 (= MPa)
  Area:         mm^2      Inertia:   mm^4
  Mass/length:  tonne/mm  rho_air in Windstate: 1.25e-12 tonne/mm^3
  B, D:         mm        phi from Abaqus: mm/sqrt(tonne)
  WAWI sigma output: mm
 
AERODYNAMIC COEFFICIENTS -- SOURCE AND CHOICE
---------------------------------------------
  Source:  Sandsfjord Bridge Wind Tunnel Test Report (Svend Ole Hansen, 2012), Table 5.1
           Without edge beams and railings (construction phase, marked '-')
  Angle:   alpha = 0 deg (largest value in the +/-2 deg interval is shown)
  CL:      Positive value used where two values are given (e.g. -0.09/0.39 -> 0.39)
           Reason: upward lift is conservative for vertical vibrations (buffeting analysis)
  dCL:     Most negative slope used (conservative for galloping assessment)
  Bounds:  D clipped to [3500, 12000] mm -- no extrapolation beyond test range
 
VIV PARAMETERS -- SOURCE
------------------------
  Strouhal number:  Table 8.1 (pressure model 1:75), north direction (conservative)
  Cc, Ka, aL:       Table 7.1 (section model), H6.0 only
                    For other heights: linearly interpolated (limited basis)
  SMD (FS):         Table 7.3, uncracked concrete (5% LD)
  Note D < 6 m:     Combined VIV+galloping -- Eurocode Approach 2 not directly applicable
"""

import json
import re
import numpy as np
from collections import Counter

# ══════════════════════════════════════════════════════════════════════════════
# SETTINGS — UPDATE THESE PATHS BEFORE RUNNING
# ══════════════════════════════════════════════════════════════════════════════

RAW_ELEMENT_JSON = r"C:\Users\Lenovo\Documents\Programmering master\YSB\AbaqustoWAWI\Exctracted_files\element_raw.json"
RAW_MODAL_JSON   = r"C:\Users\Lenovo\Documents\Programmering master\YSB\AbaqustoWAWI\Exctracted_files\modal_raw.json"
INP_FILE         = r"C:\Users\Lenovo\Documents\Programmering master\YSB\AbaqustoWAWI\Abaqus_analyse_og_jsons_filkjøring\2605_FINISHED.inp"

OUT_ELEMENT      = r"C:\Users\Lenovo\Documents\Programmering master\YSB\YSB_Buffeting\JSON_YSB_buffeting\element.json"
OUT_ORIENTATIONS = r"C:\Users\Lenovo\Documents\Programmering master\YSB\YSB_Buffeting\JSON_YSB_buffeting\orientations.json"
OUT_AERO         = r"C:\Users\Lenovo\Documents\Programmering master\YSB\YSB_Buffeting\JSON_YSB_buffeting\aero_sections.json"
OUT_MODAL        = r"C:\Users\Lenovo\Documents\Programmering master\YSB\YSB_Buffeting\JSON_YSB_buffeting\modal.json"
OUT_VIV          = r"C:\Users\Lenovo\Documents\Programmering master\YSB\YSB_Buffeting\JSON_YSB_buffeting\viv_parameters.json"

# Material properties (tonne-mm-s)
E_PA  = 38000.0   # [MPa]       38 GPa concrete
NU    = 0.2       # [-]         Poisson's ratio
RHO   = 2.4e-9    # [tonne/mm3] 2400 kg/m3 reinforced concrete

# Bridge deck -- constant width along the span
DECK_B = 7000.0  # [mm]

# Cross-section depth D [mm] per deck section -- average height from drawings
# Left arm: section_3101 (near pier) -> section_3114 (tip)
# Right arm: section_3401 (near pier) -> section_3414 (tip)
DECK_D = {
    "bdfull_3115_bdcenter": 13271.0,
    "bdfull_3101": 12801.5, "bdfull_3102": 11991.0,  "bdfull_3103": 11323.0,
    "bdfull_3104": 10683.0,  "bdfull_3105": 10071.0,  "bdfull_3106":  9487.0,
    "bdfull_3107":  8930.0,  "bdfull_3108":  8400.0,  "bdfull_3109":  7838.5,
    "bdfull_3110":  7251.5, "bdfull_3111":  6705.5, "bdfull_3112":  6200.5,
    "bdfull_3113":  5735.5, "bdfull_3114":  5310.0,
    "bdfull_3401": 12801.5, "bdfull_3402": 11991.0,  "bdfull_3403": 11323.0,
    "bdfull_3404": 10683.0,  "bdfull_3405": 10071.0,  "bdfull_3406":  9487.0,
    "bdfull_3407":  8930.0,  "bdfull_3408":  8400.0,  "bdfull_3409":  7838.5,
    "bdfull_3410":  7251.5, "bdfull_3411":  6705.5, "bdfull_3412":  6200.5,
    "bdfull_3413":  5735.5, "bdfull_3414":  5310.0,
}

# Column aerodynamics (rectangular 7500 x 1500 mm)
# Cl = 0 and Cm = 0 because columns are not the primary aerodynamic surface
COL_B=7500.0; COL_D=1500.0; COL_CD=0.8; COL_DCD=0.0; COL_CL=0.0; COL_DCL=0.0; COL_CM=0.0; COL_DCM=0.0

# foundation aerodynamics (approximately square cross-section)
FOUND_B=6499.5; FOUND_D=6499.5

# ==============================================================================
# AERODYNAMIC INTERPOLATION TABLES  (Table 5.1, construction phase)
# ==============================================================================
# Six test sections from the wind tunnel report: H3.5, H4.0, H5.0, H6.0, H8.0, H12.0
# Linear interpolation is used for intermediate depths D.
# D is clipped to [3500, 12000] mm -- no extrapolation outside the test range.
#
# CL choice:  positive value (upward lift) -- conservative for vertical vibrations
# dCL choice: most negative slope -- conservative for galloping (Den Hartog criterion)

_AERO_H    = np.array([ 3500., 4000., 5000., 6000., 8000., 12000.])
_AERO_CD   = np.array([ 1.18,  1.26,   1.37,   1.49,   1.59,   1.61 ])
_AERO_CL   = np.array([ 0.39,  0.44,   0.46,   0.45,   0.51,   0.61 ])  
_AERO_DCL  = np.array([-2.563,-3.242, -3.119, -2.627, -2.287, -3.362])  
_AERO_CM   = np.array([ 0.13,  0.13,   0.10,  -0.04,  -0.25,   0.28 ])
_AERO_DCM  = np.array([-0.628,-0.612, -0.482, -0.491, -0.613, -0.504])


def aero_from_D(D):
    """Linearly interpolate aerodynamic coefficients for deck depth D [mm]."""
    D_clip = float(np.clip(D, _AERO_H[0], _AERO_H[-1]))
    return {
        "Cd":  round(float(np.interp(D_clip, _AERO_H, _AERO_CD)),  4),
        "dCd": 0.0,   # not available in report -- set to zero
        "Cl":  round(float(np.interp(D_clip, _AERO_H, _AERO_CL)),  4),
        "dCl": round(float(np.interp(D_clip, _AERO_H, _AERO_DCL)), 4),
        "Cm":  round(float(np.interp(D_clip, _AERO_H, _AERO_CM)),  4),
        "dCm": round(float(np.interp(D_clip, _AERO_H, _AERO_DCM)), 4),
    }

# Fig. 22 parameters (Strømmen 2014, FFB-seminar, aeroelastic tests)
# Datapunkter avlest fra Fig. 19-21 og Fig. 22 i foredragsdokumentet:
#   H/B=0.4: K_az=2.3, lambda_z=1.5, sigma_CL=0.15, b_z=0.70  (Fig. 19)
#   H/B=0.8: K_az=2.5, lambda_z=2.0, sigma_CL=0.20, b_z=0.60  (Fig. 20)
#   H/B=1.2: K_az=2.6, lambda_z=3.5, sigma_CL=0.50, b_z=0.14  (Fig. 21)
#
# Linear interpolation for H/B in [0.4, 1.2].
# H/B clipped to [0.4, 1.2] -- no extrapolation outside test range.
# All YSB deck sections have H/B in [0.53, 1.90], so:
#   - Sections 3114/3414 (H/B=0.759): interpolated between 0.4 and 0.8 -- VALID
#   - Sections 3113/3413 (H/B=0.819): interpolated between 0.8 and 1.2 -- VALID
#   - Sections with H/B > 1.2: clipped to H/B=1.2 values (conservative)
#
# Mapping to VIVModel parameters:
#   Ka0     <- K_az     (peak aerodynamic damping coefficient)
#   a (aL)  <- sigma_CL (amplitude limit for normalized displacement)
#   b       <- b_z      (spectral bandwidth of lock-in)
#   lambda_ <- lambda_z (spatial correlation parameter)
#   sigma_q : KEPT from Sandsfjord Table 8.1 (YSB-specific load coefficient)

_FIG22_HB    = np.array([0.4,  0.8,  1.2 ])   # H/B test values [-]
_FIG22_KAZ   = np.array([2.3,  2.5,  2.6 ])   # K_az  -> Ka0 in VIVModel [-]
_FIG22_LAM   = np.array([1.5,  2.0,  3.5 ])   # lambda_z -> lambda_ in VIVModel [-]
_FIG22_SIGCL = np.array([0.15, 0.20, 0.50])   # sigma_CL -> a (aL) in VIVModel [-]
_FIG22_BZ    = np.array([0.70, 0.60, 0.14])   # b_z -> b in VIVModel [-]

def _fig22_params(D):
    """
    Interpolate Fig. 22 parameters for cross-section depth D [mm].
    Returns (Ka0, lambda_z, sigma_CL, b_z) from Strommen (2014) Fig. 22.
    H/B is clipped to [0.4, 1.2] -- no extrapolation beyond test range.
    """
    HB     = float(D) / DECK_B          # H/B ratio (DECK_B = 7000 mm)
    HB_clip = float(np.clip(HB, _FIG22_HB[0], _FIG22_HB[-1]))
    Ka0    = round(float(np.interp(HB_clip, _FIG22_HB, _FIG22_KAZ)),   4)
    lam    = round(float(np.interp(HB_clip, _FIG22_HB, _FIG22_LAM)),   4)
    sCL    = round(float(np.interp(HB_clip, _FIG22_HB, _FIG22_SIGCL)), 4)
    bz     = round(float(np.interp(HB_clip, _FIG22_HB, _FIG22_BZ)),    4)
    return Ka0, lam, sCL, bz

# ==============================================================================
# VIV PARAMETER TABLES  (Tables 7.1, 7.3, 8.1 from wind tunnel report)
# ==============================================================================
# Strouhal number from Table 8.1: pressure model 1:75, low turbulence, north direction.
# b = lock-in bandwidth around V_R  (fromction of V_R, e.g. 0.15 means +/-7.5%)
# sigmav = sigma_hat_q = RMS of the fluctuating lift coefficient during vortex shedding


# Table 8.1
_VIV_H =      np.array([3500., 4060., 4930., 5490., 5700., 5910., 6140., 6390., 7390., 7800., 8230., 8690., 9170., 12120.])
_VIV_ST =     np.array([0.06, 0.08, 0.11, 0.13, 0.13, 0.13, 0.13, 0.13, 0.17, 0.15, 0.15, 0.15, 0.12,  0.14])
_VIV_sigmav = np.array([0.1375, 0.1899, 0.2263, 0.2172, 0.2010, 0.1870, 0.1813, 0.1678, 0.1282, 0.1225, 0.1044, 0.1008, 0.0940, 0.0917])
_VIV_b   =    np.array([0.9, 0.5, 0.15, 0.15, 0.15, 0.15, 0.15, 0.15, 0.15, 0.15, 0.15, 0.30, 0.30,  0.15])

# Scruton number parameters (Table 7.3, uncracked concrete, 5% LD)
_VIV_SMD_H = np.array([ 4000., 6000., 8000. ])
_VIV_SMD   = np.array([35.0, 37.0, 35.0])


def viv_from_D(D, sec_name):
    """
    Compute VIV parameters for cross-section depth D [mm].
    Returns a dict for viv_parameters.json.

    Ka0, aL (sigma_CL), b, lambda are taken from Strommen (2014) Fig. 22
    (aeroelastic wind tunnel tests, H/B = 0.4, 0.8, 1.2).
    Valid for all YSB deck sections -- no section has None values.

    sigma_q (RMS lift load coefficient) is kept from Sandsfjord Table 8.1
    because it is a YSB-specific measurement, not available from Fig. 22.

    St (Strouhal number) is kept from Sandsfjord Table 8.1 as well.
    """
    D_f = float(D)

    # ── Strouhal number from Table 8.1 (Sandsfjord, YSB-specific) ────────────
    St_interp     = float(np.interp(D_f, _VIV_H, _VIV_ST))

    # ── sigma_q (RMS lift load coeff.) from Table 8.1 (Sandsfjord) ───────────
    sigmav_interp = float(np.interp(D_f, _VIV_H, _VIV_sigmav))

    # ── Fig. 22 parameters: Ka0, lambda, aL (sigma_CL), b ────────────────────
    HB = D_f / DECK_B
    HB_clip = float(np.clip(HB, _FIG22_HB[0], _FIG22_HB[-1]))

    Ka0   = round(float(np.interp(HB_clip, _FIG22_HB, _FIG22_KAZ)),   4)
    lam   = round(float(np.interp(HB_clip, _FIG22_HB, _FIG22_LAM)),   4)
    aL    = round(float(np.interp(HB_clip, _FIG22_HB, _FIG22_SIGCL)), 4)
    b_val = round(float(np.interp(HB_clip, _FIG22_HB, _FIG22_BZ)),    4)

    # Note on clipping
    if HB > _FIG22_HB[-1]:
        fig22_note = (
            f"H/B={HB:.4f} > 1.2: Ka0/aL/b clipped to H/B=1.2 values "
            f"(conservative, no test data above H/B=1.2 in Strommen 2014 Fig.22)."
        )
    elif HB < _FIG22_HB[0]:
        fig22_note = (
            f"H/B={HB:.4f} < 0.4: Ka0/aL/b clipped to H/B=0.4 values."
        )
    else:
        fig22_note = (
            f"Linearly interpolated from Fig. 22 (Strommen 2014) at H/B={HB:.4f}. "
            f"Test range: H/B in [0.4, 1.2]. No extrapolation."
        )

    # ── SMD (Scruton number) from Table 7.3 (Sandsfjord) ────────────────────
    D_smd       = float(np.clip(D_f, _VIV_SMD_H[0], _VIV_SMD_H[-1]))
    SMD_FS      = round(float(np.interp(D_smd, _VIV_SMD_H, _VIV_SMD)), 1)

    return {
        "seksjon":          sec_name,
        "D_mm":             round(D_f, 1),
        "B_mm":             DECK_B,
        "BD_ratio":         round(DECK_B / D_f, 4),
        "HB_ratio":         round(HB, 4),
        # Strouhal number -- from Table 8.1 (Sandsfjord, YSB-specific)
        "St":               round(St_interp, 4),
        "St_kilde":         "Interpolated from Table 8.1, pressure model 1:75, north",
        # sigma_q (RMS lift load coeff.) -- from Table 8.1 (Sandsfjord, YSB-specific)
        "sigmav":           round(sigmav_interp, 4),
        "sigmav_kilde":     "Interpolated from Table 8.1, pressure model 1:75, north",
        # Fig. 22 parameters (Strommen 2014) -- valid for all sections
        "Ka":               Ka0,       # K_az -> Ka0 in VIVModel
        "aL":               aL,        # sigma_CL -> a (amplitude limit) in VIVModel
        "b":                round(float(np.interp(D_f, _VIV_H, _VIV_b)), 4),  # Table 8.1
        "b_fig22":          b_val,   # b_z -> b (spectral bandwidth), Fig. 22 -- kun for referanse/dokumentasjon"b":                
        "lambda":           lam,       # lambda_z -> lambda_ in VIVModel
        "fig22_note":       fig22_note,
        "fig22_kilde":      (
            "Strommen (2014), FFB-seminar Vegdirektoratet, Fig. 22. "
            "Aeroelastic tests H/B=0.4 (Fig.19), H/B=0.8 (Fig.20), H/B=1.2 (Fig.21). "
            "Linear interpolation between measured H/B values."
        ),
        # V_cr formula
        "V_cr_formel":      "V_cr = fn [Hz] * D [m] / St [-]",
        # SMD (Scruton number) from Table 7.3
        "SMD_FS_urisset":   SMD_FS,
        "SMD_kilde":        "Interpolated from Table 7.3, section model, 5% LD (uncracked)",
        # Aerodynamic coefficients (same as aero_sections.json, for reference)
        "aero_koeff":       aero_from_D(D_f),
    }


# ==============================================================================
# PART 1 -- PARSE INP FILE: CROSS-SECTION PROPERTIES (A, Iy, Iz, J)
# ==============================================================================
# The INP file contains *BEAM SECTION blocks that define the cross-section
# geometry for each element set. This function reads those blocks and computes
# the structural properties needed by WAWI: area A, bending inertias Iy/Iz,
# and torsional constant J.
#
# Supported section types (as used in your Abaqus model):
#   ARBITRARY  -- closed thin-walled section defined by corner points + thicknesses
#                 Used for the bridge deck box girder (varying height)
#   RECT       -- solid rectangular section (b x h)
#                 Used for the columns
#   CIRC       -- solid circular section
#   PIPE       -- hollow circular section
#
# The function returns a dict keyed by "part_name::elset_name", e.g.:
#   "BD_FULL::section_3112" -> {E, A, Iy, Iz, J, poisson, m}

def parse_arbitrary_section(data_lines):
    """Parse corner coordinates and wall thicknesses from an ARBITRARY section block."""
    all_vals = []
    for line in data_lines:
        for v in line.replace("\n", "").split(","):
            try: all_vals.append(float(v.strip()))
            except: pass
    n = int(all_vals[0]) # n = 6 (six corners for our aritrary-section)
    points = [(all_vals[1], all_vals[2])]  # first corner: (0.0, 0.0)
    thicknesses = []                      
    points.append((all_vals[3], all_vals[4])) # second corner: (7000.0, 0.0)
    thicknesses.append(all_vals[5]) # thickness between the corners 1→2    
    idx = 6
    for _ in range(2, n):
        points.append((all_vals[idx], all_vals[idx+1])) # next corner
        thicknesses.append(all_vals[idx+2])             # thickness to next corner
        idx += 3 # For every remaining corner the code reads tre numbers: y- and z- coordniate and wall thickness
    thicknesses.append(all_vals[idx+2]) # last wall thickness
    """
    # Points = List of corner-point coordinates (y, z) for the cross-section
    # Thicknesses = List of wall thicknesses between each pair of neighboring corners
    """
    return points, thicknesses 

def thin_wall_props(points, thicknesses):
    """
    Compute A, Iy, Iz, J for a closed thin-walled cross-section.
    Uses Bredt's formula for torsional stiffness J.
    All inputs in mm, outputs in mm^2 and mm^4.
    """
    n = len(points) # = 6 
    segs = [(points[i], points[(i+1)%n], thicknesses[i]) for i in range(n)] # startpoint, endpoint, thickness
    A  = sum(np.hypot(p2[0]-p1[0], p2[1]-p1[1])*t for p1,p2,t in segs) # Area for every segment, then the sum, hypot is Pythogoras
    Qy = sum(np.hypot(p2[0]-p1[0], p2[1]-p1[1])*t*(p1[0]+p2[0])/2 for p1,p2,t in segs) # static moment about z-axis
    Qz = sum(np.hypot(p2[0]-p1[0], p2[1]-p1[1])*t*(p1[1]+p2[1])/2 for p1,p2,t in segs) # static moment about y-axis
    yc = Qy/A; zc = Qz/A # Center of gravity
    Iy = Iz = 0.0
    
    # Calculate the moment of interias Iy and Iz
    for p1, p2, t in segs:
        L = np.hypot(p2[0]-p1[0], p2[1]-p1[1])
        ey = (p2[0]-p1[0])/L if L>0 else 0
        ez = (p2[1]-p1[1])/L if L>0 else 0
        ym = (p1[0]+p2[0])/2 - yc
        zm = (p1[1]+p2[1])/2 - zc
        Iy += t*(L**3*ez**2/12 + L*zm**2)
        Iz += t*(L**3*ey**2/12 + L*ym**2)
        
    # Calculate torsion stiffness J (Bredts formula)
    A_enc = abs(sum(0.5*(p1[0]*p2[1]-p2[0]*p1[1]) for p1,p2,t in segs))
    sum_s_t = sum(np.hypot(p2[0]-p1[0],p2[1]-p1[1])/t for p1,p2,t in segs)
    J = 4*A_enc**2/sum_s_t if sum_s_t > 0 else 0.0
    return A, Iy, Iz, J

def parse_inp_sections_by_part(inp_path):
    """
    Parse the INP file part-by-part and return cross-section properties
    keyed by 'part_name::elset_name'.
    """
    with open(inp_path, "r") as f:
        lines = f.readlines()

    # Find start/end line indices for each *PART block
    part_ranges = []
    current_part = None
    for i, line in enumerate(lines):
        s = line.strip().lower()
        if s.startswith("*part,"):
            m = re.search(r"name=([^,\n\r]+)", line, re.I)
            if m:
                current_part = (m.group(1).strip(), i)
        elif s.startswith("*end part") and current_part:
            part_ranges.append((current_part[0], current_part[1], i))
            current_part = None

    props = {}
    # For every part, search for *Beam Section blocks
    for part_name, start, end in part_ranges:
        part_lines = lines[start:end+1] # Only lines for this part
        i = 0
        while i < len(part_lines):
            line = part_lines[i]
            if not line.strip().lower().startswith("*beam section"):
                i += 1; continue

            m_el  = re.search(r"elset=([^,\n\r]+)", line, re.I)     # f.ex. "bdfull_3112"
            m_sec = re.search(r"section=(\w+)", line, re.I)         # f.ex. "ARBITRARY"
            if not m_el or not m_sec:
                i += 1; continue

            elset_name = m_el.group(1).strip().lower()
            stype = m_sec.group(1).upper()
            
            # Collect the geometric data from the spesific section
            data = []
            j = i+1
            while j < len(part_lines) and not part_lines[j].strip().startswith("*"):
                data.append(part_lines[j]); j += 1

            # Calculate cross-section properties based on section type
            try:
                if stype == "ARBITRARY":
                    pts, thk = parse_arbitrary_section(data[:-1]) # last line is skipped, only vector for beam orientation
                    A, Iy, Iz, J = thin_wall_props(pts, thk)
                    
                elif stype == "RECT":
                    vals = [float(v) for v in data[0].split(",") if v.strip()]
                    b,h = vals[0],vals[1] 
                    A = b * h; 
                    Iy = h * b**3 / 12;  # Bending stiffness about the y axis
                    Iz = b * h**3 / 12;  # Bending stiffness about the z axis
                    J = b * h * (b**2 + h**2) / 12 # Torsion, rectangular
                    
                elif stype == "CIRC":
                    vals = [float(v) for v in data[0].split(",") if v.strip()]
                    r = vals[0]  
                    A = np.pi * r**2; 
                    I = np.pi * r**4 / 4; 
                    Iy = I;   
                    Iz = I;   
                    J = 2 * I 
                    
                elif stype == "PIPE":
                    vals = [float(v) for v in data[0].split(",") if v.strip()]
                    r_o,t = vals[0],vals[1]; 
                    r_i = r_o-t    # inner radius
                    A = np.pi * (r_o**2 - r_i**2); 
                    I = np.pi * (r_o**4 - r_i**4) / 4; 
                    Iy = I; 
                    Iz = I; 
                    J = 2 * I # polar moment of intertia = 2 × A for a circle
                else:
                    i = j; continue

                # Save all results in a key
                sec_key = f"{part_name}::{elset_name}"
                props[sec_key] = {
                    "E":       E_PA,
                    "A":       round(A,   4),   # mm²
                    "Iy":      round(Iy,  4),   # mm⁴
                    "Iz":      round(Iz,  4),   # mm⁴
                    "J":       round(J,   4),   # mm⁴
                    "poisson": NU,
                    "m":       round(A * RHO, 8)  # tonn/mm, WAWI expects in element.json mass per unit length
                }
            except Exception as ex:
                print(f"  WARNING: could not parse {elset_name} i {part_name}: {ex}")
            i = j

    return props


# ==============================================================================
# PART 2 -- MAP COARSE 'deck' LABELS TO SPECIFIC section_* SECTION NAMES
# ==============================================================================
# The export script assigns all bridge deck elements the label 'deck'.
# WAWI needs the specific section name (e.g. 'section_3112') to look up
# the correct cross-section depth D and aerodynamic coefficients.
#
# Strategy:
#   1. Read the local element IDs belonging to each section_* set from the INP.
#   2. Sort the global 'deck' elements by their x-midpoint coordinate.
#   3. Sort the local INP element IDs numerically.
#   4. Pair them by position: both lists run from left tip to right tip
#      in the same order, so a direct pairing gives the correct mapping.

def parse_section_elsets_from_inp(inp_path):
    """Read section_* element sets from the BD_FULL part in the INP file."""
    with open(inp_path, "r") as f:
        lines = f.readlines()

    in_section_part = False
    elsets = {}
    i = 0
    while i < len(lines):
        line = lines[i]
        s = line.strip().lower()

        # Find the bridge deck part
        if s.startswith("*part,") and "bd_full" in s.lower():
            in_section_part = True; i += 1; continue
        if s.startswith("*end part"):
            in_section_part = False; i += 1; continue

        # It further searches for *elset in bdfull_
        if in_section_part and s.startswith("*elset"):
            m = re.search(r"elset=([^,\n\r]+)", line, re.I)
            generate = "generate" in line.lower() # Affects how the element-ID is treated
            if m:  
                name = m.group(1).strip().lower()
                if name.startswith("bdfull_"):
                    el_list = []
                    i += 1 # Reads until next * command
                    while i < len(lines) and not lines[i].strip().startswith("*"):
                        parts = [p.strip() for p in lines[i].split(",")]
                        if generate: # if yes: the generate format has a start, stop and step
                            nums = [p for p in parts if p.replace("-","").isdigit()]
                            if len(nums) >= 3:
                                s2,e2,st = int(nums[0]),int(nums[1]),int(nums[2])
                                el_list.extend(range(s2, e2+1, st))
                        else: # Not generate: Every value is treated as a element ID
                            el_list.extend([int(p) for p in parts if p.replace("-","").isdigit()])
                        i += 1
                    elsets[name] = el_list
                    continue
        i += 1
    return elsets

def map_deck_to_bd(element_matrix_mm, node_matrix_mm, sa_list, section_elsets):
    """
    Replace 'deck' entries in sa_list with specific section_* section names.
    Matching is done by sorting both lists by x-coordinate.
    """
    
    # Make a dict with node ID and coordinates [X, Y, Z]
    node_dict = {int(r[0]): np.array(r[1:]) for r in node_matrix_mm}
    
    # Build local_id -> section_name lookup from INP elsets
    local_to_section = {}
    for sec_name, el_list in section_elsets.items():
        for local_id in el_list:
            local_to_section[local_id] = sec_name

    # Collect global deck elements with their x-midpoint
    deck_els_with_x = []
    for i, row in enumerate(element_matrix_mm):
        if sa_list[i] != "deck":
            continue
        el = int(row[0])
        n1, n2 = int(row[1]), int(row[2])
        p1 = node_dict.get(n1, np.zeros(3))
        p2 = node_dict.get(n2, np.zeros(3))
        mid_x = (p1[0] + p2[0]) / 2
        deck_els_with_x.append((i, el, mid_x))

    deck_els_with_x.sort(key=lambda x: x[2])            # sort by x-coordinate
    all_local_sorted = sorted(local_to_section.keys())  # sort local IDs numerically

    if len(deck_els_with_x) != len(all_local_sorted):
        print(f"  WARNING: {len(deck_els_with_x)} global deck-el, "
              f"but {len(all_local_sorted)} local INP-el.")

    # Pair global elements (sorted by x) with local IDs (sorted numerically)
    sa_updated = list(sa_list)
    for (idx, global_el, _), local_id in zip(deck_els_with_x, all_local_sorted):
        sa_updated[idx] = local_to_section[local_id]

    return sa_updated

# ==============================================================================
# PART 3 -- BUILD SECTIONS DICT FROM INP PROPERTIES
# ==============================================================================
# Collects cross-section properties for every unique section name in sa_final
# and returns a dict that goes into element.json under "sections".
# The INP parser keys are "part_name::elset_name" so we search by prefix.

def build_sections_dict(sa_final, inp_section_props):
    """Build sections dict from parsed INP data."""
    sections = {}
    used = set(sa_final) - {"unknown"} # Find all section names in use

    # Bridge deck -- INP keys are "BD_FULL::bdfull_*"
    section_props = {k.split("::")[-1]: v for k, v in inp_section_props.items()
                     if k.startswith("BD_FULL::") and "bdfull_" in k}

    # Columns
    col_props = next((v for k, v in inp_section_props.items()
                      if "column_left" in k.lower() or "column_right" in k.lower()), None)

    # foundation -- weighted average of bot (x2), mid (x2), top (x2)
    found_bot = next((v for k, v in inp_section_props.items()
                      if "foundaiton_full" in k.lower() and "bot" in k.lower()), None)
    found_mid = next((v for k, v in inp_section_props.items()
                      if "foundaiton_full" in k.lower() and "mid" in k.lower()), None)
    found_top = next((v for k, v in inp_section_props.items()
                      if "foundaiton_full" in k.lower() and "top" in k.lower()), None)

    if found_bot and found_mid and found_top:
        found_props = {
            "E":       found_mid["E"],
            "A":       round((2*found_bot["A"]  + 2*found_mid["A"]  + 2*found_top["A"])  / 6, 4),
            "Iy":      round((2*found_bot["Iy"] + 2*found_mid["Iy"] + 2*found_top["Iy"]) / 6, 4),
            "Iz":      round((2*found_bot["Iz"] + 2*found_mid["Iz"] + 2*found_top["Iz"]) / 6, 4),
            "J":       round((2*found_bot["J"]  + 2*found_mid["J"]  + 2*found_top["J"])  / 6, 4),
            "poisson": found_mid["poisson"],
            "m":       round((2*found_bot["m"]  + 2*found_mid["m"]  + 2*found_top["m"])  / 6, 8),
        }
    elif found_mid:
        found_props = found_mid
    else:
        found_props = next((v for k, v in inp_section_props.items()
                            if "foundaiton_full" in k.lower()), None)

    # Populate sections dict -- names must match exactly what is in sa_final
    for sec in sorted(used):
        if sec.startswith("bdfull_"):
            props = section_props.get(sec)
            if props:
                sections[sec] = props
            else:
                print(f"  WARNING: No section properties found for {sec}")
        elif sec in ("left_column", "right_column") and col_props:
            sections[sec] = col_props
        elif sec == "foundation" and found_props:
            sections[sec] = found_props

    return sections

# ==============================================================================
# MAIN -- BUILD ALL OUTPUT JSON FILES
# ==============================================================================

if __name__ == "__main__":
    print("=" * 60)
    print("Building WAWI JSON files  —  versjon 2.5")
    print("=" * 60)

    # ------------------------------------------------------------------
    # Step 1: Load raw element data from Abaqus export
    # ------------------------------------------------------------------
    print(f"\nLeser {RAW_ELEMENT_JSON}...")
    with open(RAW_ELEMENT_JSON) as f:
        raw_el = json.load(f)

    em_mm = raw_el["element_matrix"]        # list of [elem_id, n1, n2]
    nm_mm = raw_el["node_matrix"]           # list of [node_id, X, Y, Z]
    sa_from_abaqus = raw_el.get("section_assignment", [])   # list of section name strings

    print(f"  {len(em_mm)} elements, {len(nm_mm)} nodes")
    print(f"  section_assignment from Abaqus: {dict(Counter(sa_from_abaqus))}")

    # ------------------------------------------------------------------
    # Step 2: Parse cross-section properties from INP file
    # ------------------------------------------------------------------
    print(f"\nParser {INP_FILE}...")
    inp_section_props = parse_inp_sections_by_part(INP_FILE)  # Call earlier function, the result is a dict with all x-sec properties
    print(f"  Found {len(inp_section_props)} sections from INP:") # 34 sections (29 bridge deck + 3 fundations and 2 columns)
    for k in sorted(inp_section_props.keys()):
        print(f"    {k}")

    # ------------------------------------------------------------------
    # Step 3: Map coarse 'deck' labels to specific section_* section names
    # ------------------------------------------------------------------
    print("\nMapper brodekk-elementer til section_*-seksjoner...")
    section_elsets = parse_section_elsets_from_inp(INP_FILE)
    print(f"  Fant {len(section_elsets)} bd elsets in INP: {sorted(section_elsets.keys())}")

    sa_final = map_deck_to_bd(
        np.array(em_mm), np.array(nm_mm), sa_from_abaqus, section_elsets
    )

    sec_counts = Counter(sa_final)
    print(f"  Section assignment after mapping: {dict(sec_counts)}")
    unknowns = sec_counts.get("unknown", 0)
    if unknowns:
        print(f"  WARNING: {unknowns} elements without a section name!")
 
    # ------------------------------------------------------------------
    # Step 4: Build cross-section properties dict and save element.json
    # element.json contains: topology, cross-section properties, section_assignments
    # ------------------------------------------------------------------
    sections = build_sections_dict(sa_final, inp_section_props)
    print(f"\nSections in element.json: {sorted(sections.keys())}")

    nm_arr = np.array(nm_mm, dtype=float)

    el_out = {
        "element_matrix":      em_mm,   
        "node_matrix":         nm_arr.tolist(),     # coordinates remain in mm
        "sections":            sections,
        "section_assignment": sa_final
    }
    with open(OUT_ELEMENT, "w") as f:
        json.dump(el_out, f, indent=4)
    print(f"\nWrote: {OUT_ELEMENT}")

    # ------------------------------------------------------------------
    # Step 5: Build sec_to_els lookup (section name -> list of global element IDs)
    # Used by the next three output files to assign elements to sections
    # ------------------------------------------------------------------
    em_np = np.array(em_mm)
    sec_to_els = {}
    for row, sec in zip(em_np, sa_final):
        sec_to_els.setdefault(sec, []).append(int(row[0]))

    # ------------------------------------------------------------------
    # Step 6: Save orientations.json
    # Defines the local beam axis directions for WAWI:
    #   Bridge deck:  e3 = [0,1,0]  (local 3-axis points up = global Y)
    #   Columns/found: e2 = [0,0,-1] (local 2-axis along global -Z)
    # These determine how wind forces are projected onto each element.
    # ------------------------------------------------------------------
    orient = {}
    for sec, els in sorted(sec_to_els.items()):
        if sec.startswith("bdfull_"):
            orient[sec] = {"e3": [0, 1, 0], "elements": sorted(els)} # Orientation for bridge deck, local axis 3 is global Y
        elif sec in ("left_column", "right_column", "foundation"): 
            orient[sec] = {"e2": [0, 0, -1], "elements": sorted(els)} # Orientations for all other sections, local axis 2 is global -Z

    with open(OUT_ORIENTATIONS, "w") as f:
        json.dump(orient, f, indent=4)
    print(f"Wrote: {OUT_ORIENTATIONS}")

    # ------------------------------------------------------------------
    # Step 7: Save aero_sections.json
    # Contains B, D and aerodynamic coefficients (Cd, Cl, Cm and derivatives)
    # for each section. WAWI uses these to compute buffeting loads.
    # Deck coefficients are linearly interpolated from Table 5.1.
    # ------------------------------------------------------------------
    print("\nComputing aerodynamic coefficients (interpolated from Table 5.1)...")
    aero = {}

    # Bridge deck
    for sec_name, D_val in DECK_D.items():
        els = sec_to_els.get(sec_name, [])
        if not els:
            continue
        coeffs = aero_from_D(D_val)
        aero[sec_name] = {"B": DECK_B,"D": D_val, **coeffs, "elements": sorted(els)}
        print(f"  {sec_name:<30} D={D_val:6.3f} mm  "
              f"Cd={coeffs['Cd']:.4f}  Cl={coeffs['Cl']:.4f}  "
              f"dCl={coeffs['dCl']:.4f}  Cm={coeffs['Cm']:.4f}  dCm={coeffs['dCm']:.4f}")

    # Columns
    for col in ("left_column", "right_column"):
        els = sec_to_els.get(col, [])
        if els:
            aero[col] = {
                "B":    COL_B,   "D":    COL_D,
                "Cd":   COL_CD,  "dCd":  COL_DCD,
                "Cl":   COL_CL,  "dCl":  COL_DCL,
                "Cm":   COL_CM,  "dCm":  COL_DCM,
                "elements": sorted(els)
            }

    # Fundation
    els = sec_to_els.get("foundation", [])
    if els:
        aero["foundation"] = {
            "B":    FOUND_B,  "D":    FOUND_D,
            "Cd":   COL_CD,   "dCd":  COL_DCD,
            "Cl":   COL_CL,   "dCl":  COL_DCL,
            "Cm":   COL_CM,   "dCm":  COL_DCM,
            "elements": sorted(els)
        }

    with open(OUT_AERO, "w") as f:
        json.dump(aero, f, indent=4)
    print(f"\nWrote: {OUT_AERO}")

    # ------------------------------------------------------------------
    # Step 8: Save viv_parameters.json
    # Contains St, lock-in bandwidth b, sigma_v, Eurocode Approach 2
    # parameters and Scruton number per deck section.
    # This file is NOT read by WAWI -- it is used by the separate VIV code.
    # ------------------------------------------------------------------
    print("\nComputing VIV parameters per section...")
    viv = {}

    for sec_name, D_val in DECK_D.items():
        viv[sec_name] = viv_from_D(D_val, sec_name)
        v = viv[sec_name]
        print(f"  {sec_name:<30} D={D_val/1000:5.3f}m  "
            f"St={v['St']:.4f}  Ka={v['Ka']:.3f}  aL={v['aL']:.4f}  "
            f"b={v['b']:.4f}  SMD_FS={v['SMD_FS_urisset']}")

    # Metadata
    viv["_metadata"] = {
        "source_St":      "Sandsfjord Wind Tunnel Report, Table 8.1, pressure tap model 1:75",
        "source_Approach2": "Sandsfjord Wind Tunnel Report, Table 7.1, section model",
        "source_SMD":     "Sandsfjord Wind Tunnel Report, Table 7.3, section model",
        "note_D_lav":    "D < 6m: combined VIV+galloping — Eurocode Approach 2 not anvendelig",
        "note_interpolation": "Parameters is interpolated linearly at box hight D [m]",
        "V_cr_calculation": "V_cr = fn [Hz] * D [m] / St [-]  — calculated in VIV-code with fn from modal.json",
        "B_m":           DECK_B,
    }

    with open(OUT_VIV, "w") as f:
        json.dump(viv, f, indent=4)
    print(f"\nSkrev: {OUT_VIV}")

    # ------------------------------------------------------------------
    # Step 9: Read modal_raw.json, validate and save modal.json
    # modal.json is the WAWI-format modal data file containing:
    #   omega_n       -- angular natural frequencies [rad/s]
    #   m             -- modal mass [tonne]
    #   phi.full      -- mode shapes for all DOFs (372 x 4) [mm/sqrt(tonne)]
    #   phi.girder_forces -- section forces for column elements (120 x 5)
    #
    # "local": False means phi is in global coordinates (as exported by Abaqus).
    # ------------------------------------------------------------------
    print(f"\nLeser {RAW_MODAL_JSON}...")
    with open(RAW_MODAL_JSON) as f:
        modal_raw = json.load(f)

    # Reads all the data from the raw file and convert to numpy arrays
    phi_full   = np.array(modal_raw["phi"]["full"])      # (n_dofs, n_modes)    
    phi_forces = np.array(modal_raw["phi"]["forces"])    # (n_col_elems*6, n_modes)
    phi_deck_pier = np.array(modal_raw["phi"]["deck_pier"])  # (24, n_modes)
    pier_elem_ids = modal_raw["pier_elem_ids"]               # [1, 32, 2, 31]
    pier_elem_x   = modal_raw["pier_elem_x"]                 # [-65500, 65500, ...]
    omega_n = np.array(modal_raw["omega_n"])
    m_modal = np.array(modal_raw["m"])
    n_modes = len(omega_n)
    n_dofs  = phi_full.shape[0]                                    
 
    # Sanity check: print phi_forces for mode 2 (index 1) to verify SF/SM profile
    # Expected for a vertical mode: SF1 (axial) and SM1 (bending) dominate
    mode_check = 1  # mode 2 (0-based index)
    print("Left column -- SF1 (axial) per element (mode 2), bottom to top:")
    for i in range(10):
        print(f"  elem {i}: SF1 = {phi_forces[i*6+0, mode_check]:+.4e} N/sqrt(tonne)")
    print("Left column -- SM1 (bending moment about local axis-1) per element (mode 2), bottom to top:")
    for i in range(10):
        print(f"  elem {i}: SM1 = {phi_forces[i*6+3, mode_check]:+.4e} Nmm/sqrt(tonne)")
    print("Right column -- SF1 (axial) per element (mode 2), bottom to top:")
    for i in range(10):
        print(f"  elem {i}: SF1 = {phi_forces[i*6+0+60, mode_check]:+.4e} N/sqrt(tonne)")
    print("Right column -- SM1 (bending moment about local axis-1) per element (mode 2), bottom to top:")
    for i in range(10):
        print(f"  elem {i}: SM1 = {phi_forces[i*6+3+60, mode_check]:+.4e} Nmm/sqrt(tonne)")
 
    # Consistency checks -- abort if shapes do not match
    assert phi_full.shape[1]   == n_modes, f"phi_full modes {phi_full.shape[1]} != omega_n {n_modes}"
    assert phi_forces.shape[1] == n_modes, f"phi_forces modes {phi_forces.shape[1]} != omega_n {n_modes}"
    assert phi_forces.shape[0] % 6 == 0,  f"phi_forces rows ({phi_forces.shape[0]}) not divisible by 6"

    n_col_elements = phi_forces.shape[0] // 6
    print(f"\n  Modes:            {n_modes}")
    print(f"  DOFs (full):      {n_dofs}  ({n_dofs//6} nodes x 6)")
    print(f"  Column elements:  {n_col_elements} x 6 force components")
    print()
    print(f"  {'Mode':<6} {'fn [Hz]':>10} {'Tn [s]':>10} {'omega_n [rad/s]':>16} {'m [tonne]':>10}")
    print(f"  {'-'*55}")
    for i in range(n_modes):
        fn_i = omega_n[i] / (2 * np.pi)
        print(f"  {i+1:<6} {fn_i:>10.4f} {1/fn_i:>10.4f} {omega_n[i]:>16.4f} {m_modal[i]:>10.4f}")

    # ── Build modal.json ───────────────────────────────────────────────────────
    # Order is following the WAWI convention from Folder_import_of_models.ipynb:
    #   1. local
    #   2. phi  (full, girder_forces)
    #   3. omega_n
    #   4. m
    
    # Row order in phi_forces (girder_forces):
    #   rows   0- 59: left column  elements 0-9  (SF1,SF2,SF3,SM1,SM2,SM3 per element)
    #   rows  60-119: right column elements 0-9

    modal_out = {
    "local": False, # phi is in global coordinates
    "phi": {
        "full":          phi_full.tolist(),
        "girder_forces": phi_forces.tolist(),
        "deck_pier":     phi_deck_pier.tolist(),   
    },
    "omega_n":       [round(w, 8) for w in omega_n.tolist()],
    "m":             m_modal.tolist(),
}

    with open(OUT_MODAL, "w") as f:
        json.dump(modal_out, f, indent=4)
    print(f"\nSkrev: {OUT_MODAL}")
 
    # ------------------------------------------------------------------
    # Summary
    # ------------------------------------------------------------------
    print("\n" + "=" * 60)
    print("DONE")
    print("=" * 60)
    print(f"element.json:        {len(em_mm)} elements, {len(sections)} sections")
    print(f"orientations.json:   {len(orient)} groups")
    print(f"aero_sections.json:  {len(aero)} sections (coefficients from Table 5.1)")
    print(f"modal.json:          {n_modes} modes, {n_dofs} DOFs")
    print(f"viv_parameters.json: {len(viv)-1} sections + metadata")
    print()
    print("Unit system: tonne-mm-s throughout -- no unit scaling.")
    print("  rho_air in Windstate MUST be set to 1.25e-12 tonne/mm^3")
    print("  WAWI sigma output is in mm")
    print()
    print("viv_parameters.json is NOT input to WAWI.")
    print("Use it as reference in the separate VIV code.")
