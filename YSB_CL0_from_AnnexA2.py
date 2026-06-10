"""
YSB_CL0_from_AnnexA2.py
=======================
Compute CL0 and St per wake-oscillator node for Ytre Steinsund Bridge (YSB),
sourced directly from Annex A2.1 of the Sandsfjord Wind Tunnel Test Report
(Svend Ole Hansen ApS, Revision 3, November 2012).

Physical basis
--------------
CL0 is the sinusoidal-equivalent amplitude of the fluctuating lift coefficient
on the *stationary* cylinder (Mannini et al. 2018, Eq. 3):

    CL0 = sqrt(2) * sigma_v

where sigma_v is the measured RMS of the lift fluctuations on the stationary
pressure-tap model in low-turbulent flow, wind from north.

Data source — Annex A2.1
-------------------------
All sigma_v values below are read directly from the header text of each
spectrum plot in Annex A2.1 ("Spectra for lift coefficients — low turbulent
flow") of the PDF file 11-2000_dok25_C_QS_fy.pdf, pages A2-4 to A2-9.
Wind direction: NORTH (left-hand plot in each figure pair).

Verification: all 18 values match Table 8.1 of the main report exactly
(cross-checked to 4 decimal places).

Plot ID convention: H<height>-T<tap_group>-<north/south>-<section_index>
  T0001 = H3.5 group (south model)
  T0708 = H5/H6 group
  T0910 = H8/H12 group (north model)
  T1112 = H6/H8/H12 (south model)
  North = -1- in plot title, South = -2-

Important caveat
----------------
Table 8.1 of the main report states explicitly that sigma_v is "determined
for the non-filtered signal". This means the values include energy at all
frequencies, not only the narrow Strouhal band (0.06 <= nD/V <= 0.14) that
Mannini (2018) integrates. For sections with a sharp vortex peak (H~6-8 m,
D=0.15), the difference is small. For H~3.5 m (D=0.9, broad/diffuse peak),
the unfiltered sigma_v may overestimate CL0. This should be noted in the
thesis as a conservative simplification.

References
----------
- Svend Ole Hansen ApS (2012). Sandsfjord Bridge — Wind tunnel test report,
  Rev. 3, November 2012. Annex A2.1, Figures A2.3–A2.20; Table 8.1.
- Mannini, C., Massai, T., Marra, A.M. (2018). Modeling the interference of
  VIV and galloping for a slender rectangular prism. JSV 419, 493–509.
  Sec. 3: CL0 = sqrt(2) * sigma_v.
"""

import numpy as np


# ---------------------------------------------------------------------------
# 1. Raw data read from Annex A2.1 plot headers (wind from NORTH)
#    Columns: section label, figure number, plot title (in PDF),
#             full-scale height [m], sigma_v [-], St [-]
# ---------------------------------------------------------------------------
_A2_DATA = [
    # A2-4 (PDF p.44)
    # Fig A2.3: section a. Plot: H3.5-T0001-1-1 (north left)
    ("a", "A2.3",  "H3.5-T0001-1-1",  3.50, 0.1345, 0.06),
    # Fig A2.4: section b. Plot: H3.5-T0001-1-2 (north left)
    ("b", "A2.4",  "H3.5-T0001-1-2",  3.50, 0.1327, 0.09),
    # Fig A2.5: section c (H3.5 reference). Plot: H3.5-T0001-1-3 (north left)
    ("c", "A2.5",  "H3.5-T0001-1-3",  3.50, 0.1287, 0.09),

    # A2-5 (PDF p.45)
    # Fig A2.6: section d. Plot: H3.5-T0001-1-4 (north left)
    ("d", "A2.6",  "H3.5-T0001-1-4",  3.50, 0.1375, 0.09),
    # Fig A2.7: section e. Plot: H3.5-T0001-1-5 (north left)
    ("e", "A2.7",  "H3.5-T0001-1-5",  3.50, 0.1167, 0.08),
    # Fig A2.8: section f (H4 reference). Plot: H4-T0708-1-1 (north left)
    ("f", "A2.8",  "H4-T0708-1-1",    4.06, 0.1899, 0.08),

    # A2-6 (PDF p.46)
    # Fig A2.9: section g (H5 reference). Plot: H5-T0708-1-2 (north only, no south data)
    ("g", "A2.9",  "H5-T0708-1-2",    4.93, 0.2263, 0.11),
    # Fig A2.10: section h. Plot: H6-T0708-2-1 (north left)
    ("h", "A2.10", "H6-T0708-2-1",    5.49, 0.2172, 0.13),
    # Fig A2.11: section i. Plot: H6-T0708-2-2 (north left)
    ("i", "A2.11", "H6-T0708-2-2",    5.70, 0.2010, 0.13),

    # A2-7 (PDF p.47)
    # Fig A2.12: section j (H6 reference). Plot: H6-T0708-2-3 (north left)
    ("j", "A2.12", "H6-T0708-2-3",    5.91, 0.1870, 0.13),
    # Fig A2.13: section k. Plot: H6-T0708-2-4 (north left)
    ("k", "A2.13", "H6-T0708-2-4",    6.14, 0.1813, 0.13),
    # Fig A2.14: section l. Plot: H6-T0708-2-5 (north left)
    ("l", "A2.14", "H6-T0708-2-5",    6.39, 0.1678, 0.13),

    # A2-8 (PDF p.48)
    # Fig A2.15: section m. Plot: H8-T0910-1-1 (north left)
    ("m", "A2.15", "H8-T0910-1-1",    7.39, 0.1282, 0.17),
    # Fig A2.16: section n. Plot: H8-T0910-1-2 (north left)
    ("n", "A2.16", "H8-T0910-1-2",    7.80, 0.1225, 0.15),
    # Fig A2.17: section o (H8 reference). Plot: H8-T0910-1-3 (north left)
    ("o", "A2.17", "H8-T0910-1-3",    8.23, 0.1044, 0.15),

    # A2-9 (PDF p.49)
    # Fig A2.18: section p. Plot: H8-T0910-1-4 (north left)
    ("p", "A2.18", "H8-T0910-1-4",    8.69, 0.1008, 0.15),
    # Fig A2.19: section q. Plot: H8-T0910-1-5 (north left)
    ("q", "A2.19", "H8-T0910-1-5",    9.17, 0.0940, 0.12),
    # Fig A2.20: section r (H12 reference). Plot: H12-T0910-2-1 (north left)
    ("r", "A2.20", "H12-T0910-2-1",  12.12, 0.0917, 0.14),
]

# Extract arrays from raw data
_SECTIONS  = [row[0] for row in _A2_DATA]
_FIGURES   = [row[1] for row in _A2_DATA]
_PLOT_IDS  = [row[2] for row in _A2_DATA]
_H_FS_M    = np.array([row[3] for row in _A2_DATA])   # full-scale height [m]
_SIGMA_V   = np.array([row[4] for row in _A2_DATA])   # RMS lift coefficient [-]
_ST        = np.array([row[5] for row in _A2_DATA])   # Strouhal number [-]

# CL0 = sqrt(2) * sigma_v  [Mannini 2018, Sec. 3]
_CL0 = np.sqrt(2.0) * _SIGMA_V


# ---------------------------------------------------------------------------
# 2. Build monotonic interpolation arrays
#
#    Sections a–e all share H = 3.50 m, making the raw H array non-monotonic
#    for np.interp. Strategy: keep ALL 18 data points but sort by H so that
#    the interpolation grid is monotonically non-decreasing. Where multiple
#    sections share the same height (only H=3.50 m in this dataset), np.interp
#    will use the last occurrence — to avoid this artefact we average those
#    values and create a single representative point.
# ---------------------------------------------------------------------------

def _build_monotonic_grid(h_arr, val_arr):
    """
    Collapse repeated heights by averaging their values, then return a
    monotonically increasing (h, val) grid suitable for np.interp.
    """
    from collections import defaultdict
    buckets = defaultdict(list)
    for h, v in zip(h_arr, val_arr):
        buckets[round(h, 4)].append(v)
    h_unique  = np.array(sorted(buckets.keys()))
    val_unique = np.array([np.mean(buckets[h]) for h in h_unique])
    return h_unique, val_unique


_H_INTERP,   _CL0_INTERP = _build_monotonic_grid(_H_FS_M, _CL0)
_H_INTERP_ST, _ST_INTERP = _build_monotonic_grid(_H_FS_M, _ST)


# ---------------------------------------------------------------------------
# 3. Public API
# ---------------------------------------------------------------------------

def compute_CL0(d_nodes_m: np.ndarray) -> np.ndarray:
    """
    Interpolate CL0 for each wake-oscillator node from Annex A2.1 data.

    Parameters
    ----------
    d_nodes_m : array_like, shape (N,)
        Box-girder cross-section depth at each node [m].
        Clamped to [3.50, 12.12] m (calibration range).

    Returns
    -------
    CL0 : np.ndarray, shape (N,)
        CL0 = sqrt(2) * sigma_v, linearly interpolated in d(x) [–].

    Source
    ------
    Annex A2.1 of Sandsfjord Wind Tunnel Test Report (Svend Ole Hansen 2012).
    Wind from north, low-turbulent flow, Figures A2.3–A2.20.
    """
    d = np.asarray(d_nodes_m, dtype=float)
    d_clamped = np.clip(d, _H_INTERP[0], _H_INTERP[-1])

    out_of_range = (d < _H_INTERP[0]) | (d > _H_INTERP[-1])
    if np.any(out_of_range):
        import warnings
        warnings.warn(
            f"compute_CL0: {out_of_range.sum()} node(s) outside calibration "
            f"range [{_H_INTERP[0]:.2f}, {_H_INTERP[-1]:.2f}] m — clamped.",
            UserWarning, stacklevel=2,
        )
    return np.interp(d_clamped, _H_INTERP, _CL0_INTERP)


def compute_St(d_nodes_m: np.ndarray) -> np.ndarray:
    """
    Interpolate Strouhal number for each node from Annex A2.1 data.

    Parameters
    ----------
    d_nodes_m : array_like, shape (N,)
        Box-girder depth at each node [m].

    Returns
    -------
    St : np.ndarray, shape (N,)
        Strouhal number [-], linearly interpolated in d(x).

    Source
    ------
    Same as compute_CL0.
    """
    d = np.clip(np.asarray(d_nodes_m, dtype=float),
                _H_INTERP_ST[0], _H_INTERP_ST[-1])
    return np.interp(d, _H_INTERP_ST, _ST_INTERP)


def print_annex_a2_table():
    """Print the full Annex A2.1 data table for documentation/logging."""
    print("Annex A2.1 — σ_v and CL0 (wind from north, low turbulence)")
    print(f"{'Sec':>4} {'Figure':>6} {'Plot ID':>18} {'H_FS[m]':>8} "
          f"{'σ_v':>8} {'CL0':>8} {'St':>6}")
    print("-" * 70)
    for sec, fig, pid, h, sv, st in _A2_DATA:
        cl0 = np.sqrt(2.0) * sv
        print(f"{sec:>4} {fig:>6} {pid:>18} {h:>8.2f} "
              f"{sv:>8.4f} {cl0:>8.4f} {st:>6.3f}")
    print()
    print("Interpolation grid (after averaging H=3.50 m cluster):")
    print(f"{'H[m]':>8} {'CL0':>8} {'St':>6}")
    for h, cl0, st in zip(_H_INTERP, _CL0_INTERP, _ST_INTERP):
        print(f"{h:>8.2f} {cl0:>8.4f} {st:>6.3f}")


# ---------------------------------------------------------------------------
# 4. Self-test
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    print_annex_a2_table()

    print("\n--- Spot checks vs raw Annex A2.1 values ---")
    checks = [
        (3.50, "H3.5 cluster mean",
         np.mean([0.1345, 0.1327, 0.1287, 0.1375, 0.1167])),
        (4.06, "H4  (sect. f, Fig A2.8)",  0.1899),
        (4.93, "H5  (sect. g, Fig A2.9)",  0.2263),
        (5.49, "H6a (sect. h, Fig A2.10)", 0.2172),
        (5.91, "H6  (sect. j, Fig A2.12)", 0.1870),
        (8.23, "H8  (sect. o, Fig A2.17)", 0.1044),
        (9.17, "H9  (sect. q, Fig A2.19)", 0.0940),
       (12.12, "H12 (sect. r, Fig A2.20)", 0.0917),
    ]
    all_ok = True
    for h, label, sv_ref in checks:
        cl0_got    = compute_CL0(np.array([h]))[0]
        cl0_expect = np.sqrt(2.0) * sv_ref
        ok = abs(cl0_got - cl0_expect) < 2e-4
        if not ok:
            all_ok = False
        print(f"  {label:35s}: CL0={cl0_got:.4f}  (expected {cl0_expect:.4f}) "
              f"{'✓' if ok else '✗'}")

    print(f"\n{'✓ All checks passed.' if all_ok else '✗ FAILURES — check flagged rows.'}")

    print("\n--- YSB deck depth range ---")
    d_ysb = np.array([5.310, 6.0, 7.0, 8.0, 10.0, 12.0, 13.271])
    cl0_ysb = compute_CL0(d_ysb)
    st_ysb  = compute_St(d_ysb)
    print(f"{'d[m]':>7} {'CL0':>8} {'St':>6}")
    for d, cl0, st in zip(d_ysb, cl0_ysb, st_ysb):
        print(f"{d:>7.3f} {cl0:>8.4f} {st:>6.3f}")

    assert np.all(np.diff(cl0_ysb) <= 1e-4), \
        "CL0 is not monotonically non-increasing with d — check interpolation!"
    print("✓ CL0 monotonically non-increasing with depth (physically expected).")
