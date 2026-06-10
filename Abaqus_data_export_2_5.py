# -*- coding: utf-8 -*-
"""
============================================================
Abaqus_data_export_2_5.py
============================================================
 
PURPOSE
-------
This script is run INSIDE Abaqus CAE (File -> Run Script).
It exports geometry and modal data from a completed frequency analysis
to two JSON files used by build_wawi_jsons_2_5.py.
 
OUTPUT FILES
------------
  element_raw.json  -- all nodes, elements and coarse section assignments
  modal_raw.json    -- natural frequencies, modal mass, mode shapes and section forces
 
UNIT SYSTEM
-----------
  Coordinates:      mm
  Mass:             tonne
  Stored frequency: rad/s  (fn [Hz] x 2*pi)
  Mode shapes U/UR: mm/sqrt(tonne)  (mass-normalised, GM = 1 tonne per mode)
  SF (shear/axial): N/sqrt(tonne)
  SM (moment):      N*mm/sqrt(tonne)
 
DATA FLOW
---------
  Abaqus ODB
      |
  Abaqus_data_export_2_5.py   (this script, run inside Abaqus)
      |
  element_raw.json + modal_raw.json
      |
  build_wawi_jsons_2_5.py     (run in standard Python 3 outside Abaqus)
      |
  element.json, modal.json, orientations.json, aero_sections.json, viv_parameters.json
      |
  WAWI (buffeting) + VIV code
 
NOTE ON SECTION ASSIGNMENT
---------------------------
section_assignment_list in this script is EMPTY (no .extend() calls).
This is intentional -- build_wawi_jsons_2_5.py reads section assignments
directly from the INP file and maps bridge deck elements (bdfull_31xx/34xx)
based on x-coordinate sorting. You do NOT need to populate
section_assignment_list here.
"""
 
 
# ==============================================================================
# STEP 0 -- IMPORT LIBRARIES AND SET FILE PATHS
# ==============================================================================
#
# sys.path.append adds the WAWI folder to Abaqus's Python 2.7 environment
# so that 'import wawi.ext.abq' works inside Abaqus.
#
# savefolder is the directory where the output files are saved after running.
# This directory MUST exist beforehand.

from sys import path
from collections import OrderedDict

path.append(r"C:\Users\Lenovo\Documents\Programmering master\wawi-main")
savefolder = r"C:\Users\Lenovo\Documents\Programmering master\YSB\AbaqustoWAWI\Exctracted_files"

# NOTE: Only linear beam elements (B31) are supported.
# Quadratic elements (B32) will cause errors in get_element_matrices().

import wawi.ext.abq
import json
import numpy as np
from collections import Counter


# ==============================================================================
# STEP 1 -- CONNECT TO THE ABAQUS ODB AND DEFINE THE MODAL STEP
# ==============================================================================
#
# get_db('odb') retrieves the ODB file currently open in the Abaqus viewport.
# If no ODB is open, a RuntimeError is raised.
#
# step_obj points to the step named 'Modal' in the ODB.
# This step contains all modal frames (one per eigenmode):
#   Frame 0 = undeformed reference state
#   Frame 1 = Mode 1
#   Frame 2 = Mode 2
#   etc.

db = wawi.ext.abq.get_db('odb')
if db is None:
    raise RuntimeError("No ODB is displayed in the viewport. Open an ODB in Abaqus first.")

#%% Definitions
frequency_step = 'Modal'
step_obj = db.steps[frequency_step]


# ==============================================================================
# STEP 2 -- DEFINE INSTANCE NAMES AND COARSE SECTION ASSIGNMENTS
# ==============================================================================
#
# The Abaqus model contains four instances (parts) in the Assembly.
# The names MUST match exactly the instance names in the Abaqus Assembly.
# The ORDER here determines which global element IDs each instance receives:
#
#   FOUNDAITON_FULL-1:  elements  1 -  6   (6 elements)
#   COLUMN_LEFT-1:      elements  7 - 16   (10 elements)
#   COLUMN_RIGHT-1:     elements 17 - 26   (10 elements)
#   BD_FULL-1:          elements 27 - 58   (32 elements)
#
# INSTANCE_SECTION provides a coarse section name for each instance.
# Since section_assignment_list is not populated here (see STEP 4),
# this dict serves only as documentation of intent.
# build_wawi_jsons_2_5.py reads section assignments from the INP file instead.

instance_names = [
    'FOUNDAITON_FULL-1',
    'COLUMN_LEFT-1',
    'COLUMN_RIGHT-1',
    'BD_FULL-1']

INSTANCE_SECTION = {
    'FOUNDAITON_FULL-1': 'foundation',
    'COLUMN_LEFT-1':     'left_column',
    'COLUMN_RIGHT-1':    'right_column',
    'BD_FULL-1':         'deck',    # mapped to bdfull_31xx/34xx in build_wawi_jsons_2_5.py
}



# ==============================================================================
# STEP 3 -- EXTRACT NODES AND ELEMENTS FROM ALL FOUR INSTANCES
# ==============================================================================
#
# For EACH instance the following is done:
#
#   A) Create a temporary element set 'ALL_ELEMENTS_TEMP' containing ALL
#      elements in the instance. Abaqus requires sets as input to
#      get_element_matrices -- raw element lists are not accepted.
#      Checks whether the set already exists to avoid duplicates.
#
#   B) get_element_matrices(region, obj=part) returns two numpy arrays:
#
#        node_matrix:     shape (n_nodes, 4)
#                         column 0: local node ID
#                         column 1: X coordinate [mm]
#                         column 2: Y coordinate [mm]
#                         column 3: Z coordinate [mm]
#
#        element_matrix:  shape (n_elements, 3)
#                         column 0: local element ID
#                         column 1: local ID of node 1
#                         column 2: local ID of node 2
#
#      IDs are LOCAL per instance -- the foundation starts from 1,
#      the left column also starts from 1, etc.
#
#   C) create_list_of_nodes(part, node_labels) creates a Python list of
#      Abaqus Node objects. These are used in STEP 5 to retrieve mode
#      shape values. The ORDER must match node_matrix.
#
# Data from all four instances is collected in lists for further processing.

setname = 'ALL_ELEMENTS_TEMP'
all_node_matrices    = [] # one node_matrix per instance
all_element_matrices = [] # one element_matrix per instance
all_nodes            = [] # flat list of Abaqus Node objects (all instances)


for inst_name in instance_names:
    part = db.rootAssembly.instances[inst_name]
    
    # Create set if it does not exist from a previous run
    if setname not in part.elementSets.keys():
        part.ElementSet(setname, part.elements)
    region = part.elementSets[setname]
    
    node_matrix, element_matrix = wawi.ext.abq.get_element_matrices(region, obj=part)
    node_labels = node_matrix[:, 0]
    nodes = wawi.ext.abq.create_list_of_nodes(part, node_labels)
    
    all_node_matrices.append(node_matrix)
    all_element_matrices.append(element_matrix)
    all_nodes.extend(nodes)     # flat list -- order is critical


# ==============================================================================
# STEP 4 -- GLOBAL RENUMBERING OF NODES AND ELEMENTS
# ==============================================================================
#
# THE PROBLEM: Each instance has local IDs starting from 1.
#   Foundation node 1 and left column node 1 are DIFFERENT nodes
#   but share the same ID. WAWI requires globally unique IDs.
#
# THE SOLUTION: For each instance all IDs are shifted by an accumulated
#   offset so they do not overlap with the previous instance.
#
# EXAMPLE of renumbering (simplified):
#
#   Instance           Nodes (local)  Offset  Nodes (global)
#   ─────────────────────────────────────────────────────────
#   FOUNDAITON_FULL-1  1-6            +0      1-6
#   COLUMN_LEFT-1      1-11           +6      7-17
#   COLUMN_RIGHT-1     1-11           +17     18-28
#   BD_FULL-1          1-34           +28     29-62
#
# id_map = {old_ID -> new_ID} is used to update the node references
#   in element_matrix (columns 1 and 2) to the new global IDs.
#   Without this, element nodes would point to wrong nodes after merging.
#
# section_assignment_list is initialised here but NOT populated --
#   build_wawi_jsons_2_5.py handles section assignments from the INP file.

node_offset = 0
elem_offset = 0
renumbered_node_matrices = []
renumbered_elem_matrices = []
section_assignment_list  = [] # intentionally empty -- see note at top

for inst_name, nm, em in zip(instance_names, all_node_matrices, all_element_matrices):
    nm_new = nm.copy()
    em_new = em.copy()

    # Compute new global node IDs and build lookup table
    old_node_ids = nm[:, 0].astype(int)
    new_node_ids = np.arange(node_offset + 1, node_offset + 1 + len(old_node_ids))
    id_map = dict(zip(old_node_ids, new_node_ids)) # {old: new}

    # Update node ID column with new global IDs
    nm_new[:, 0] = new_node_ids
    
    # Update element ID and node references (columns 1 and 2)
    em_new[:, 0] = np.arange(elem_offset + 1, elem_offset + 1 + len(em))
    em_new[:, 1] = np.array([id_map[int(n)] for n in em[:, 1]])
    em_new[:, 2] = np.array([id_map[int(n)] for n in em[:, 2]])

    section_assignment_list.extend([INSTANCE_SECTION[inst_name]] * len(em))
    print("  {}: {} elementer -> section_assignment now {} entries".format(
    inst_name, len(em), len(section_assignment_list)))
    
    renumbered_node_matrices.append(nm_new)
    renumbered_elem_matrices.append(em_new)
    node_offset += len(old_node_ids)    # offset for next instance
    elem_offset += len(em)              # offset for next instance

# Merge all instance matrices into one global matrix
node_matrix_full = np.vstack(renumbered_node_matrices)      # shape (62, 4)
element_matrix_full = np.vstack(renumbered_elem_matrices)   # shape (58, 3)


# ==============================================================================
# STEP 4b -- TOPOLOGY VALIDATION
# ==============================================================================
#
# Three checks to catch errors in the renumbering:
#
#   1. NODE ORDER: all_nodes[0].label should match
#      all_node_matrices[0][0,0] and node_matrix_full[0,0] == 1.
#      If these do not agree, the order of Node objects (all_nodes)
#      is inconsistent with the matrices -- this will produce wrong
#      mode shapes in STEP 6.
#
#   2. ELEMENT-NODE REFERENCES: all node references in element_matrix_full
#      must exist in node_matrix_full. If not, the renumbering has
#      introduced invalid node IDs.
#
#   3. UNIQUENESS: no duplicate node IDs or element IDs.

print("First node in all_nodes, label:", all_nodes[0].label)
print("First node in node_matrix_full, ID:", int(node_matrix_full[0, 0]))
print("First node in all_node_matrices[0], original ID:", int(all_node_matrices[0][0, 0]))
# All three should print 1 for a correct run

valid_node_ids = set(node_matrix_full[:, 0].astype(int))
for row in element_matrix_full:
    assert int(row[1]) in valid_node_ids, "Node {} not found!".format(int(row[1]))
    assert int(row[2]) in valid_node_ids, "Node {} not found!".format(int(row[2]))
print("OK: All element nodes exsist in node_matrix")

node_ids = node_matrix_full[:, 0]
elem_ids = element_matrix_full[:, 0]
if len(node_ids) != len(np.unique(node_ids)):
    print("WARNING: {} duplicate node-IDs!".format(len(node_ids) - len(np.unique(node_ids))))
else:
    print("OK: All node-IDs are unique")
if len(elem_ids) != len(np.unique(elem_ids)):
    print("WARNING: {} duplicate node-IDs!".format(len(elem_ids) - len(np.unique(elem_ids))))
else:
    print("OK: All element-IDs are unique")

# Print element distribution per instance for reference
print("")
print("=== Element-ranges per instance ===")
start = 1
for inst_name, em in zip(instance_names, renumbered_elem_matrices):
    end = start + len(em) - 1
    print("  {}: element {} -> {}".format(inst_name, start, end))
    start = end + 1


# ==============================================================================
# STEP 4c -- SAVE element_raw.json
# ==============================================================================
#
# element_raw.json contains three fields:
#
#   node_matrix:        list of lists, shape (62, 4)
#                       [node_ID_global, X_mm, Y_mm, Z_mm]
#                       Used by build_wawi_jsons_2_5.py to compute element
#                       lengths, cross-section properties and orientations.
#
#   element_matrix:     list of lists, shape (58, 3)
#                       [elem_ID_global, node1_ID_global, node2_ID_global]
#                       Defines the topology -- which nodes each element connects.
#
#   section_assignment: list of 58 strings (EMPTY for now)
#                       build_wawi_jsons_2_5.py reads section assignments from
#                       the INP file and ignores this list for deck elements.

el_data = dict(
    node_matrix=node_matrix_full.tolist(),
    element_matrix=element_matrix_full.tolist(),
    section_assignment=section_assignment_list      # empty list -- intentional
)
with open(savefolder + '/element_raw.json', 'w') as f:
    json.dump(el_data, f)


# ==============================================================================
# STEP 5 -- RETRIEVE NATURAL FREQUENCIES AND MODAL MASS
# ==============================================================================
#
# get_modal_parameters() reads from the ODB history data:
#   EIGFREQ -- natural frequencies in Hz for all computed modes
#   GM      -- generalised (modal) mass for each mode
#
# If GM is not present in the ODB, mass normalisation with GM = 1 tonne
# per mode is assumed (which corresponds to Abaqus default behaviour).
#
# fn:  numpy array of natural frequencies [Hz], shape (n_modes,)
#      Example: [0.18363, 0.30838, 0.63979, 0.68997]
#
# m:   numpy array of modal mass [tonne], shape (n_modes,)
#      Example: [1.0, 1.0, 1.0, 1.0]
#      (all 1.0 means mass normalisation was used)
#
# omega_n = fn x 2*pi converts from Hz to rad/s, which is what WAWI expects.

fn, m = wawi.ext.abq.get_modal_parameters(frequency_step)


# ==============================================================================
# STEP 6 -- RETRIEVE MODE SHAPES FOR ALL NODES (U AND UR)
# ==============================================================================
#
# get_nodal_phi() retrieves mode shape values for all nodes in all_nodes.
# For each modal frame (Mode 1, 2, ..., n) and each node:
#
#   U  -- translation: [UX, UY, UZ]   (3 components per node)
#   UR -- rotation:    [URX, URY, URZ] (3 components per node)
#
# With flatten_components=True these are flattened to one long vector per mode:
#   [UX_n1, UY_n1, UZ_n1, URX_n1, URY_n1, URZ_n1,
#    UX_n2, UY_n2, UZ_n2, URX_n2, URY_n2, URZ_n2,
#    ...
#    UX_n62, ..., URZ_n62]
#
# The result phi_full_disp is a numpy array with shape (n_dofs, n_modes):
#   n_dofs  = 62 nodes x 6 components = 372
#   n_modes = 4 (number of computed natural frequencies)
#
# Units: mm/sqrt(tonne) for U,  rad/sqrt(tonne) for UR
# Physical displacement: u(x,t) = phi(x) * eta(t), where eta has unit sqrt(tonne)

phi_full_disp = wawi.ext.abq.get_nodal_phi(
    step_obj, 
    all_nodes,              # CRITICAL: order must match the renumbering in STEP 4
    flatten_components=True, 
    field_outputs=['U', 'UR']
)
# phi_full_disp.shape = (372, 4)


# ==============================================================================
# STEP 7 -- RETRIEVE SECTION FORCES FOR COLUMN ELEMENTS (SF AND SM)
# ==============================================================================
#
# This step retrieves the mode shape contribution to section forces (SF) and
# section moments (SM) for all column elements.
#
# Why only the columns?
#   Section forces are used to compute force/moment at the column base
#   from a known tip displacement. The bridge deck does not need this.
#
# Order in all_column_elements:
#   Left column:   10 elements (global elem 7-16)
#   Right column:  10 elements (global elem 17-26)
#   Total:         20 elements
#
# get_element_phi() retrieves SF and SM at the INTEGRATION POINT (midpoint)
# of each element via values[0].data. For B31 there is one integration point.
#
# Abaqus SF/SM output order for B31 in space:
#   SF1 -- Axial normal force                [N/sqrt(tonne)]
#   SF2 -- Transverse shear in local 2-dir.  [N/sqrt(tonne)]
#   SF3 -- Transverse shear in local 1-dir.  [N/sqrt(tonne)]  (NB: local 1, not 3!)
#   SM1 -- Bending moment about local 1-axis [N*mm/sqrt(tonne)]
#   SM2 -- Bending moment about local 2-axis [N*mm/sqrt(tonne)]
#   SM3 -- Twisting moment about beam axis   [N*mm/sqrt(tonne)]
#
# For our column (t = global Y, n1 = [0,0,-1] = local 2 = global -Z):
#   SF1 -> axial load (vertical)          -- dominant for vertical VIV
#   SM1 -> bending moment about global -Z -- dominant for vertical VIV
#   SF2 -> horizontal shear (wind dir.)   -- dominant for horizontal buffeting
#
# Result phi_forces: shape (120, 4)
#   120 = 20 elements x 6 force components
#     4 = number of modes
#
# Row order:
#   rows  0- 5:  left column element 0 (lowest, Y~13804 mm) SF1,SF2,SF3,SM1,SM2,SM3
#   rows  6-11:  left column element 1
#   ...
#   rows 54-59:  left column element 9 (highest, Y~49876 mm)
#   rows 60-65:  right column element 0
#   ...
#   rows 114-119: right column element 9

all_column_elements = []
for inst_name in ['COLUMN_LEFT-1', 'COLUMN_RIGHT-1']:
    part = db.rootAssembly.instances[inst_name]
    if setname not in part.elementSets.keys():
        part.ElementSet(setname, part.elements)
    region = part.elementSets[setname]
    _, em = wawi.ext.abq.get_element_matrices(region, obj=part)
    elements = wawi.ext.abq.create_list_of_elements(part, em[:, 0].astype(int))
    all_column_elements.extend(elements)

phi_forces = wawi.ext.abq.get_element_phi(
    step_obj,
    all_column_elements,
    field_outputs=['SF', 'SM'],  # Section forces, moments and transverse shear forces: ['SF1','SF2','SF3','SM1','SM2','SM3'] 
    flatten_components=True                              
)
# phi_forces.shape = (120, 4)

# ==============================================================================
# STEP 7b -- RETRIEVE SECTION FORCES FOR BRIDGE DECK ELEMENTS NEAR PIER
# ==============================================================================
#
# Exports SF/SM for the 4 deck elements closest to the pier.
#
# Geometry verified (2605_FINISHED.odb):
#   BD_FULL-1 local numbering starts at the LEFT tip (x=-68000 mm).
#   Elements OVER THE PIER (bdfull_3115_bdcenter) have SMALLEST |x_mid|:
#     local 29 -> global 55 -> x_mid =  -4375 mm  (left of pier,  nearest column top)
#     local 30 -> global 56 -> x_mid =  -1375 mm  (left of pier,  2nd nearest)
#     local 31 -> global 57 -> x_mid =  +1375 mm  (right of pier, 2nd nearest)
#     local 32 -> global 58 -> x_mid =  +4375 mm  (right of pier, nearest column top)
#
# SF/SM component interpretation for deck B31 elements (e3=[0,1,0]):
#   SF1: axial force along deck (x-direction)      [N/sqrt(t)]
#   SF2: shear force (consistent sign, sym. modes) [N/sqrt(t)]
#   SF3: ~zero for vertical modes
#   SM1: DOMINANT bending moment at pier           [N*mm/sqrt(t)]
#   SM2: ~zero (verified from output)
#   SM3: secondary bending moment
#
# Note: SM1 is dominant, not SM2. Verified from ODB output.

bd_part = db.rootAssembly.instances['BD_FULL-1']

setname_bd = 'ALL_BD_ELEMENTS_TEMP'
if setname_bd not in bd_part.elementSets.keys():
    bd_part.ElementSet(setname_bd, bd_part.elements)
region_bd = bd_part.elementSets[setname_bd]

# Hardcoded based on geometry verification -- elements over the pier columns
# BD_FULL local numbering: 1=left tip, 29-32=center over pier, 32=right tip end
pier_elem_ids = [29, 30, 31, 32]
print("\nDeck elements at pier (hardcoded, geometry verified):")
print("  local IDs : {}".format(pier_elem_ids))
print("  global IDs: {}".format([26 + i for i in pier_elem_ids]))
print("  x_mid [m] : [-4.375, -1.375, +1.375, +4.375]")

pier_elements = wawi.ext.abq.create_list_of_elements(bd_part, pier_elem_ids)

phi_deck_pier = wawi.ext.abq.get_element_phi(
    step_obj,
    pier_elements,
    field_outputs=['SF', 'SM'],
    flatten_components=True
)
# phi_deck_pier.shape = (24, 4) -- 4 elements x 6 components x 4 modes
# Row layout per element: SF1, SF2, SF3, SM1, SM2, SM3
print("phi_deck_pier.shape = {}".format(phi_deck_pier.shape))

comp_labels = ['SF1', 'SF2', 'SF3', 'SM1', 'SM2', 'SM3']
print("\nDeck at pier -- all components, mode 2 (index 1):")
for i, eid in enumerate(pier_elem_ids):
    print("  local elem {} (global {}):".format(eid, 26 + eid))
    for j, label in enumerate(comp_labels):
        val = phi_deck_pier[i * 6 + j, 1]
        unit = 'N/sqrt(t)' if label.startswith('SF') else 'N*mm/sqrt(t)'
        print("    {}: {:+.4e} {}".format(label, val, unit))
print("\nDeck at pier -- SM1 (dominant moment), mode 4 (index 3):")
for i, eid in enumerate(pier_elem_ids):
    sm1 = phi_deck_pier[i * 6 + 3, 3]  # SM1, mode 4
    sf2 = phi_deck_pier[i * 6 + 1, 3]  # SF2, mode 4
    print("  local elem {} (global {}): SM1={:+.4e}, SF2={:+.4e}".format(
        eid, 26+eid, sm1, sf2))
        
# ==============================================================================
# STEP 8 -- BUILD AND SAVE modal_raw.json
# ==============================================================================
#
# modal_raw.json contains four fields:
#
#   omega_n:  list of 4 angular frequencies [rad/s]
#             = fn [Hz] x 2*pi
#             Example: [1.1538, 1.9376, 4.0199, 4.3352]
#
#   m:        list of 4 modal masses [tonne]
#             Example: [1.0, 1.0, 1.0, 1.0]
#
#   phi:      dict with two keys:
#
#     "full":    mode shapes for all DOFs, shape (372, 5)
#                Used by WAWI for load projection and response projection.
#                Units: mm/sqrt(tonne) for U,  rad/sqrt(tonne) for UR
#
#     "forces":  section forces for column elements, shape (120, 5)
#                Used to compute column forces from tip displacement.
#                Units: N/sqrt(tonne) for SF,  N*mm/sqrt(tonne) for SM
#
# This file is RAW DATA -- build_wawi_jsons_2_5.py reformats it into
# the WAWI-format modal.json with correct field names and unit checks.

with open(savefolder + '/modal_raw.json', 'w') as f:
    json.dump(dict(
        omega_n=(fn * 2 * np.pi).tolist(),
        m=m.tolist(),
        phi=dict(
            full=phi_full_disp.tolist(),
            forces=phi_forces.tolist(),        # column SF/SM (existing)
            deck_pier=phi_deck_pier.tolist(),  # NEW: deck SF/SM at pier
        ),
        pier_elem_ids=pier_elem_ids,                              # local IDs [29,30,31,32]
        pier_elem_x=[-4375.0, -1375.0, 1375.0, 4375.0],           # x-midpoints [mm]
    ), f)

print("\n=== Export completed ===")
print("Saved in: " + savefolder)
