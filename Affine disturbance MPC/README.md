# Affine Disturbance MPC Project

## Project Overview

This project implements Affine Disturbance Feedback (ADF) Model Predictive Control (MPC), with a focus on worst-case robust MPC.

## Directory Structure

The project is organized into three main categories:

### 1. Set Computation (`set_computation/`)
Contains all set computation related files, including:
- Omega set computations (ADF controllable, analytical, open-loop shrunk)
- Reachable sets visualization
- CIS (Controlled Invariant Set) computations
- Related Python scripts and result images

**Files:**
- `omega/` - Omega set computation scripts and results
  - `omega_adf_controllable.py` + `omega_adf_controllable_sets.png`
  - `omega_analytical.py`
  - `omega_open_loop_shrunk.py` + `omega_open_loop_shrunk_sets.png`
  - `tbxmanager.m`
- `compare.py` - Comparison scripts
- `max_CIS.py` - Maximum CIS computation
- `omega_projection.py` - Omega projection
- `mrcis_computation.png` - MRCIS computation results
- `omega_reachable_sets.png` - Reachable sets visualization
- `test1tra.png` - Test trajectory results

### 2. MPC Control (`mpc_control/`)
Contains all MPC related files, including:
- Worst-case MPC implementation scripts
- Log files from MPC simulations
- Tube comparison results
- Visualization scripts

**Files:**
- `mpc_worst_case_L0.py` - Worst-case MPC implementation (L0 version)
- `mpc_worst_case_new.py` - Updated worst-case MPC implementation
- `mpc_robust_L0_log.txt` - Log file from L0 robust MPC
- `mpc_robust_fixed_log.txt` - Log file from fixed robust MPC
- `mpc_robust_fixed.png` - Fixed robust MPC results visualization
- `tube_visualization.py` - Tube visualization script
- `tube_comparison_from_logs.pdf` - Tube comparison results
- `two_logs_comparison.pdf` - Comparison of two log files

### 3. Course Materials (`course_materials/`)
Contains theoretical materials and lecture slides:

**Files:**
- `MPC_TD3.pdf` - MPC TD3 document
- `MPC_lecture_slides_5.pdf` - MPC lecture slides
- `script_P4.m` - MATLAB script P4
- `script_P4_modifiedVersion.m` - Modified version of script P4
- `startup.m` - MATLAB startup script
- `test_1_tra.m` - Test trajectory MATLAB script
- `matlab.mat` - MATLAB data file

### 4. Root Level Files
- `README.md` - This file
- `requirements.txt` - Python dependencies
- `results/` - Original results directory (kept for reference)
- `theory/` - Original theory directory (kept for reference)

## Environment Setup

### Using Virtual Environment

To activate the virtual environment, run:

```bash
source mpc_env/bin/activate
```

After activation, `(mpc_env)` will appear in your command prompt.

### Running MPC Code

With the environment activated:

```bash
python mpc_control/mpc_worst_case_new.py
```

### Deactivating Virtual Environment

When done, deactivate with:

```bash
deactivate
```

### Recreating Environment

To recreate this environment on another machine:

```bash
python -m venv mpc_env
source mpc_env/bin/activate
pip install -r requirements.txt
```

## Installed Packages

The virtual environment includes:
- **numpy**: Numerical computations
- **casadi**: Optimization solving
- **matplotlib**: Plotting and visualization