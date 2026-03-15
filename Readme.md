# Project 4 — Degradation of Data Integrity

**Course:** CST-305: Principles of Modeling and Simulation Lecture & Lab
**Author:** Jared Walker  
**Semester:** Spring 2026  
**University:** Grand Canyon University

---

## Overview

This project uses a system of first-order Ordinary Differential Equations (ODEs) to model the degradation and exchange of I/O data across digital processor systems. Two scenarios are implemented:

- **Part 1:** Three processors (A, B, C) with external input/output and inter-processor data flow
- **Part 2:** Two processors (A, B) in a closed loop — no external data in or out

The code solves `x'(t) = Ax(t)` for each system, computes eigenvalues of matrix A, calculates the matrix exponential `e^(At)`, and visualizes the solutions.

---

## Requirements

- Python 3.8+
- numpy
- scipy
- matplotlib

---

## Installation

1. **Clone or download** this repository to your local machine.

2. **Install dependencies** using pip:

```bash
pip install numpy scipy matplotlib
```

3. *(Optional)* Create a virtual environment first:

```bash
python -m venv venv
source venv/bin/activate      # macOS / Linux
venv\Scripts\activate         # Windows
pip install numpy scipy matplotlib
```

---

## Running the Program

```bash
python degradation.py
```

The program will:
1. Print matrix A, eigenvalues, and solver status for both parts to the console
2. Generate and display three figures:
   - `part1_solution.png` — Part 1: x₁(t), x₂(t), x₃(t) for processors A, B, C
   - `part2_solution.png` — Part 2: x₁(t), x₂(t) for the closed system (physical ICs)
   - `part2_ivp.png`      — Part 2(d): IVP solution with x(0)=1, ẋ(0)=-1
3. Save all figures as PNG files in the current directory

---

## Output Description

| File | Description |
|------|-------------|
| `part1_solution.png` | I/O data (MB) vs time for 3-processor system |
| `part2_solution.png` | I/O data (MB) vs time — closed 2-processor system |
| `part2_ivp.png` | Normalized state vs time — IVP x(0)=1, xdot(0)=-1 |

Console output includes matrix A, eigenvalues, initial conditions, solver status, and analytical steady-state solution.

---

## Mathematical Summary

### Part 1 — Matrix A (3x3)
```
A = [ -0.06   0.02   0.00 ]
    [  0.06  -0.07   0.01 ]
    [  0.00   0.05  -0.05 ]

Eigenvalues:  L1 = -0.1054,  L2 = -0.0532,  L3 = -0.0214
```
All eigenvalues are real and negative: system is stable; I/O data decays to zero.

### Part 2 — Matrix A (2x2)
```
A = [ -0.02   0.03 ]
    [  0.02  -0.03 ]

Eigenvalues:  L1 = 0,  L2 = -0.05
```
L1 = 0 reflects conservation of total data (x1 + x2 = 200 MB always).
L2 = -0.05 governs exponential approach to steady state.

---

## References

- Boyce, W. E., & DiPrima, R. C. (2012). *Elementary Differential Equations and Boundary Value Problems* (10th ed.). Wiley.
- SciPy Documentation: https://docs.scipy.org/doc/scipy/reference/integrate.html
- NumPy Linear Algebra: https://numpy.org/doc/stable/reference/routines.linalg.html
- Matplotlib Documentation: https://matplotlib.org/stable/index.html
