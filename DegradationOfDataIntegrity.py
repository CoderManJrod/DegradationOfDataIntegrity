# ============================================================
# Project 4 - Degradation of Data Integrity
# Course:     CST-305 Modeling & Simulation
# Author:     Jared Walker
# Date:       Spring 2026
# Packages:   numpy, scipy, matplotlib
# Approach:   Build matrix A from flow rates in each problem,
#             compute eigenvalues, solve the ODE system via
#             scipy solve_ivp, and plot x(t) for each processor.
# ============================================================

import numpy as np
from scipy.integrate import solve_ivp
from scipy.linalg import expm, eigvals
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches

# ─────────────────────────────────────────────────────────────
# HELPER: Build and solve an ODE system  x' = A*x
# ─────────────────────────────────────────────────────────────
def solve_ode_system(A, x0, t_span, t_eval, label="System"):
    """
    Solves  x'(t) = A * x(t)  using scipy solve_ivp (RK45).

    Parameters
    ----------
    A      : ndarray  – coefficient matrix
    x0     : ndarray  – initial conditions
    t_span : tuple    – (t_start, t_end) in seconds
    t_eval : ndarray  – time points for output
    label  : str      – name used in console output

    Returns
    -------
    t, y   : time array and solution array (n_states x n_times)
    """
    def ode(t, x):
        return A @ x                         # x' = A * x

    result = solve_ivp(ode, t_span, x0,
                       t_eval=t_eval, method='RK45', rtol=1e-9)
    print(f"\n{'='*55}")
    print(f"  {label}")
    print(f"{'='*55}")
    print(f"  Matrix A:\n{A}")
    print(f"\n  Eigenvalues of A:")
    for i, lam in enumerate(sorted(eigvals(A).real)):
        print(f"    λ{i+1} = {lam:.6f}")
    print(f"\n  Initial conditions x(0): {x0}")
    print(f"  Integration: {t_span[0]}s → {t_span[1]}s")
    print(f"  Solver status: {'Success' if result.success else 'FAILED'}")
    return result.t, result.y


# ─────────────────────────────────────────────────────────────
# PART 1 – Three processors A, B, C
# ─────────────────────────────────────────────────────────────
# Flow rates (MB/s) from figure, expressed as fractions of 100 MB:
#   A -> B : 6/100 = 0.06     B -> A : 2/100 = 0.02
#   B -> C : 5/100 = 0.05     C -> B : 1/100 = 0.01
#   C -> network : 4/100 = 0.04  (loss/exit)
#   External into A : treated as part of steady drive (f(t)=0 assumption)
#
# ODE system (I/O data only — 25 MB each at t=0):
#   x1' = -0.06*x1 + 0.02*x2
#   x2' =  0.06*x1 - 0.07*x2 + 0.01*x3
#   x3' =            0.05*x2  - 0.05*x3

A_part1 = np.array([
    [-0.06,  0.02,  0.00],
    [ 0.06, -0.07,  0.01],
    [ 0.00,  0.05, -0.05]
])

x0_part1 = np.array([25.0, 25.0, 25.0])   # MB of I/O data at t=0
t_eval1  = np.linspace(0, 200, 2000)

t1, y1 = solve_ode_system(
    A_part1, x0_part1,
    t_span=(0, 200), t_eval=t_eval1,
    label="Part 1 — Three-Processor System (A, B, C)"
)

# Print matrix exponential at t=50 as sample
print(f"\n  e^(A*50) sample:\n{expm(A_part1 * 50).round(4)}")


# ─────────────────────────────────────────────────────────────
# PART 2 – Closed two-processor system A, B
# ─────────────────────────────────────────────────────────────
# Flow rates from figure:
#   B -> A : 3 MB/s  →  3/100 = 0.03
#   A -> B : 2 MB/s  →  2/100 = 0.02
#
# ODE system:
#   x1' = -0.02*x1 + 0.03*x2
#   x2' =  0.02*x1 - 0.03*x2
#
# Closed system: x1(t) + x2(t) = 200 MB (conserved) for all t.
#
# IVP from assignment: x(0)=1, x'(0)=-1
# Interpretation: scalar IVP on the combined state magnitude.

A_part2 = np.array([
    [-0.02,  0.03],
    [ 0.02, -0.03]
])

# Physical ICs: both processors start at 100 MB
x0_part2_physical = np.array([100.0, 100.0])

# Assignment IVP: x(0)=1, x'(0)=-1 (unit-normalized / abstract)
x0_part2_ivp = np.array([1.0, -1.0])

t_eval2 = np.linspace(0, 400, 2000)

t2, y2 = solve_ode_system(
    A_part2, x0_part2_physical,
    t_span=(0, 400), t_eval=t_eval2,
    label="Part 2 — Closed Two-Processor System (A, B) — Physical ICs"
)

t2b, y2b = solve_ode_system(
    A_part2, x0_part2_ivp,
    t_span=(0, 400), t_eval=t_eval2,
    label="Part 2 — IVP  x(0)=1, x'(0)=-1 (matrix method)"
)

# Analytical: eigenvalues 0 and -0.05
# x(t) = c1*v1 + c2*v2*e^(-0.05t)
# v1 (λ=0): [3,2]/5    v2 (λ=-0.05): [1,-1]
lam2     = -0.05
print("\n  Analytical solution for physical ICs (x0=[100,100]):")
print("    x1(t) = 120 - 20·e^(-0.05t)")
print("    x2(t) =  80 + 20·e^(-0.05t)")
print(f"    Steady state: x1*=120 MB, x2*=80 MB")
print(f"    Total conserved: {x0_part2_physical.sum()} MB")


# ─────────────────────────────────────────────────────────────
# PLOTS
# ─────────────────────────────────────────────────────────────
plt.style.use('dark_background')

# ── Figure 1: Part 1 solution ──
fig1, ax = plt.subplots(figsize=(9, 5), facecolor='#0e0f13')
ax.set_facecolor('#0e0f13')
colors = ['#e8a94a', '#5b8dd9', '#7ec8a0']
labels = ['x₁(t) — Processor A (I/O)', 'x₂(t) — Processor B (I/O)',
          'x₃(t) — Processor C (I/O)']
for i in range(3):
    ax.plot(t1, y1[i], color=colors[i], lw=2.2, label=labels[i])
ax.set_xlabel('Time (seconds)', fontsize=12)
ax.set_ylabel('I/O Data (MB)', fontsize=12)
ax.set_title('Part 1: Data Degradation — Three Processors (x\'= Ax, f(t)=0)',
             fontsize=11, pad=8)
ax.legend(fontsize=9)
ax.grid(True, color='#1e2030', ls='--', alpha=0.6)
plt.tight_layout()
plt.savefig('part1_solution.png', dpi=150, facecolor='#0e0f13')
print("\n  Saved: part1_solution.png")

# ── Figure 2: Part 2 physical solution ──
fig2, ax = plt.subplots(figsize=(9, 5), facecolor='#0e0f13')
ax.set_facecolor('#0e0f13')
ax.plot(t2, y2[0], color='#e8a94a', lw=2.5, label='x₁(t) — Processor A')
ax.plot(t2, y2[1], color='#5b8dd9', lw=2.5, label='x₂(t) — Processor B')
ax.axhline(120, color='#e8a94a', lw=1, ls='--', alpha=0.4)
ax.axhline(80,  color='#5b8dd9', lw=1, ls='--', alpha=0.4)
ax.text(340, 121.5, 'x₁* = 120 MB', color='#e8a94a', fontsize=9)
ax.text(340, 81.5,  'x₂* = 80 MB',  color='#5b8dd9', fontsize=9)
ax.set_xlabel('Time (seconds)', fontsize=12)
ax.set_ylabel('I/O + Data (MB)', fontsize=12)
ax.set_title('Part 2: Closed System — x₁(t) and x₂(t), x(0)=[100,100]',
             fontsize=11, pad=8)
ax.legend(fontsize=10)
ax.grid(True, color='#1e2030', ls='--', alpha=0.6)
ax.set_ylim(60, 145)
plt.tight_layout()
plt.savefig('part2_solution.png', dpi=150, facecolor='#0e0f13')
print("  Saved: part2_solution.png")

# ── Figure 3: Part 2 IVP solution ──
fig3, ax = plt.subplots(figsize=(9, 5), facecolor='#0e0f13')
ax.set_facecolor('#0e0f13')
ax.plot(t2b, y2b[0], color='#e8a94a', lw=2.5, label='x₁(t)  [IVP: x(0)=1]')
ax.plot(t2b, y2b[1], color='#5b8dd9', lw=2.5, label='x₂(t)  [IVP: ẋ(0)=−1]')
ax.set_xlabel('Time (seconds)', fontsize=12)
ax.set_ylabel('State (normalized)', fontsize=12)
ax.set_title('Part 2(d): IVP Solution  x(0)=1, ẋ(0)=−1  via Matrix Method',
             fontsize=11, pad=8)
ax.legend(fontsize=10)
ax.grid(True, color='#1e2030', ls='--', alpha=0.6)
plt.tight_layout()
plt.savefig('part2_ivp.png', dpi=150, facecolor='#0e0f13')
print("  Saved: part2_ivp.png")

plt.show()
print("\nDone. All figures displayed and saved.")