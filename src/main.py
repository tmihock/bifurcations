
# Bifurcation Finder and Visualizer
# Finds and plots bifurcation diagrams for 2D systems
# With two parameters, using the Jacobian to classify stability.

# Usage: Edit the Equation and Settings sections at the bottom

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from scipy.optimize import fsolve
import sympy as sp


# Core engine
def find_bifurcations_2d(f_expr, g_expr, x_sym, y_sym, a_sym, b_sym,
                          a_range, b_range, xy_search_range,
                          n_a=60, n_b=60, n_ic=6):
    # Parameters:
    # f_expr, g_expr: sympy expressions in x_sym, y_sym, a_sym, b_sym
    # x_sym, y_sym: sympy symbols for state variables
    # a_sym, b_sym: sympy symbols for the two parameters
    # a_range: (alpha_min, alpha_max)
    # b_range: (beta_min,  beta_max)
    # xy_search_range: (xy_min, xy_max) — square search window for equilibria
    # n_a, n_b: grid resolution for parameter sweep
    # n_ic: number of initial conditions per axis for root search

    # Building fast numeric functions
    f_num = sp.lambdify((x_sym, y_sym, a_sym, b_sym), f_expr, "numpy")
    g_num = sp.lambdify((x_sym, y_sym, a_sym, b_sym), g_expr, "numpy")

    # Jacobian entries (symbolic, then lambdified)
    J_exprs = [
        sp.diff(f_expr, x_sym), sp.diff(f_expr, y_sym),
        sp.diff(g_expr, x_sym), sp.diff(g_expr, y_sym),
    ]
    J_num = [sp.lambdify((x_sym, y_sym, a_sym, b_sym), e, "numpy")
             for e in J_exprs]

    def system_vec(xy, a, b):
        return [f_num(xy[0], xy[1], a, b),
                g_num(xy[0], xy[1], a, b)]

    def jacobian_matrix(x, y, a, b):
        return np.array([[J_num[0](x, y, a, b), J_num[1](x, y, a, b)],
                         [J_num[2](x, y, a, b), J_num[3](x, y, a, b)]],
                        dtype=float)

    # Classify equilibrium stability from Jacobian eigenvalues
    def classify(x, y, a, b, tol=1e-3):
        J = jacobian_matrix(x, y, a, b)
        eigs = np.linalg.eigvals(J)
        re, im = np.real(eigs), np.imag(eigs)

        # Saddle-node bifurcation: Exactly one eigenvalue with real and
        # imaginary parts approximately equal to 0
        zero_eigs = (np.abs(re) < tol) & (np.abs(im) < tol)
        if np.sum(zero_eigs) == 1 and np.all(np.abs(re[~zero_eigs]) > tol):
            return 'saddle_node_bifurcation'

        # Hopf bifurcation: eigenvalues purely imaginary (real parts approximately zero
        # and imaginary parts nonzero
        trace = np.trace(J)
        if np.abs(trace) < tol and np.any(np.abs(im) > tol):
            return 'hopf_bifurcation'

        # Saddle: eigenvalues of mixed sign
        if np.min(re) < -tol and np.max(re) > tol:
            return 'saddle'

        # Stable: all Re < 0
        if np.max(re) < -tol:
            return 'stable_sink'

        # Unstable: all Re > 0
        if np.min(re) > tol:
            return 'unstable_source'

        # fall back case where real parts are approx. 0 and the imaginary parts
        # are also approx. 0 or inconsistent
        return 'center'

    # Sweep parameter space
    a_sweep = np.unique(np.sort(np.append(np.linspace(a_range[0], a_range[1], n_a), 0.0)))
    b_sweep  = np.linspace(b_range[0], b_range[1], n_b)
    a_step = a_sweep[1] - a_sweep[0]
    b_step = b_sweep[1] - b_sweep[0]
    tol = max(a_step, b_step)/2
    ic_vals  = np.linspace(xy_search_range[0], xy_search_range[1], n_ic)

    results = []

    total = n_a * n_b
    print(f"Sweeping {total} parameter combinations")

    for i, a_val in enumerate(a_sweep):
        if i % 10 == 0:
            print(f"  α = {a_val:.2f}  ({i*n_b}/{total})")
        for b_val in b_sweep:
            # Two loops iterate over every (alpha, beta) combination
            found_eqs = [] # found equilibria are stored here

            # Try multiple initial conditions to find all equilibria (for fsolve to work)
            # For each (alpha, beta), tries 36 different initial conditions (x0, y0)
            for x0 in ic_vals:
                for y0 in ic_vals:
                    try:
                        sol, info, ier, _ = fsolve(
                            system_vec, [x0, y0], args=(a_val, b_val),
                            full_output=True
                        )
                        if ier != 1:
                            continue
                        # Check it's actually a zero (not a failed solve)
                        residual = np.max(np.abs(system_vec(sol, a_val, b_val)))
                        if residual > 1e-10:
                            continue
                        # Remove duplicates
                        is_new = all(
                            np.linalg.norm(sol - eq) > 1e-4
                            for eq in found_eqs
                        )
                        if is_new:
                            found_eqs.append(sol)
                    except Exception:
                        continue

            # For each unique equilibrium found, calls classify() on them
            for eq in found_eqs:
                label = classify(eq[0], eq[1], a_val, b_val, tol = tol)
                results.append({
                    'alpha': a_val,
                    'beta':  b_val,
                    'x':     eq[0],
                    'y':     eq[1],
                    'label': label,
                })

    print(f"Done. Found {len(results)} equilibrium points total.")
    return results

# Plotting the bifurcation diagrams
def plot_bifurcation_2d(results, a_range, b_range, param_names=("α", "β"),
                         state_name="x", title="Bifurcation Diagram"):

    if not results:
        print("No equilibria found — try widening xy_search_range or parameter ranges.")
        return

    # Unpacking the results for Matplotlib to use
    alphas = np.array([r['alpha'] for r in results])
    betas  = np.array([r['beta']  for r in results])
    labels = np.array([r['label'] for r in results])

    color_map = {
    'stable_sink': '#2196F3', #blue
    'unstable_source': '#F44336', #red
    'saddle': '#E0E0E0', #gray
    'center': '#9C27B0', #purple
    'hopf_bifurcation': '#00FF00', #green
    'saddle_node_bifurcation': '#FF00FF', #magenta
    }

    label_names = {
        'stable_sink': 'Stable Sink',
        'unstable_source': 'Unstable Source',
        'saddle': 'Saddle',
        'center': 'Center',
        'hopf_bifurcation': 'Hopf bifurcation',
        'saddle_node_bifurcation': 'Saddle-node bifurcation',
    }

    zorder_map = {
        'hopf_bifurcation': 6,
        'saddle_node_bifurcation': 5,
        'stable_sink': 4,
        'unstable_source': 4,
        'center': 3,
        'saddle': 2,
    }


    def style_ax(ax):
      ax.axvline(0, color='gray', linewidth=0.6, linestyle='--', alpha=0.4)
      ax.axhline(0, color='gray', linewidth=0.6, linestyle='--', alpha=0.4)
      ax.set_xlabel(f"Parameter  {param_names[0]}", fontsize=11)
      ax.set_ylabel(f"Parameter  {param_names[1]}", fontsize=11)
      ax.grid(True, alpha=0.15)
      ax.spines[['top', 'right']].set_visible(False)

    fig, axes = plt.subplots(1, 2, figsize=(14, 6))
    fig.suptitle(title, fontsize=14, fontweight='normal', y=1.01)

    # Left Panel: full stability map
    ax = axes[0]
    for lbl, color in color_map.items():
        mask = labels == lbl
        if mask.any():
            ax.scatter(alphas[mask], betas[mask],
                       s=6, color=color, alpha=1.0,
                       label=label_names[lbl], linewidths=0, zorder=zorder_map.get(lbl, 3))

    style_ax(ax)
    ax.set_title("Stability map in parameter space", fontsize=11)
    ax.legend(markerscale=3, framealpha=0.9, fontsize=8,
              loc='lower left')


    # Right Panel: isolated bifurcation curves
    ax2 = axes[1]
    bif_labels = ['hopf_bifurcation', 'saddle_node_bifurcation']
    plotted = False
    for lbl in bif_labels:
        mask = labels == lbl
        if mask.any():
            ax2.scatter(alphas[mask], betas[mask],
                        s=10, color=color_map[lbl], alpha=0.9,
                        label=label_names[lbl], linewidths=0, zorder=4)
            plotted = True

    if not plotted:
        ax2.text(0.5, 0.5, 'No bifurcations detected\nin this parameter range',
                 ha='center', va='center', transform=ax2.transAxes,
                 fontsize=11, color='gray')

    style_ax(ax2)
    ax2.set_title("Bifurcation curves", fontsize=11)
    ax2.legend(markerscale=3, framealpha=0.9, fontsize=9)
    ax2.set_xlim(a_range[0], a_range[1])
    ax2.set_ylim(b_range[0], b_range[1])

    plt.tight_layout()
    plt.savefig("bifurcation_diagram.png", dpi=150, bbox_inches="tight")
    print("Saved -> bifurcation_diagram.png")
    plt.show()

# Edit this section to change the system
if __name__ == "__main__":

    # Define symbolic variables
    x, y, a, b = sp.symbols("x y a b")

    f_equation = y                      # replace with your f (dx/dt)
    g_equation =  a + b*y + x**2 + x*y  # replace with your g (dy/dt)

    # Settings
    a_min = -1.5 # sweep range for alpha
    a_max = 1.5
    b_min = -1.5 # sweep range for beta
    b_max = 1.5
    xy_min = -2.0 # search window for equilibria
    xy_max = 2.0

    param_name_a = "α" # label for first parameter axis
    param_name_b = "β" # label for second parameter axis
    state_name = "x" # label for state variable

    print(f"System:")
    print(f"  dx/dt = {f_equation}")
    print(f"  dy/dt = {g_equation}")
    print()

    results = find_bifurcations_2d(
        f_equation, g_equation,
        x, y, a, b,
        a_range        = (a_min, a_max),
        b_range        = (b_min, b_max),
        xy_search_range= (xy_min, xy_max),
        n_a = 60,
        n_b = 60
    )

    plot_bifurcation_2d(
        results,
        a_range = (a_min, a_max),
        b_range = (b_min, b_max),
        param_names = (param_name_a, param_name_b),
        state_name  = state_name,
        title       = f"Bifurcation diagram  |  dx/dt = {f_equation},  dy/dt = {g_equation}",
    )
