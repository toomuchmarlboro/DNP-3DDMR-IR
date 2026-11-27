import numpy as np
import matplotlib.pyplot as plt
from mpi4py import MPI
import dolfinx
from dolfinx import mesh, fem
from dolfinx.fem.petsc import LinearProblem
import ufl
from scipy.interpolate import griddata
import os

def main():
    print("Setting up the 2D Bioheat simulation display...")
    
    # 1. Constants (matching the PAPER dict in run_engine.py)
    k_h     = 0.42     # Thermal conductivity
    rho_b   = 1060.0   # Blood density
    c_b     = 3840.0   # Blood specific heat
    omega_h = 1.8e-4   # Blood perfusion (healthy)
    omega_t = 9.0e-3   # Blood perfusion (tumor)
    Q_h     = 450.0    # Metabolic heat (healthy)
    T_a     = 37.0     # Arterial blood temp
    h_      = 13.5     # Heat transfer coeff (convection)
    T_inf   = 21.0     # Ambient air temp

    # 2. Derived constants
    ph = omega_h * rho_b * c_b  # Healthy perfusion term P
    pt = omega_t * rho_b * c_b  # Tumor perfusion term P
    Qt = 15000.0                # Tumor metabolic heat Q (boosted for display)

    # 3. Create a 2D mesh (10cm x 10cm slice of tissue)
    print("Creating mesh...")
    domain = mesh.create_rectangle(
        MPI.COMM_WORLD, 
        [np.array([-0.05, -0.05]), np.array([0.05, 0.05])], 
        [100, 100], 
        cell_type=mesh.CellType.triangle
    )

    V = fem.functionspace(domain, ("Lagrange", 1))
    T = ufl.TrialFunction(V)
    v = ufl.TestFunction(V)
    Xc = ufl.SpatialCoordinate(domain)

    # 4. Tumor definition (placed slightly off-center)
    xt, yt = 0.01, -0.01
    rt = 0.01  # 1 cm radius
    
    print("Defining weak form equations...")
    d2 = (Xc[0] - xt)**2 + (Xc[1] - yt)**2
    chi = ufl.exp(-d2 / (rt**2 + 1e-16)) # Gaussian spatial distribution

    P = ph + (pt - ph) * chi
    Q = Q_h + (Qt - Q_h) * chi

    # 5. Weak Form 
    # Exactly as implemented in run_engine.py
    # Left hand side (unknowns: T)
    a = (k_h * ufl.inner(ufl.grad(T), ufl.grad(v)) + P * T * v) * ufl.dx + h_ * T * v * ufl.ds
    # Right hand side (knowns)
    L = (P * T_a + Q) * v * ufl.dx + h_ * T_inf * v * ufl.ds

    # 6. Solve the linear system
    print("Solving linear problem...")
    try:
        prob = LinearProblem(a, L, petsc_options_prefix="disp_", petsc_options={"ksp_type": "preonly", "pc_type": "lu"})
    except TypeError:
        prob = LinearProblem(a, L, petsc_options={"ksp_type": "preonly", "pc_type": "lu"})
    uh = prob.solve()

    # 7. Visualization
    print("Plotting results...")
    # Get DOF coordinates to map data to a numpy grid
    coords = V.tabulate_dof_coordinates()
    cx = coords[:, 0]
    cy = coords[:, 1]
    
    # Compute P and Q values at DOFs for visualization
    d2_np = (cx - xt)**2 + (cy - yt)**2
    chi_np = np.exp(-d2_np / (rt**2 + 1e-16))
    P_np = ph + (pt - ph) * chi_np
    Q_np = Q_h + (Qt - Q_h) * chi_np
    
    # Interpolate unstructured FEniCSx data onto a regular grid for plotting
    grid_x, grid_y = np.mgrid[-0.05:0.05:300j, -0.05:0.05:300j]
    grid_T = griddata((cx, cy), uh.x.array, (grid_x, grid_y), method='cubic')
    grid_P = griddata((cx, cy), P_np, (grid_x, grid_y), method='cubic')
    grid_Q = griddata((cx, cy), Q_np, (grid_x, grid_y), method='cubic')

    # Create the plot
    fig, axes = plt.subplots(1, 3, figsize=(20, 6))
    
    # Plot 1: Temperature
    im0 = axes[0].imshow(grid_T.T, extent=(-0.05, 0.05, -0.05, 0.05), origin='lower', cmap='inferno')
    axes[0].set_title('Tissue Temperature (°C)\nSteady-State Solution (T)')
    fig.colorbar(im0, ax=axes[0], fraction=0.046, pad=0.04)
    
    # Plot 2: Perfusion P
    im1 = axes[1].imshow(grid_P.T, extent=(-0.05, 0.05, -0.05, 0.05), origin='lower', cmap='viridis')
    axes[1].set_title('Perfusion Term P (W/m³K)\n$P = \\rho_b c_b \omega_b$')
    fig.colorbar(im1, ax=axes[1], fraction=0.046, pad=0.04)
    
    # Plot 3: Metabolic Heat Q
    im2 = axes[2].imshow(grid_Q.T, extent=(-0.05, 0.05, -0.05, 0.05), origin='lower', cmap='plasma')
    axes[2].set_title('Metabolic Heat Q (W/m³)\n$Q = Q_h + (Q_t - Q_h)\chi$')
    fig.colorbar(im2, ax=axes[2], fraction=0.046, pad=0.04)
    
    for ax in axes:
        ax.set_xlabel('x (m)')
        ax.set_ylabel('y (m)')
        # Add a subtle contour line to show where the tumor is
        ax.contour(grid_x, grid_y, grid_Q, levels=3, colors='white', alpha=0.3)
        
    plt.tight_layout()
    output_path = os.path.join(os.path.dirname(__file__), 'bioheat_display.png')
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    print(f"Success! Saved simulation plot to:\n{output_path}")

if __name__ == "__main__":
    main()
