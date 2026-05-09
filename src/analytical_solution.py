import numpy as np

def analytical_heat_1d(t, x, alpha, L, n_terms=50):
    """
    Analytical solution for the 1D Heat Equation.
    PDE: u_t = alpha * u_xx
    Domain: x in [0, L], t >= 0
    Boundary Conditions: u(t, 0) = 0, u(t, L) = 0
    Initial Condition: u(0, x) = sin(pi * x / L)
    
    The analytical solution is:
    u(t, x) = sum_{n=1}^infty b_n * sin(n * pi * x / L) * exp(-alpha * (n * pi / L)^2 * t)
    
    For IC u(0, x) = sin(pi * x / L), b_1 = 1, b_n = 0 for n > 1.
    So u(t, x) = sin(pi * x / L) * exp(-alpha * (pi / L)^2 * t)
    """
    return np.sin(np.pi * x / L) * np.exp(-alpha * (np.pi / L)**2 * t)

def complex_analytical_heat_1d(t, x, alpha, L):
    """
    If IC is a step function or more complex, we would use the series solution.
    Here we provide a fallback for generic testing.
    For this project, we'll stick to IC = sin(pi * x / L) for clean demonstration.
    """
    pass
