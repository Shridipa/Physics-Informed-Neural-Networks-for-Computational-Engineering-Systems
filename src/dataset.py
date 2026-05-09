import torch
import numpy as np

def generate_training_data(N_u, N_f, L, T):
    """
    Generates training data for the PINN.
    N_u: Number of boundary/initial condition points
    N_f: Number of collocation points for PDE residual
    L: Length of the domain
    T: Maximum time
    """
    
    # 1. Boundary Condition Points
    # x = 0 and x = L, for t in [0, T]
    t_bc_0 = torch.rand(N_u // 4, 1) * T
    x_bc_0 = torch.zeros(N_u // 4, 1)
    u_bc_0 = torch.zeros(N_u // 4, 1)
    
    t_bc_L = torch.rand(N_u // 4, 1) * T
    x_bc_L = torch.ones(N_u // 4, 1) * L
    u_bc_L = torch.zeros(N_u // 4, 1)
    
    # 2. Initial Condition Points
    # t = 0, for x in [0, L]
    t_ic = torch.zeros(N_u // 2, 1)
    x_ic = torch.rand(N_u // 2, 1) * L
    u_ic = torch.sin(np.pi * x_ic / L)
    
    # Combine Boundary and Initial Conditions
    t_u = torch.cat([t_bc_0, t_bc_L, t_ic], dim=0)
    x_u = torch.cat([x_bc_0, x_bc_L, x_ic], dim=0)
    u_true = torch.cat([u_bc_0, u_bc_L, u_ic], dim=0)
    
    # 3. Collocation Points for PDE Residual
    t_f = torch.rand(N_f, 1) * T
    x_f = torch.rand(N_f, 1) * L
    
    # Combine all points for PDE residual (including boundaries)
    t_f = torch.cat([t_f, t_u], dim=0)
    x_f = torch.cat([x_f, x_u], dim=0)
    
    # Requires grad for collocation points
    t_f.requires_grad = True
    x_f.requires_grad = True
    
    return (t_u, x_u, u_true), (t_f, x_f)
