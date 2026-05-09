import torch

def pde_residual_loss(pinn, t, x, alpha):
    """
    Computes the Physics-Informed Neural Network (PINN) residual loss for the 1D Heat Equation.
    Equation: u_t - alpha * u_xx = 0
    
    Args:
        pinn (nn.Module): The neural network.
        t (torch.Tensor): Time coordinates with requires_grad=True.
        x (torch.Tensor): Spatial coordinates with requires_grad=True.
        alpha (float): Thermal diffusivity.
        
    Returns:
        torch.Tensor: Mean squared error of the PDE residual.
    """
    # Predict u
    u = pinn(t, x)
    
    # Compute gradients using automatic differentiation
    # First derivative with respect to time (u_t)
    u_t = torch.autograd.grad(
        u, t, 
        grad_outputs=torch.ones_like(u),
        create_graph=True,
        retain_graph=True
    )[0]
    
    # First derivative with respect to space (u_x)
    u_x = torch.autograd.grad(
        u, x, 
        grad_outputs=torch.ones_like(u),
        create_graph=True,
        retain_graph=True
    )[0]
    
    # Second derivative with respect to space (u_xx)
    u_xx = torch.autograd.grad(
        u_x, x, 
        grad_outputs=torch.ones_like(u_x),
        create_graph=True,
        retain_graph=True
    )[0]
    
    # Compute PDE residual: f = u_t - alpha * u_xx
    f = u_t - alpha * u_xx
    
    # Mean squared error of the residual
    loss_pde = torch.mean(f**2)
    return loss_pde

def boundary_condition_loss(pinn, t_bc, x_bc, u_bc_true):
    """
    Computes the loss for boundary conditions.
    """
    u_bc_pred = pinn(t_bc, x_bc)
    loss_bc = torch.mean((u_bc_pred - u_bc_true)**2)
    return loss_bc

def initial_condition_loss(pinn, t_ic, x_ic, u_ic_true):
    """
    Computes the loss for initial conditions.
    """
    u_ic_pred = pinn(t_ic, x_ic)
    loss_ic = torch.mean((u_ic_pred - u_ic_true)**2)
    return loss_ic
