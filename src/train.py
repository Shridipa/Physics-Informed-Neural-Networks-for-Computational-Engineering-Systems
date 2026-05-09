import torch
from .pinn_model import PINN
from .physics_loss import pde_residual_loss, boundary_condition_loss, initial_condition_loss
from .dataset import generate_training_data

def train_pinn(pinn, optimizer, t_u, x_u, u_true, t_f, x_f, alpha, epochs=5000):
    """
    Trains the PINN model.
    """
    loss_history = []
    
    # Split BC and IC for precise loss calculation
    # Assuming t_u, x_u are concatenated as [bc0, bcL, ic]
    # N_u is len(t_u)
    # This is simplified. Better to pass them separated.
    
    pinn.train()
    for epoch in range(epochs):
        optimizer.zero_grad()
        
        # 1. Data Loss (Boundary + Initial Conditions)
        u_pred = pinn(t_u, x_u)
        loss_data = torch.mean((u_pred - u_true)**2)
        
        # 2. Physics Loss (PDE Residual)
        loss_physics = pde_residual_loss(pinn, t_f, x_f, alpha)
        
        # 3. Total Loss
        loss = loss_data + loss_physics
        
        loss.backward()
        optimizer.step()
        
        loss_history.append(loss.item())
        
        if epoch % 1000 == 0:
            print(f'Epoch {epoch}, Loss: {loss.item():.6f}, Data Loss: {loss_data.item():.6f}, Physics Loss: {loss_physics.item():.6f}')
            
    return loss_history
