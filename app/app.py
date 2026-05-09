import streamlit as st
import torch
import numpy as np
import matplotlib.pyplot as plt
import plotly.graph_objects as go
import sys
import os

# Add parent directory to path to import src modules
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.pinn_model import PINN
from src.dataset import generate_training_data
from src.train import train_pinn
from src.analytical_solution import analytical_heat_1d

st.set_page_config(page_title="Physics-Informed Neural Networks", layout="wide")

st.title("Physics-Informed Neural Networks (PINNs) for Computational Engineering Systems")
st.markdown("### Solving the 1D Heat Equation: $\\frac{\\partial u}{\\partial t} = \\alpha \\frac{\\partial^2 u}{\\partial x^2}$")

st.sidebar.header("Simulation Parameters")
alpha = st.sidebar.slider("Thermal Diffusivity ($\\alpha$)", min_value=0.01, max_value=0.5, value=0.1, step=0.01)
L = st.sidebar.slider("Domain Length ($L$)", min_value=0.5, max_value=2.0, value=1.0, step=0.1)
T = st.sidebar.slider("Total Time ($T$)", min_value=0.5, max_value=2.0, value=1.0, step=0.1)

st.sidebar.header("PINN Parameters")
epochs = st.sidebar.slider("Training Epochs", min_value=500, max_value=5000, value=1000, step=500)
N_u = st.sidebar.slider("Number of Boundary/Initial Points", min_value=50, max_value=500, value=100, step=50)
N_f = st.sidebar.slider("Number of Collocation Points", min_value=1000, max_value=10000, value=5000, step=1000)

if st.sidebar.button("Train PINN and Simulate"):
    with st.spinner('Training PINN... This may take a moment.'):
        # 1. Generate Data
        (t_u, x_u, u_true), (t_f, x_f) = generate_training_data(N_u, N_f, L, T)
        
        # 2. Initialize Model and Optimizer
        pinn = PINN(input_dim=2, hidden_dim=40, output_dim=1, num_layers=4)
        optimizer = torch.optim.Adam(pinn.parameters(), lr=1e-3)
        
        # 3. Train Model
        loss_history = train_pinn(pinn, optimizer, t_u, x_u, u_true, t_f, x_f, alpha, epochs=epochs)
        
        st.success("Training Complete!")
        
        # 4. Visualization
        st.subheader("1. Loss Convergence")
        fig_loss, ax_loss = plt.subplots(figsize=(8, 4))
        ax_loss.plot(loss_history)
        ax_loss.set_yscale('log')
        ax_loss.set_xlabel('Epochs')
        ax_loss.set_ylabel('Total Loss (Log Scale)')
        ax_loss.set_title('PINN Training Convergence')
        st.pyplot(fig_loss)
        
        # 5. Make Predictions
        t_test = np.linspace(0, T, 100)
        x_test = np.linspace(0, L, 100)
        T_mesh, X_mesh = np.meshgrid(t_test, x_test)
        
        t_flat = torch.tensor(T_mesh.flatten()[:, None], dtype=torch.float32)
        x_flat = torch.tensor(X_mesh.flatten()[:, None], dtype=torch.float32)
        
        with torch.no_grad():
            u_pred_flat = pinn(t_flat, x_flat).numpy()
            
        U_pred = u_pred_flat.reshape(X_mesh.shape)
        U_exact = analytical_heat_1d(T_mesh, X_mesh, alpha, L)
        
        # 6. Plot Surface
        st.subheader("2. Surface Plots (PINN vs Analytical)")
        
        col1, col2 = st.columns(2)
        
        with col1:
            fig1 = go.Figure(data=[go.Surface(z=U_pred, x=T_mesh, y=X_mesh, colorscale='Viridis')])
            fig1.update_layout(title='PINN Prediction', scene=dict(xaxis_title='Time (t)', yaxis_title='Space (x)', zaxis_title='Heat (u)'))
            st.plotly_chart(fig1)
            
        with col2:
            fig2 = go.Figure(data=[go.Surface(z=U_exact, x=T_mesh, y=X_mesh, colorscale='Viridis')])
            fig2.update_layout(title='Analytical Solution', scene=dict(xaxis_title='Time (t)', yaxis_title='Space (x)', zaxis_title='Heat (u)'))
            st.plotly_chart(fig2)
            
        # 7. Absolute Error
        st.subheader("3. Absolute Error")
        error = np.abs(U_pred - U_exact)
        fig3 = go.Figure(data=[go.Surface(z=error, x=T_mesh, y=X_mesh, colorscale='Inferno')])
        fig3.update_layout(title='Absolute Error', scene=dict(xaxis_title='Time (t)', yaxis_title='Space (x)', zaxis_title='Error'))
        st.plotly_chart(fig3)
        
        # 8. Time slices
        st.subheader("4. Temporal Evolution")
        time_slices = [0.0, T/4, T/2, 3*T/4, T]
        fig_slices, axes = plt.subplots(1, len(time_slices), figsize=(20, 4))
        for i, t_val in enumerate(time_slices):
            idx = int(t_val / T * 99)
            axes[i].plot(x_test, U_exact[:, idx], 'b-', label='Exact')
            axes[i].plot(x_test, U_pred[:, idx], 'r--', label='PINN')
            axes[i].set_title(f't = {t_val:.2f}')
            axes[i].set_xlabel('x')
            axes[i].set_ylabel('u(t,x)')
            axes[i].legend()
        st.pyplot(fig_slices)

st.markdown("""
### Mathematical Foundation
The 1D Heat Equation is given by:
$$ \\frac{\\partial u}{\\partial t} = \\alpha \\frac{\\partial^2 u}{\\partial x^2} $$
where $u(t,x)$ is the temperature, and $\\alpha$ is the thermal diffusivity.

**Physics Loss:**
The PINN minimizes the mean squared error of the PDE residual using PyTorch's Automatic Differentiation (`torch.autograd`):
$$ \\mathcal{L}_{PDE} = \\frac{1}{N_f} \\sum_{i=1}^{N_f} \\left( \\frac{\\partial u}{\\partial t} - \\alpha \\frac{\\partial^2 u}{\\partial x^2} \\right)^2 $$
""")
