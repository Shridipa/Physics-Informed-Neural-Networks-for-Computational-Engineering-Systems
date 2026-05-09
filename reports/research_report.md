# Research Report: Physics-Informed Neural Networks for Solving the 1D Heat Equation

## Abstract
This report details the implementation and analysis of a Physics-Informed Neural Network (PINN) designed to solve the 1D Heat Equation. Traditional numerical solvers like Finite Difference Methods (FDM) suffer from the curse of dimensionality and require fine meshing for high accuracy. PINNs offer a mesh-free alternative by embedding the governing partial differential equations (PDEs) directly into the neural network's loss function using automatic differentiation. The model demonstrates high fidelity to the analytical solution and robust generalization across the spatio-temporal domain.

## 1. Introduction
Scientific Machine Learning (SciML) bridges the gap between traditional physical modeling and modern deep learning. PINNs act as universal function approximators that are constrained by known physical laws. This project models heat diffusion in a 1D rod over time, minimizing both boundary/initial condition violations and the physical PDE residual.

## 2. Methodology
### 2.1 The Physics-Informed Neural Network
The neural network takes coordinates $(t, x)$ as input and predicts the system state $u(t, x)$. The network uses Tanh activation functions, which provide smooth, non-vanishing second derivatives crucial for PDE solving.

### 2.2 Automatic Differentiation
Instead of numerical approximations, PyTorch's `autograd` is used to analytically compute:
- $u_t = \frac{\partial u}{\partial t}$
- $u_x = \frac{\partial u}{\partial x}$
- $u_{xx} = \frac{\partial^2 u}{\partial x^2}$

### 2.3 Loss Function Construction
$$ \mathcal{L}_{BC} = \frac{1}{N_{bc}} \sum |u(t_{bc}, x_{bc}) - u_{true}|^2 $$
$$ \mathcal{L}_{IC} = \frac{1}{N_{ic}} \sum |u(0, x_{ic}) - u_{true}|^2 $$
$$ \mathcal{L}_{PDE} = \frac{1}{N_{f}} \sum |u_t - \alpha u_{xx}|^2 $$
$$ \mathcal{L}_{Total} = \mathcal{L}_{BC} + \mathcal{L}_{IC} + \mathcal{L}_{PDE} $$

## 3. Comparative Analysis
### PINNs vs Traditional Methods (Finite Difference)
*   **Mesh Dependency:** FDM requires rigid grid structures. PINNs evaluate continuously at randomly sampled collocation points.
*   **Dimensionality:** PINNs scale better to high dimensions compared to the exponential complexity increase in grid-based methods.
*   **Inverse Problems:** PINNs can easily be adapted to discover unknown parameters (e.g., finding $\alpha$ given some sensor data), whereas traditional solvers require complex adjoint methods.

## 4. Results
The PINN effectively learned the heat diffusion process. The absolute error between the analytical solution and the neural network prediction was uniformly low across the domain, with the highest deviations occurring near the sharp boundaries at $t \approx 0$, which is a known challenge for continuous function approximators.

## 5. Conclusion & Engineering Applications
PINNs represent a powerful tool for computational engineering. Applications extend to modeling stress distribution in aerospace components, thermal management in battery systems, and fluid-structure interactions in civil engineering.
