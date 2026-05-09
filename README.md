# Physics-Informed Neural Networks for Computational Engineering Systems

## Overview
This repository contains a complete research-oriented deep learning project demonstrating the application of Physics-Informed Neural Networks (PINNs) to solve partial differential equations (PDEs), specifically focusing on the 1D Heat Equation.

PINNs represent a paradigm shift in scientific machine learning, enabling neural networks to learn the underlying physics of a system by embedding physical laws as constraints in the loss function. This project utilizes PyTorch's automatic differentiation capabilities to compute derivatives with respect to spatial and temporal coordinates, enforcing the PDE residual during training.

## Key Features
- **Mathematical Foundation:** Comprehensive derivation of the 1D Heat Equation, boundary conditions, and initial conditions.
- **PINN Architecture:** Custom feed-forward neural network implemented in PyTorch, optimized for continuous function approximation.
- **Physics-Constrained Optimization:** Implementation of a composite loss function including data loss (initial/boundary conditions) and physics loss (PDE residual).
- **Automatic Differentiation:** Exact computation of first and second-order derivatives using `torch.autograd`.
- **Streamlit Dashboard:** Interactive web application for parameter tuning, model training, and real-time visualization of 3D surface plots and error maps.

## Project Structure
```
project/
├── data/                  # Generated datasets for collocation points
├── equations/             # Mathematical derivations and markdown files
├── models/                # Saved PyTorch model checkpoints
├── notebooks/             # Jupyter notebooks for exploratory analysis
├── src/                   # Source code (model, loss, dataset, train)
├── visualizations/        # Generated plots and animations
├── experiments/           # Experiment logs and configuration files
├── reports/               # Research reports and papers
├── research_notes/        # Notes, literature review, resume bullets
├── app/                   # Streamlit dashboard application
├── requirements.txt       # Project dependencies
└── README.md              # Project documentation
```

## Getting Started

### Prerequisites
Install the required dependencies:
```bash
pip install -r requirements.txt
```

### Running the Application
To launch the interactive Streamlit dashboard:
```bash
streamlit run app/app.py
```

## Mathematical Core
The 1D Heat Equation:
$$\frac{\partial u}{\partial t} = \alpha \frac{\partial^2 u}{\partial x^2}$$

The PINN minimizes the composite loss:
$$ \mathcal{L}_{total} = \mathcal{L}_{data} + \mathcal{L}_{physics} $$
$$ \mathcal{L}_{physics} = \frac{1}{N_f} \sum_{i=1}^{N_f} \left( \frac{\partial u}{\partial t} - \alpha \frac{\partial^2 u}{\partial x^2} \right)^2 $$

## Contact & Future Work
Future extensions include solving the Wave equation, Burgers' equation, and applying PINNs to fluid dynamics (Navier-Stokes).
