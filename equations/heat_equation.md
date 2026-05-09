# Mathematical Foundation: The 1D Heat Equation

## 1. The Physical Model
The 1D Heat Equation describes the distribution of heat (or variation in temperature) in a given region over time.

For a 1D rod of length $L$, the temperature $u(t, x)$ at time $t$ and position $x$ is governed by:
$$ \frac{\partial u}{\partial t} = \alpha \frac{\partial^2 u}{\partial x^2} $$

where:
*   $u(t, x)$ is the temperature.
*   $t$ is time ($t \ge 0$).
*   $x$ is the spatial coordinate ($0 \le x \le L$).
*   $\alpha$ is the thermal diffusivity constant (material specific).

## 2. Conditions
To find a unique solution, we need Boundary Conditions (BCs) and Initial Conditions (ICs).

### Initial Condition (IC)
The temperature distribution at $t = 0$:
$$ u(0, x) = f(x) = \sin\left(\frac{\pi x}{L}\right) $$
*(For this project, we assume a sinusoidal initial heat distribution).*

### Boundary Conditions (BCs)
The ends of the rod are kept at a constant temperature of 0 (Dirichlet boundaries):
$$ u(t, 0) = 0 $$
$$ u(t, L) = 0 $$

## 3. Automatic Differentiation for PDEs
In a Physics-Informed Neural Network, we approximate $u(t, x)$ using a neural network $u_\theta(t, x)$, where $\theta$ are the network weights.

To enforce the PDE, we must compute the derivatives of $u_\theta$ with respect to inputs $t$ and $x$. PyTorch constructs a computational graph. The chain rule is applied exactly from the output back to the inputs:

$$ u_t = \nabla_t u_\theta(t, x) $$
$$ u_x = \nabla_x u_\theta(t, x) $$
$$ u_{xx} = \nabla_x (\nabla_x u_\theta(t, x)) $$

The residual is defined as:
$$ f(t, x) = u_t - \alpha u_{xx} $$
During training, we minimize $f(t, x)^2$ evaluated at $N_f$ collocation points randomly sampled inside the domain.
