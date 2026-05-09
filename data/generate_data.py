import torch
import os
import sys

# Add parent directory to path
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src.dataset import generate_training_data

def main():
    """Generates and saves the dataset for the 1D Heat Equation."""
    print("Generating collocation and boundary points...")
    N_u = 200
    N_f = 10000
    L = 1.0
    T = 1.0
    
    (t_u, x_u, u_true), (t_f, x_f) = generate_training_data(N_u, N_f, L, T)
    
    # Ensure data directory exists
    os.makedirs(os.path.dirname(os.path.abspath(__file__)), exist_ok=True)
    
    # Save to disk
    torch.save({
        'boundary_points': (t_u, x_u, u_true),
        'collocation_points': (t_f, x_f)
    }, os.path.join(os.path.dirname(os.path.abspath(__file__)), 'heat_eq_data.pt'))
    
    print("Data successfully generated and saved to heat_eq_data.pt")

if __name__ == "__main__":
    main()
